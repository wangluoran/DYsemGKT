import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.utils import NeighborSampler

# Adapted UKT (AAAI 2025, "Uncertainty-aware Knowledge Tracing") to the
# shared link-classification / train-only-history protocol used in this project.
# Core components kept from the official implementation:
#   1) stochastic (mean, covariance) question and response embeddings;
#   2) Wasserstein self-attention over the student's historical sequence;
#   3) aleatory-uncertainty contrastive (Wasserstein NCE) auxiliary loss with
#      response-flip augmentation during training.
# The sequence is the student's recent interaction history (same neighbour
# sampler and length as the other baselines) followed by the target question.


class CosinePositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:x.size(1)].unsqueeze(0).to(x.dtype)


def wasserstein_distance(mean1, cov1, mean2, cov2):
    cov1 = F.elu(cov1) + 1.0
    cov2 = F.elu(cov2) + 1.0
    ret = torch.sum((mean1 - mean2) ** 2, dim=-1)
    ret = ret + torch.sum((torch.sqrt(torch.clamp(cov1, min=1e-6)) - torch.sqrt(torch.clamp(cov2, min=1e-6))) ** 2, dim=-1)
    return ret


class WassersteinAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.k_mean = nn.Linear(d_model, d_model)
        self.k_cov = nn.Linear(d_model, d_model)
        self.v_mean = nn.Linear(d_model, d_model)
        self.v_cov = nn.Linear(d_model, d_model)
        self.out_mean = nn.Linear(d_model, d_model)
        self.out_cov = nn.Linear(d_model, d_model)
        self.gammas = nn.Parameter(torch.zeros(n_heads, 1, 1))
        torch.nn.init.xavier_uniform_(self.gammas)
        self.dropout = nn.Dropout(dropout)
        self.elu = nn.ELU()

    def forward(self, q_mean, q_cov, k_mean, k_cov, v_mean, v_cov, causal_mask):
        bs, seqlen, _ = q_mean.shape
        # positivity + position is handled by caller for inputs; keep cov positive here too
        k_m = self.k_mean(k_mean).view(bs, seqlen, self.n_heads, self.d_k).transpose(1, 2)
        k_c = self.k_cov(k_cov).view(bs, seqlen, self.n_heads, self.d_k).transpose(1, 2)
        q_m = self.k_mean(q_mean).view(bs, seqlen, self.n_heads, self.d_k).transpose(1, 2)
        q_c = self.k_cov(q_cov).view(bs, seqlen, self.n_heads, self.d_k).transpose(1, 2)
        v_m = self.v_mean(v_mean).view(bs, seqlen, self.n_heads, self.d_k).transpose(1, 2)
        v_c = self.v_cov(v_cov).view(bs, seqlen, self.n_heads, self.d_k).transpose(1, 2)

        q_c_pos = self.elu(q_c) + 1.0
        k_c_pos = self.elu(k_c) + 1.0
        # -Wasserstein distance as attention score, per head (O(L^2 d) via matmul, low memory)
        m_dist = (q_m ** 2).sum(-1, keepdim=True) + (k_m ** 2).sum(-1).unsqueeze(-2) - 2.0 * torch.matmul(q_m, k_m.transpose(-1, -2))
        q_s = torch.sqrt(torch.clamp(q_c_pos, min=1e-6))
        k_s = torch.sqrt(torch.clamp(k_c_pos, min=1e-6))
        c_dist = (q_s ** 2).sum(-1, keepdim=True) + (k_s ** 2).sum(-1).unsqueeze(-2) - 2.0 * torch.matmul(q_s, k_s.transpose(-1, -2))
        scores = -(torch.clamp(m_dist, min=0.0) + torch.clamp(c_dist, min=0.0)) / math.sqrt(self.d_k)
        # causal distance-decay bias as in the official RAKT-style attention
        with torch.no_grad():
            mask_f = causal_mask.float()
            probs0 = F.softmax(scores.masked_fill(~causal_mask, -1e32), dim=-1) * mask_f
            cum = torch.cumsum(probs0, dim=-1)
            total = torch.sum(probs0, dim=-1, keepdim=True)
            pos = torch.arange(seqlen, device=q_mean.device)
            pos_eff = torch.abs(pos.unsqueeze(0) - pos.unsqueeze(1)).view(1, 1, seqlen, seqlen).float()
            dist_scores = torch.clamp((total - cum) * pos_eff, min=0.0).sqrt().detach()
        gamma = -1.0 * F.softplus(self.gammas).unsqueeze(0)
        total_effect = torch.clamp(torch.clamp((dist_scores * gamma).exp(), min=1e-5), max=1e5)
        scores = scores * total_effect
        scores = scores.masked_fill(~causal_mask, -1e32)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out_m = torch.matmul(attn, v_m)
        out_c = torch.matmul(attn ** 2, v_c)
        out_m = out_m.transpose(1, 2).contiguous().view(bs, seqlen, self.d_model)
        out_c = out_c.transpose(1, 2).contiguous().view(bs, seqlen, self.d_model)
        return self.out_mean(out_m), self.out_cov(out_c)


class WassersteinBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = WassersteinAttention(d_model, n_heads, dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.m_lin1 = nn.Linear(d_model, d_ff)
        self.c_lin1 = nn.Linear(d_model, d_ff)
        self.m_lin2 = nn.Linear(d_ff, d_model)
        self.c_lin2 = nn.Linear(d_ff, d_model)
        self.act = nn.ReLU()
        self.elu = nn.ELU()

    def forward(self, x_m, x_c, v_m, v_c, causal_mask):
        a_m, a_c = self.attn(x_m, x_c, x_m, x_c, v_m, v_c, causal_mask)
        x_m = self.ln1(x_m + self.drop1(a_m))
        x_c = self.ln1(self.elu(x_c + self.drop1(a_c)) + 1.0)
        f_m = self.m_lin2(self.drop2(self.act(self.m_lin1(x_m))))
        f_c = self.c_lin2(self.drop2(self.act(self.c_lin1(x_c))))
        x_m = self.ln2(x_m + f_m)
        x_c = self.ln2(self.elu(x_c + f_c) + 1.0)
        return x_m, x_c


class WassersteinNCELoss(nn.Module):
    def __init__(self, temperature=1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, m1, c1, m2, c2):
        c1p = F.elu(c1) + 1.0
        c2p = F.elu(c2) + 1.0
        s1 = torch.sqrt(torch.clamp(c1p, min=1e-6))
        s2 = torch.sqrt(torch.clamp(c2p, min=1e-6))
        # pairwise Wasserstein^2 between pooled student states (matmul form, low memory)
        def _wdist2(a_m, a_s, b_m, b_s):
            dm = (a_m ** 2).sum(-1, keepdim=True) + (b_m ** 2).sum(-1).unsqueeze(-2) - 2.0 * torch.matmul(a_m, b_m.t())
            dc = (a_s ** 2).sum(-1, keepdim=True) + (b_s ** 2).sum(-1).unsqueeze(-2) - 2.0 * torch.matmul(a_s, b_s.t())
            return torch.clamp(dm, min=0.0) + torch.clamp(dc, min=0.0)
        d_11 = _wdist2(m1, s1, m1, s1)
        d_22 = _wdist2(m2, s2, m2, s2)
        d_12 = _wdist2(m1, s1, m2, s2)
        sim11 = 1.0 / (1.0 + d_11) / self.temperature
        sim22 = 1.0 / (1.0 + d_22) / self.temperature
        sim12 = 1.0 / (1.0 + d_12) / self.temperature
        bs = m1.size(0)
        labels = torch.arange(bs, device=m1.device)
        loss = 0.5 * (F.cross_entropy(sim11, labels) + F.cross_entropy(sim22, labels))
        loss = loss + 0.5 * (F.cross_entropy(sim12, labels) + F.cross_entropy(sim12.t(), labels))
        return loss


class UKT(nn.Module):
    def __init__(self, node_raw_features: np.ndarray,
                 edge_raw_features: np.ndarray,
                 time_dim=16,
                 num_neighbors: int = 20,
                 dropout: float = 0.5,
                 device: str = 'cuda:0',
                 d_model: int = 64,
                 n_blocks: int = 2,
                 n_heads: int = 4,
                 d_ff: int = 128,
                 cl_weight: float = 0.02,
                 aug_prob: float = 0.2):
        super().__init__()
        self.num_neighbors = num_neighbors
        self.device = device
        self.d_model = d_model
        self.cl_weight = cl_weight
        self.aug_prob = aug_prob
        self.node_raw_features = torch.from_numpy(node_raw_features.astype(np.float32))
        self.edge_raw_features = torch.from_numpy(edge_raw_features.astype(np.float32))
        self.num_questions = int(np.unique(self.node_raw_features[:, 0]).max()) + 1
        nq = self.num_questions
        # stochastic embeddings: mean and (positive) covariance vectors
        self.mean_q = nn.Embedding(nq + 1, d_model)
        self.cov_q = nn.Embedding(nq + 1, d_model)
        self.mean_qa = nn.Embedding(2, d_model)
        self.cov_qa = nn.Embedding(2, d_model)
        # difficulty / question variation terms as in official UKT
        self.diff_param = nn.Embedding(nq + 1, d_model)
        self.q_diff = nn.Embedding(nq + 1, d_model)
        self.qa_diff = nn.Embedding(3, d_model)
        for p in [self.diff_param.weight, self.q_diff.weight, self.qa_diff.weight]:
            nn.init.zeros_(p)
        self.pos_mean = CosinePositionalEmbedding(d_model, max_len=512)
        self.pos_cov = CosinePositionalEmbedding(d_model, max_len=512)
        self.blocks = nn.ModuleList([
            WassersteinBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_blocks)
        ])
        self.out_proj = nn.Sequential(
            nn.Linear(4 * d_model, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, d_model), nn.ReLU()
        )
        self.dst_proj = nn.Linear(2 * d_model, d_model)
        self.cl_loss_fn = WassersteinNCELoss(1.0)
        self.aux_loss = torch.tensor(0.0, device=device)

    def set_neighbor_sampler(self, neighbor_sampler: NeighborSampler):
        self.neighbor_sampler = neighbor_sampler

    def _embed(self, q_ids, r_ids):
        # q_ids: [B, L], r_ids: [B, L] with -1 for padding
        q_ids = q_ids.clamp(min=0)
        r = r_ids.clamp(min=0)
        mq = self.mean_q(q_ids)
        cq = self.cov_q(q_ids)
        mqa = mq + self.mean_qa(r)
        cqa = cq + self.cov_qa(r)
        return mq, cq, mqa, cqa

    def _encode(self, q_ids, r_ids, valid_mask):
        mq, cq, mqa, cqa = self._embed(q_ids, r_ids)
        # difficulty modulation (as in official UKT's aktrasch branch)
        pid_emb = self.diff_param(q_ids)
        qd = self.q_diff(q_ids)
        mq = mq + pid_emb * qd
        cq = cq + pid_emb * qd
        qad = self.qa_diff(r_ids.clamp(min=0))
        mqa = mqa + pid_emb * (qad + qd)
        cqa = cqa + pid_emb * (qad + qd)
        mq = mq + self.pos_mean(mq)
        cq = cq + self.pos_cov(cq)
        mqa = mqa + self.pos_mean(mqa)
        cqa = cqa + self.pos_cov(cqa)
        cq = F.elu(cq) + 1.0
        cqa = F.elu(cqa) + 1.0
        x_m, x_c = mq, cq
        v_m, v_c = mqa, cqa
        L = q_ids.size(1)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=q_ids.device)).unsqueeze(0).unsqueeze(0)
        for blk in self.blocks:
            x_m, x_c = blk(x_m, x_c, v_m, v_c, causal)
        return x_m, x_c, mq, cq

    def compute_src_dst_node_temporal_embeddings(self, src_node_ids: np.ndarray, edge_ids: np.ndarray,
                                                 node_interact_times: np.ndarray, dst_node_ids: np.ndarray):
        neigh_ids, neigh_eids, neigh_times = self.neighbor_sampler.get_historical_neighbors(
            src_node_ids, node_interact_times, self.num_neighbors)
        # append current target question as last position; response label for target is masked
        q_ids = np.concatenate((neigh_ids, dst_node_ids[:, None]), axis=1)
        e_ids = np.concatenate((neigh_eids, np.zeros((len(src_node_ids), 1), dtype=np.longlong)), axis=1)
        valid = np.concatenate((np.ones_like(neigh_ids), np.ones((len(src_node_ids), 1), dtype=neigh_ids.dtype)), axis=1)

        q_t = torch.from_numpy(q_ids).long().to(self.device)
        # question id is stored in column 0 of node_raw_features; neighbour node ids index rows
        q_feature_ids = self.node_raw_features[q_t.cpu()].long()[:, :, 0].to(self.device)
        # use question feature id (unique per question) as UKT's question id
        q_t = q_feature_ids
        r_t = self.edge_raw_features[torch.from_numpy(e_ids).long()].long()[:, :, 0].to(self.device)
        r_t[:, -1] = -1  # target response unknown
        valid_t = torch.from_numpy(valid).bool().to(self.device)
        # padded neighbour slots have edge_id 0 and node id 0; they do not represent real history
        has_hist = (torch.from_numpy(neigh_ids).to(self.device) != 0) | (torch.from_numpy(neigh_eids).to(self.device) != 0)
        valid_t[:, :-1] = has_hist
        valid_t[:, -1] = True

        x_m, x_c, qm, qc = self._encode(q_t, r_t, valid_t)
        last_m, last_c = x_m[:, -1], x_c[:, -1]
        q_m_t, q_c_t = qm[:, -1], qc[:, -1]
        src_emb = self.out_proj(torch.cat([last_m, last_c, q_m_t, q_c_t], dim=-1))
        dst_emb = self.dst_proj(torch.cat([q_m_t, q_c_t], dim=-1))

        if self.training and self.cl_weight > 0:
            r_aug = r_t.clone()
            flip = (torch.rand_like(r_aug.float()) < self.aug_prob) & (r_aug >= 0)
            r_aug = torch.where(flip, 1 - r_aug, r_aug)
            a_m, a_c, _, _ = self._encode(q_t, r_aug, valid_t)
            # masked mean pooling over valid history + target
            denom = valid_t.float().sum(1, keepdim=True).clamp(min=1.0)
            pool_m1 = (x_m * valid_t.float().unsqueeze(-1)).sum(1) / denom
            pool_c1 = (x_c * valid_t.float().unsqueeze(-1)).sum(1) / denom
            pool_m2 = (a_m * valid_t.float().unsqueeze(-1)).sum(1) / denom
            pool_c2 = (a_c * valid_t.float().unsqueeze(-1)).sum(1) / denom
            cl = self.cl_loss_fn(pool_m1, pool_c1, pool_m2, pool_c2)
            self.aux_loss = self.cl_weight * cl
        else:
            self.aux_loss = torch.tensor(0.0, device=self.device)
        return src_emb, dst_emb