import numpy as np
import torch
import torch.nn as nn
from utils.utils import NeighborSampler
from models.acekt_official import aceKT

# Adapted ACE-KT (AISTATS 2026, "ACE-KT: Cascaded Cognitive Modeling for
# Stage-wise Knowledge Tracing") to the shared link-classification /
# train-only-history protocol. Keeps the official rhythm-perception causal
# conv, Transformer contextual structuring and selective state-space (CIM)
# integration, while using the same recent-history sequence as other baselines.


class ACEKT(nn.Module):
    def __init__(self, node_raw_features: np.ndarray,
                 edge_raw_features: np.ndarray,
                 time_dim=16,
                 num_neighbors: int = 20,
                 dropout: float = 0.5,
                 device: str = 'cuda:0',
                 d_model: int = 64,
                 n_blocks: int = 2,
                 n_heads: int = 4,
                 d_ff: int = 256,
                 kernel_size: int = 4):
        super().__init__()
        self.num_neighbors = num_neighbors
        self.device = device
        self.d_model = d_model
        self.node_raw_features = torch.from_numpy(node_raw_features.astype(np.float32))
        self.edge_raw_features = torch.from_numpy(edge_raw_features.astype(np.float32))
        nq = int(np.unique(self.node_raw_features[:, 0]).max()) + 1
        self.net = aceKT(
            n_question=nq, n_pid=nq, d_model=d_model, n_blocks=n_blocks,
            dropout=dropout, dropout_pred=dropout, dropout_freq=dropout,
            use_ssm=1, use_freq=1, use_telu=1, use_tfm=1,
            d_ff=d_ff, kernel_size=kernel_size, seq_len=512, kq_same=1,
            final_fc_dim=128, final_fc_dim2=64, num_attn_heads=n_heads,
            separate_qa=False, emb_type="qidaktrasch", emb_path=""
        )
        self.out_proj = nn.Sequential(
            nn.Linear(2 * d_model, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, d_model), nn.ReLU()
        )
        self.dst_proj = nn.Linear(d_model, d_model)

    def set_neighbor_sampler(self, neighbor_sampler: NeighborSampler):
        self.neighbor_sampler = neighbor_sampler

    def compute_src_dst_node_temporal_embeddings(self, src_node_ids: np.ndarray, edge_ids: np.ndarray,
                                                 node_interact_times: np.ndarray, dst_node_ids: np.ndarray):
        neigh_ids, neigh_eids, _ = self.neighbor_sampler.get_historical_neighbors(
            src_node_ids, node_interact_times, self.num_neighbors)
        node_ids = np.concatenate((neigh_ids, dst_node_ids[:, None]), axis=1)
        e_ids = np.concatenate((neigh_eids, np.zeros((len(src_node_ids), 1), dtype=np.longlong)), axis=1)
        q_t = self.node_raw_features[torch.from_numpy(node_ids).long()].long()[:, :, 0].to(self.device)
        r_t = self.edge_raw_features[torch.from_numpy(e_ids).long()].long()[:, :, 0].to(self.device)
        r_t[:, -1] = 0  # target response is masked/unknown

        q_embed = self.net.q_embed(q_t)
        qa_embed = self.net.qa_embed(r_t) + q_embed
        q_diff = self.net.q_embed_diff(q_t)
        pid_embed = self.net.difficult_param(q_t)
        q_embed = q_embed + pid_embed * q_diff
        qa_diff = self.net.qa_embed_diff(r_t)
        qa_embed = qa_embed + pid_embed * (qa_diff + q_diff)

        d_output = self.net.model(q_embed, qa_embed)
        last_state = d_output[:, -1]
        last_q = q_embed[:, -1]
        src_emb = self.out_proj(torch.cat([last_state, last_q], dim=-1))
        dst_emb = self.dst_proj(last_q)
        return src_emb, dst_emb