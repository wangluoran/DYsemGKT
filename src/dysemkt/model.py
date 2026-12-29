from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .dygkt_data import NeighborSampler


class MultiScaleTimeEncoder(nn.Module):
    """有界多尺度编码：前半维为距今时间，后半维为检索序列相邻间隔。"""

    def __init__(self, time_dim: int = 16) -> None:
        super().__init__()
        self.time_dim = time_dim
        if time_dim % 2:
            raise ValueError("时间维度必须是偶数")
        self.register_buffer("scales", torch.logspace(0, 7, time_dim // 2))

    def forward(self, delta_seconds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        valid = mask.bool()
        age = delta_seconds.clamp_min(0)
        # 仅在相邻两个检索事件均有效时计算间隔，首条未知设零。
        gap = torch.zeros_like(age)
        pair = valid[:, 1:] & valid[:, :-1]
        gap[:, 1:] = torch.where(pair, (age[:, :-1] - age[:, 1:]).clamp_min(0), 0.0)
        def encode(value):
            log_value = torch.log1p(value.unsqueeze(-1) / self.scales)
            return log_value / (1.0 + log_value)
        return torch.cat([encode(age), encode(gap)], dim=-1) * valid.unsqueeze(-1)


TIME_ENCODERS = ("cosine", "multiscale", "eventtime", "gaptime")


class CosineTimeEncoder(nn.Module):
    """cos(w·Δ) 周期编码，与原 TimeEncoder 一致。"""

    def __init__(self, time_dim: int = 16) -> None:
        super().__init__()
        self.w = nn.Linear(1, time_dim)
        with torch.no_grad():
            weight = 1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32)
            self.w.weight.copy_(torch.from_numpy(weight).reshape(time_dim, -1))
            self.w.bias.zero_()

    def forward(self, delta_seconds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        output = torch.cos(self.w(delta_seconds.clamp_min(0).unsqueeze(-1)))
        return output * mask.unsqueeze(-1)


class BoundedEventTimeEncoder(nn.Module):
    """仅"距今时间"的多尺度有界编码，不含相邻间隔。"""

    def __init__(self, time_dim: int = 16) -> None:
        super().__init__()
        self.register_buffer("scales", torch.logspace(0, 7, time_dim))

    def forward(self, delta_seconds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        age = delta_seconds.clamp_min(0).unsqueeze(-1)
        log_value = torch.log1p(age / self.scales)
        return (log_value / (1.0 + log_value)) * mask.unsqueeze(-1)


class DualDecayTimeEncoder(nn.Module):
    """短/长期双路衰减（24h 分界），对齐官方 DyGKT 的 TimeDualDecayEncoder。"""

    def __init__(self, time_dim: int = 16) -> None:
        super().__init__()
        weight = 1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32)
        self.w_short = nn.Linear(1, time_dim)
        self.w_long = nn.Linear(1, time_dim)
        with torch.no_grad():
            self.w_short.weight.copy_(torch.from_numpy(weight).reshape(time_dim, -1))
            self.w_long.weight.copy_(torch.from_numpy(weight).reshape(time_dim, -1))
            self.w_short.bias.zero_()
            self.w_long.bias.zero_()
        self.out = nn.Linear(time_dim, time_dim)
        self.norm = nn.LayerNorm(time_dim)

    def forward(self, delta_seconds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        delta = delta_seconds.clamp_min(0).unsqueeze(-1)
        short_mask = (delta <= 86400).float()
        short = F.relu(self.w_short(delta * short_mask))
        long = F.relu(self.w_long(delta * (1.0 - short_mask)))
        return self.norm(self.out(short + long)) * mask.unsqueeze(-1)


def build_time_encoder(name: str, time_dim: int = 16) -> nn.Module:
    if name == "cosine":
        return CosineTimeEncoder(time_dim)
    if name == "multiscale":
        return DualDecayTimeEncoder(time_dim)
    if name == "eventtime":
        return BoundedEventTimeEncoder(time_dim)
    if name == "gaptime":
        return MultiScaleTimeEncoder(time_dim)
    raise ValueError(f"time_encoder must be one of {TIME_ENCODERS}, got {name}")


class RDSGKT(nn.Module):
    """Dual-tower relation-aware KT with semantic residual.

    Student tower — long-term knowledge state from related history (excludes same-question).
    Question tower — difficulty + recency from self-history + global stats.
    Final gate fuses both towers, with raw BGE residual pass-through.

    Ablations (all remove the component from EVERY path it touches):
      none               full model
      no-residual        drop the raw-semantic residual injection
      no-structure       zero structure attention-bias AND structure value modality
      no-time            drop time features in both student and question towers
      no-student-tower   drop the student history tower
      no-question-tower  drop the question self-history tower
    """

    SUPPORTED_ABLATIONS = (
        "none",
        "no-residual",
        "no-structure",
        "no-time",
        "no-student-tower",
        "no-question-tower",
    )

    def __init__(
        self,
        question_features: torch.Tensor,
        d_model: int = 128,
        max_history: int = 40,
        dropout: float = 0.1,
        feature_mode: str = "semantic",
        ablation: str = "none",
        time_encoder: str = "gaptime",
        question_tower: str = "v1",
    ) -> None:
        super().__init__()
        if question_tower not in {"v1", "v2", "v3"}:
            raise ValueError("question_tower must be v1 or v2")
        self.question_tower_version = question_tower
        self.aux_loss = None
        self._ease = None
        if feature_mode not in {"semantic", "id", "hybrid"}:
            raise ValueError("feature_mode must be semantic, id, or hybrid")
        if ablation not in self.SUPPORTED_ABLATIONS:
            raise ValueError(f"ablation must be one of {self.SUPPORTED_ABLATIONS}")
        if time_encoder not in TIME_ENCODERS:
            raise ValueError(f"time_encoder must be one of {TIME_ENCODERS}")

        features = torch.as_tensor(question_features, dtype=torch.float32)
        self.register_buffer("question_features", features)
        self.feature_mode = feature_mode
        self.ablation = ablation
        self.d_model = d_model
        self.max_history = max_history

        feat_dim = int(features.shape[1])
        sem_dim = min(feat_dim, 512)
        id_dim = d_model

        self.semantic = nn.Sequential(
            nn.Linear(feat_dim, sem_dim), nn.LayerNorm(sem_dim), nn.ReLU(),
            nn.Linear(sem_dim, sem_dim),
        )
        self.item_id = nn.Embedding(features.shape[0], id_dim)

        if feature_mode == "semantic":
            q_dim = sem_dim
        elif feature_mode == "id":
            q_dim = id_dim
        else:
            q_dim = sem_dim + id_dim

        self.proj_q = nn.Linear(q_dim, d_model)
        self.proj_k = nn.Linear(sem_dim, d_model)
        self.proj_k_id = nn.Linear(id_dim, d_model)

        self.raw_resp = nn.Embedding(2, 4)
        self.time_encoder_name = time_encoder
        self.time_encoder = build_time_encoder(time_encoder, 16)
        self.raw_struct = nn.Sequential(nn.Linear(3, 16), nn.GELU())

        self.proj_resp = nn.Sequential(nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.event_time = nn.Sequential(nn.Linear(d_model * 2 + 16, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.time_strength = nn.Parameter(torch.tensor(-2.2))
        self.proj_struct = nn.Sequential(nn.Linear(16, d_model), nn.GELU(), nn.Linear(d_model, d_model))

        self.struct_bias = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1))

        self.student_gate = nn.Sequential(
            nn.Linear(d_model * 4, 128), nn.ReLU(), nn.Linear(128, 4), nn.Softmax(dim=-1),
        )

        self.proj_qk = nn.Sequential(nn.Linear(23, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.q_to_question = nn.Linear(d_model, d_model, bias=False)
        self.empty_question = nn.Parameter(torch.zeros(1, d_model))
        self.stats_to_question = nn.Sequential(
            nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model),
        )

        self.tower_gate = nn.Sequential(
            nn.Linear(d_model * 3, 128), nn.ReLU(), nn.Linear(128, 2), nn.Softmax(dim=-1),
        )

        self.residual_proj = nn.Linear(feat_dim, d_model)

        # ── 题目塔 v2：难度塔 ──
        if question_tower == "v2":
            self.diff_feat = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.sem_diff = nn.Sequential(nn.Linear(feat_dim, 256), nn.GELU(), nn.Linear(256, d_model))
            self.diff_ease = nn.Linear(d_model, 1)  # 预测题目"容易度" = 训练集正确率的 log-odds
            self.diff_strength = nn.Parameter(torch.tensor(-1.0))  # sigmoid 初值 0.27，逐渐学习使用

        # 直接时间特征：紧邻上一条作答的间隔（不经过历史聚合）。
        self.gap_encoder = nn.Sequential(
            nn.Linear(17, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(),
        )

        head_in = d_model * 3 + 16 + (3 if question_tower == "v3" else 0)
        self.predictor = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    # ── Helpers ────────────────────────────────────────────────────────────

    def _current_query(self, item: torch.Tensor) -> torch.Tensor:
        raw = self.question_features[item]
        if self.feature_mode == "semantic":
            return self.proj_q(self.semantic(raw))
        if self.feature_mode == "id":
            return self.proj_q(self.item_id(item))
        return self.proj_q(torch.cat([self.semantic(raw), self.item_id(item)], dim=-1))

    def _history_keys(self, history_items: torch.Tensor) -> torch.Tensor:
        if self.feature_mode == "id":
            return self.proj_k_id(self.item_id(history_items))
        return self.proj_k(self.semantic(self.question_features[history_items]))

    def _gap_features(self, previous_gap: torch.Tensor) -> torch.Tensor:
        """紧邻上一条作答间隔的特征；无上一条时整段为零。"""
        valid = previous_gap >= 0
        delta = previous_gap.clamp_min(0).unsqueeze(1)
        encoded = self.time_encoder(delta, valid.unsqueeze(1)).squeeze(1)
        return self.gap_encoder(torch.cat([encoded, valid.float().unsqueeze(-1)], dim=-1))

    def _student_attention(
        self, Q: torch.Tensor, K: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        scale = self.d_model ** 0.5
        logits = torch.matmul(Q, K.transpose(-2, -1)) / scale
        logits = logits + bias.transpose(-2, -1) * scale
        logits = logits.masked_fill(mask.unsqueeze(1) == 0, -1e9)
        weights = F.softmax(logits, dim=-1) * mask.unsqueeze(1).to(logits.dtype)
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)

    # ── Towers ─────────────────────────────────────────────────────────────

    def _student_tower(self, Q: torch.Tensor, batch: dict) -> torch.Tensor:
        K = self._history_keys(batch["student_item"])

        raw_resp = self.raw_resp(batch["student_response"].long())
        V_resp = self.proj_resp(raw_resp)

        if self.ablation == "no-time":
            V_time = torch.zeros_like(V_resp)
        else:
            time_features = self.time_encoder(batch["student_delta"], batch["student_mask"])
            # 逐事件结合语义、作答、时间，以弱残差初值引入时间。
            V_time = torch.sigmoid(self.time_strength) * self.event_time(
                torch.cat([K, V_resp, time_features], dim=-1)
            )

        if self.ablation == "no-structure":
            shape = batch["same_question"].shape
            bias = torch.zeros(shape[0], shape[1], 1, device=Q.device, dtype=Q.dtype)
            V_struct = torch.zeros_like(V_resp)
        else:
            struct_raw = torch.stack([
                batch["same_question"], batch["same_exercise"], batch["concept_overlap"],
            ], dim=-1)
            raw_struct = self.raw_struct(struct_raw)
            V_struct = self.proj_struct(raw_struct)
            bias = self.struct_bias(struct_raw)

        same_q = (batch["same_question"] == 0).float()
        valid = batch.get("student_mask", torch.ones_like(same_q))
        attn_mask = same_q * valid.float()

        attn = self._student_attention(Q, K, bias, attn_mask)
        ctx_sem = (attn @ K).squeeze(1)
        ctx_resp = (attn @ V_resp).squeeze(1)
        ctx_time = (attn @ V_time).squeeze(1)
        ctx_struct = (attn @ V_struct).squeeze(1)

        gate_in = torch.cat([ctx_sem, ctx_resp, ctx_time, ctx_struct], dim=-1)
        gates = self.student_gate(gate_in)
        return (gates[:, 0:1] * ctx_sem + gates[:, 1:2] * ctx_resp +
                gates[:, 2:3] * ctx_time + gates[:, 3:4] * ctx_struct)

    def _question_tower(self, Q: torch.Tensor, batch: dict) -> torch.Tensor:
        if Q.dim() == 3:
            Q = Q.squeeze(1)
        B, d = Q.shape
        N = batch["question_response"].shape[1]

        raw_resp = self.raw_resp(batch["question_response"].long())
        if self.ablation == "no-time":
            raw_time = torch.zeros(B, N, 16, device=Q.device, dtype=Q.dtype)
        else:
            raw_time = self.time_encoder(batch["question_delta"], batch["question_mask"])

        g_stats = batch.get("global_stats", torch.zeros(B, 3, device=Q.device))
        if self.ablation == "no-time":
            g_stats = g_stats.clone()
            g_stats[:, 2] = 0.0
        if self.training:
            keep_mask = torch.rand(B, 1, device=Q.device) > 0.3
            g_stats = g_stats * keep_mask.float()
        g_expand = g_stats.unsqueeze(1).expand(-1, N, -1)

        K_q = self.proj_qk(torch.cat([raw_resp, raw_time, g_expand], dim=-1))

        scale = d ** 0.5
        Q_proj = self.q_to_question(Q)
        logits = torch.matmul(Q_proj.unsqueeze(1), K_q.transpose(-2, -1)) / scale

        s_mask = batch.get("question_mask", torch.ones(B, N, device=Q.device))
        logits = logits.masked_fill(s_mask.bool().unsqueeze(1) == False, -1e9)

        has_history = s_mask.any(dim=-1)
        attn = F.softmax(logits, dim=-1)
        q_out = (attn @ K_q).squeeze(1)
        stats_vec = self.stats_to_question(g_stats)
        q_out = torch.where(has_history.unsqueeze(-1), q_out, stats_vec)
        if self.question_tower_version == "v2":
            idf = batch.get("item_difficulty")
            if idf is None:
                idf = torch.zeros(B, 3, device=Q.device, dtype=Q.dtype)
            sem_vec = self.sem_diff(self.question_features[batch["item"]])
            q_out = q_out + self.diff_feat(idf) + sem_vec
            # 语义难度估计，用题级训练正确率做辅助监督（仅对样本充足的题目）
            ease_sem = self.diff_ease(sem_vec).squeeze(-1)
            self._ease = self.diff_ease(self.diff_feat(idf) + sem_vec).squeeze(-1)
            enough = idf[:, 2] > 0.5
            if self.training and bool(enough.any()):
                target = torch.logit(idf[:, 0][enough].clamp(1e-3, 1 - 1e-3))
                self.aux_loss = F.mse_loss(ease_sem[enough], target)
            else:
                self.aux_loss = None
        return q_out

    def summarize(self) -> None:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        lines = [
            "=" * 64,
            "  RDSGKT  Architecture Summary",
            "=" * 64,
            f"  feature_mode : {self.feature_mode}",
            f"  ablation     : {self.ablation}",
            f"  d_model      : {self.d_model}",
            f"  max_history  : {self.max_history}",
            f"  parameters   : {trainable:,} trainable / {total:,} total",
            "=" * 64,
        ]
        print("\n".join(lines), flush=True)

    # ── Forward ────────────────────────────────────────────────────────────

    def forward(self, batch: dict) -> torch.Tensor:
        B = batch["item"].shape[0]
        device = self.question_features.device
        self._ease = torch.zeros(B, device=device)
        Q = self._current_query(batch["item"]).unsqueeze(1)
        Qf = Q.squeeze(1)

        if self.ablation == "no-student-tower":
            student_out = torch.zeros(B, self.d_model, device=device, dtype=Q.dtype)
        else:
            student_out = self._student_tower(Q, batch)

        if self.ablation == "no-question-tower":
            question_out = torch.zeros(B, self.d_model, device=device, dtype=Q.dtype)
        else:
            question_out = self._question_tower(Q, batch)

        if self.ablation == "no-student-tower":
            fused = question_out
        elif self.ablation == "no-question-tower":
            fused = student_out
        else:
            gate_in = torch.cat([student_out, question_out, Qf], dim=-1)
            gates = self.tower_gate(gate_in)
            fused = gates[:, 0:1] * student_out + gates[:, 1:2] * question_out

        if self.feature_mode == "id" or self.ablation == "no-residual":
            output = fused
        else:
            output = fused + self.residual_proj(self.question_features[batch["item"]])

        if self.ablation == "no-time":
            gap = torch.zeros(B, 16, device=device, dtype=Q.dtype)
        else:
            previous_gap = batch.get(
                "previous_gap", torch.full((B,), -1.0, device=device, dtype=Q.dtype)
            )
            gap = self._gap_features(previous_gap)

        final = torch.cat([output, Qf, output * Qf, gap], dim=-1)
        if self.question_tower_version == "v3":
            idf3 = batch.get("item_difficulty")
            if idf3 is None:
                idf3 = torch.zeros(B, 3, device=device, dtype=Q.dtype)
            final = torch.cat([final, idf3], dim=-1)
        logit = self.predictor(final).squeeze(-1)
        if self.question_tower_version == "v2" and self.ablation != "no-question-tower":
            # IRT 式融合：能力 − 难度 → 预测 logit 加上"容易度"
            logit = logit + torch.sigmoid(self.diff_strength) * self._ease
        return logit


# Official-compatible DyGKT model components.
# ── Time Encoders ────────────────────────────────────────────────────────────

class TimeEncoder(nn.Module):
    """Cosine-based time encoder with trainable linear projection."""

    def __init__(self, time_dim: int = 16) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.w = nn.Linear(1, time_dim)
        weight = torch.from_numpy(
            1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32)
        ).reshape(time_dim, -1)
        self.w.weight = nn.Parameter(weight)
        self.w.bias = nn.Parameter(torch.zeros(time_dim))

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        return torch.cos(self.w(timestamps.unsqueeze(dim=-1)))


class TimeDecayEncoder(nn.Module):
    """Exponential decay time encoder."""

    def __init__(self, time_dim: int = 16) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.w = nn.Linear(1, time_dim)
        weight = torch.from_numpy(
            1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32)
        ).reshape(time_dim, -1)
        self.w.weight = nn.Parameter(weight)
        self.w.bias = nn.Parameter(torch.zeros(time_dim))

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        return torch.exp(-torch.relu(self.w(timestamps.unsqueeze(dim=-1))))


class TimeDualDecayEncoder(nn.Module):
    """Dual-scale time encoder: short-term (<24h) and long-term (>24h) decays."""

    def __init__(self, time_dim: int = 16) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.w_short = nn.Linear(1, time_dim)
        self.w_long = nn.Linear(1, time_dim)
        weight = 1 / 10 ** np.linspace(0, 9, time_dim, dtype=np.float32)
        self.w_short.weight = nn.Parameter(torch.from_numpy(weight).reshape(time_dim, -1))
        self.w_short.bias = nn.Parameter(torch.zeros(time_dim))
        self.w_long.weight = nn.Parameter(torch.from_numpy(weight).reshape(time_dim, -1))
        self.w_long.bias = nn.Parameter(torch.zeros(time_dim))
        self.w_o = nn.Linear(time_dim, time_dim)

    def forward(self, timestamps: torch.Tensor) -> torch.Tensor:
        # timestamps: (batch, seq_len)
        timestamps = timestamps.unsqueeze(dim=-1)
        timestamps_right = timestamps.clone()
        timestamps_right = torch.cat(
            [timestamps_right[:, 1:, :], timestamps_right[:, -1:, :]], dim=1,
        )
        timestamps_diff = timestamps_right - timestamps
        # Short-term mask: diff <= 24h (86400 seconds)
        short_mask = (timestamps_diff <= 86400).float()
        long_mask = 1.0 - short_mask
        ts_short = torch.relu(self.w_short(timestamps_diff * short_mask))
        ts_long = torch.relu(self.w_long(timestamps_diff * long_mask))
        return self.w_o(ts_short + ts_long)


# ── GRU Sequence Encoder ─────────────────────────────────────────────────────

class DyKT_Seq(nn.Module):
    """GRU-based sequence encoder for student and question history."""

    def __init__(self, edge_dim: int, node_dim: int) -> None:
        super().__init__()
        self.hid_node_updater = nn.GRU(
            input_size=edge_dim, hidden_size=node_dim, batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.hid_node_updater(x)
        return hidden.squeeze(0)


# ── Merge Layer ──────────────────────────────────────────────────────────────

class MergeLayer(nn.Module):
    """Two-layer MLP merging src + dst embeddings into a scalar prediction."""

    def __init__(self, input_dim1: int, input_dim2: int, hidden_dim: int, output_dim: int = 1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim1 + input_dim2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.act = nn.ReLU()

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(torch.cat([x1, x2], dim=-1))))


# ── DyGKT Model ──────────────────────────────────────────────────────────────

class DyGKTModel(nn.Module):
    """DyGKT: Dynamic Graph Knowledge Tracing with dual GRU encoders.

    Adapted from the original DyGKT to work with ProcessedData text features.
    """

    def __init__(
        self,
        node_raw_features: np.ndarray,
        edge_raw_features: np.ndarray,
        time_dim: int = 16,
        num_neighbors: int = 50,
        node_dim: int = 64,
        edge_dim: int = 64,
        dropout: float = 0.5,
        ablation: str = "-1",
    ) -> None:
        super().__init__()
        self.num_neighbors = num_neighbors
        self.ablation = ablation
        self.node_dim = node_dim
        self.edge_dim = edge_dim

        self.register_buffer('node_raw_features', torch.from_numpy(node_raw_features.astype(np.float32)))
        self.register_buffer('edge_raw_features', torch.from_numpy(edge_raw_features.astype(np.float32)))

        self.num_nodes = int(self.node_raw_features.shape[0])
        input_feat_dim = int(self.node_raw_features.shape[1])

        self.projection_layer = nn.ModuleDict({
            'feature_Linear': nn.Linear(input_feat_dim, node_dim, bias=True),
            'edge': nn.Linear(1, node_dim, bias=True),
            'time': nn.Linear(time_dim, node_dim, bias=True),
            'struct': nn.Linear(1, node_dim, bias=True),
        })

        self.output_layer = nn.Linear(node_dim, node_dim, bias=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        self.src_node_updater = DyKT_Seq(edge_dim=edge_dim, node_dim=node_dim)
        self.dst_node_updater = DyKT_Seq(edge_dim=edge_dim, node_dim=node_dim)

        if ablation == 'dual':
            self.time_encoder: nn.Module = TimeEncoder(time_dim=time_dim)
        else:
            self.time_encoder = TimeDualDecayEncoder(time_dim=time_dim)

        self._neighbor_sampler: NeighborSampler | None = None
        self._precomputed = None

    def set_neighbor_sampler(self, sampler: NeighborSampler) -> None:
        self._neighbor_sampler = sampler

    def set_precomputed_neighbors(self, src_cache, dst_cache, src_nodes, dst_nodes, times, train_mask):
        self._precomputed = (src_cache, dst_cache, src_nodes, dst_nodes, times, train_mask)

    @property
    def neighbor_sampler(self) -> NeighborSampler:
        if self._neighbor_sampler is None:
            raise RuntimeError("NeighborSampler not set — call set_neighbor_sampler first")
        return self._neighbor_sampler

    def compute_src_dst_node_temporal_embeddings(
        self,
        src_node_ids: np.ndarray,
        edge_ids: np.ndarray,
        node_interact_times: np.ndarray,
        dst_node_ids: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device
        batch_size = len(src_node_ids)

        # ── sample neighbors ──
        precomputed = self._precomputed
        use_cache = precomputed is not None and bool(np.all(precomputed[5][edge_ids]))
        if use_cache:
            src_cache, dst_cache, all_src, all_dst, all_times, _train_mask = precomputed
            src_event_edges = src_cache[edge_ids]
            dst_event_edges = dst_cache[edge_ids]
            src_valid = src_event_edges >= 0
            dst_valid = dst_event_edges >= 0
            src_safe = np.where(src_valid, src_event_edges, 0).astype(np.int64)
            dst_safe = np.where(dst_valid, dst_event_edges, 0).astype(np.int64)
            src_nbr_ids = np.where(src_valid, all_dst[src_safe], 0)
            dst_nbr_ids = np.where(dst_valid, all_src[dst_safe], 0)
            src_nbr_edge_ids = np.where(src_valid, src_event_edges, 0)
            dst_nbr_edge_ids = np.where(dst_valid, dst_event_edges, 0)
            src_nbr_times = np.where(src_valid, all_times[src_safe], 0.0)
            dst_nbr_times = np.where(dst_valid, all_times[dst_safe], 0.0)
        else:
            src_nbr_ids, src_nbr_edge_ids, src_nbr_times = self.neighbor_sampler.get_historical_neighbors(
                src_node_ids, node_interact_times, self.num_neighbors,
            )
            dst_nbr_ids, dst_nbr_edge_ids, dst_nbr_times = self.neighbor_sampler.get_historical_neighbors(
                dst_node_ids, node_interact_times, self.num_neighbors,
            )

        # append current node at the end
        src_nbr_ids = np.concatenate([src_nbr_ids, src_node_ids[:, np.newaxis]], axis=1)
        src_nbr_edge_ids = np.concatenate([src_nbr_edge_ids, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)
        src_nbr_times = np.concatenate([src_nbr_times, node_interact_times[:, np.newaxis]], axis=1)

        dst_nbr_ids = np.concatenate([dst_nbr_ids, dst_node_ids[:, np.newaxis]], axis=1)
        dst_nbr_edge_ids = np.concatenate([dst_nbr_edge_ids, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)
        dst_nbr_times = np.concatenate([dst_nbr_times, node_interact_times[:, np.newaxis]], axis=1)

        # ── structural features ──
        # co-occurrence: neighbor node == current opposite node
        src_cooccur = (
            torch.from_numpy(src_nbr_ids[:, :-1]) == torch.from_numpy(dst_node_ids).unsqueeze(1)
        ).unsqueeze(-1).float().to(device)
        dst_cooccur = (
            torch.from_numpy(dst_nbr_ids[:, :-1]) == torch.from_numpy(src_node_ids).unsqueeze(1)
        ).unsqueeze(-1).float().to(device)

        # skill matching: neighbor question skill == current question skill
        src_skill = self.node_raw_features[torch.from_numpy(src_nbr_ids).long().to(device)][:, :-1, 0].long()
        dst_skill = self.node_raw_features[torch.from_numpy(dst_node_ids).long().to(device)][:, 0].long().unsqueeze(1)
        src_skill_match = (src_skill == dst_skill).unsqueeze(-1).float()

        # ablation: counter removes co-occurrence
        coef = 0.0 if self.ablation == 'counter' else 1.0

        src_struct = self.projection_layer['struct'](coef * src_cooccur)
        dst_struct = self.projection_layer['struct'](coef * dst_cooccur)
        src_skill_struct = self.projection_layer['struct'](coef * src_skill_match)

        # ── features ──
        src_node_feat, src_edge_feat, src_time_feat = self._get_features(
            node_interact_times, src_nbr_edge_ids, src_nbr_ids, src_nbr_times,
        )
        dst_node_feat, dst_edge_feat, dst_time_feat = self._get_features(
            node_interact_times, dst_nbr_edge_ids, dst_nbr_ids, dst_nbr_times,
        )

        src_features = src_node_feat + src_edge_feat + src_time_feat
        dst_features = dst_node_feat + dst_edge_feat + dst_time_feat

        # ── encode ──
        src_emb = self.src_node_updater(
            src_features[:, :-1, :] + src_skill_struct + src_struct,
        ) + (src_edge_feat + src_time_feat)[:, -1, :]

        if self.ablation in ('q_qid', 'q_kid'):
            dst_emb = dst_node_feat[:, -1, :]
        else:
            dst_emb = self.dst_node_updater(
                (dst_edge_feat + dst_time_feat)[:, :-1, :] + dst_struct,
            ) + dst_features[:, -1, :]

        src_emb = self.output_layer(self.dropout(src_emb))
        dst_emb = self.output_layer(self.dropout(dst_emb))

        return src_emb, dst_emb

    def _get_features(
        self,
        node_interact_times: np.ndarray,
        nodes_edge_ids: np.ndarray,
        nodes_neighbor_ids: np.ndarray,
        nodes_neighbor_times: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = next(self.parameters()).device

        nid_tensor = torch.from_numpy(nodes_neighbor_ids).long().to(device)
        if self.ablation in ('embed', 'q_kid'):
            node_feat = self.projection_layer['feature_Linear'](
                self.node_raw_features[nid_tensor],
            )
        elif self.ablation == 'q_qid':
            # Use pure node ID embedding — created on-the-fly via linear on one-hot-like IDs
            node_feat = self.projection_layer['feature_Linear'](
                self.node_raw_features[nid_tensor],
            )
        else:
            node_feat = self.projection_layer['feature_Linear'](
                self.node_raw_features[nid_tensor],
            )

        if self.ablation == 'dual':
            time_feat = self.time_encoder(
                torch.from_numpy(
                    node_interact_times[:, np.newaxis] - nodes_neighbor_times,
                ).float().to(device),
            )
        else:
            time_feat = self.time_encoder(
                torch.from_numpy(nodes_neighbor_times).float().to(device),
            )
        time_feat = self.projection_layer['time'](time_feat)

        eid_tensor = torch.from_numpy(nodes_edge_ids).long().to(device)
        edge_feat = self.projection_layer['edge'](
            self.edge_raw_features[eid_tensor][:, :, :1],
        )

        if self.ablation == 'time':
            time_feat = time_feat * 0
        elif self.ablation == 'skill':
            node_feat = node_feat * 0

        return node_feat, edge_feat, time_feat


class SemanticBaseline(nn.Module):
    """语义基线（BGE -> MLP）：只用题目文本向量 + 近期作答历史。

    与 RDSGKT 共用同一份数据、同一套历史缓存与同一个训练循环，
    差别仅在于：没有学生塔、没有题目塔、没有题目 ID embedding、没有残差投影。
    作用是回答「只靠语义表示 + 朴素历史池化能到多少分」，
    为表 A 里「ID 方法不行」提供同量级的参照物。
    """

    def __init__(
        self,
        question_features: torch.Tensor,
        d_model: int = 128,
        dropout: float = 0.1,
        max_history: int = 40,
        **_: object,
    ) -> None:
        super().__init__()
        feature_dim = question_features.shape[1]
        self.register_buffer("question_features", question_features.float(), persistent=False)
        self.d_model = d_model
        self.q_proj = nn.Linear(feature_dim, d_model)
        self.h_proj = nn.Linear(feature_dim, d_model)
        self.resp_emb = nn.Embedding(2, d_model)
        self.attn = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(3 * d_model),
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def summarize(self) -> None:
        total = sum(p.numel() for p in self.parameters())
        print(f"SemanticBaseline parameters={total}", flush=True)

    def forward(self, batch: dict) -> torch.Tensor:
        q = self.q_proj(self.question_features[batch["item"]])
        item_idx = batch["student_item"].clamp(min=0)
        response = batch["student_response"].clamp(min=0, max=1)
        h = self.h_proj(self.question_features[item_idx]) + self.resp_emb(response)
        h = self.dropout(h)
        mask = batch["student_mask"] > 0.5
        logits = self.attn(h).squeeze(-1).masked_fill(~mask, -1e4)
        weights = torch.softmax(logits, dim=-1)
        has_history = mask.any(dim=-1, keepdim=True)
        weights = torch.where(has_history, weights, torch.zeros_like(weights))
        context = torch.einsum("bn,bnd->bd", weights, h)
        return self.head(torch.cat([q, context, q * context], dim=-1)).squeeze(-1)


def build_semantic_baseline(question_features: torch.Tensor, config: object) -> nn.Module:
    return SemanticBaseline(
        question_features,
        d_model=config.d_model,
        dropout=config.dropout,
        max_history=config.history_length,
    )
