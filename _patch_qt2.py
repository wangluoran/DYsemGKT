import shutil
from pathlib import Path

root = Path("/home/ubuntu/rhr/projects/DYsemGKT")


def patch(path, marker, pairs):
    p = root / path
    s = p.read_text()
    if marker in s:
        print("already patched", path)
        return
    for old, new, *cnt in pairs:
        expected = cnt[0] if cnt else 1
        assert s.count(old) == expected, f"{path}: pattern count {s.count(old)} != {expected}:\n{old[:80]}"
        s = s.replace(old, new)
    p.write_text(s)
    print("patched", path)


# ---------- dataset.py ----------
patch("src/dysemkt/dataset.py", "def compute_item_difficulty", [
(
'''def compute_concept_stats(data: ProcessedData, train_mask: np.ndarray) -> np.ndarray:''',
'''def compute_item_difficulty(data: ProcessedData, train_mask: np.ndarray, concept_stats: np.ndarray | None = None,
                            min_count: int = 20, shrink: float = 5.0) -> np.ndarray:
    """题目难度先验（仅用训练集）：(num_items, 3) = [收缩后的正确率, log1p(作答数)/10, 作答数是否充足]。

    作答数不足 min_count 的题目，正确率退化为概念级均值（concept_stats[:, 0]），否则退化为训练集均值。
    """
    num_items = len(data.question_features)
    tr = np.flatnonzero(train_mask)
    items = data.item[tr]
    cnt = np.bincount(items, minlength=num_items).astype(np.float64)
    cor = np.bincount(items, weights=data.label[tr], minlength=num_items)
    prior = float(data.label[tr].mean())
    p_shr = (cor + shrink * prior) / (cnt + shrink)
    fallback = np.full(num_items, prior)
    if concept_stats is not None:
        fallback = np.where(np.isfinite(concept_stats[:, 0]), concept_stats[:, 0], fallback)
    enough = cnt >= min_count
    p_final = np.where(enough, p_shr, fallback)
    return np.stack([p_final, np.log1p(cnt) / 10.0, enough.astype(np.float64)], axis=-1).astype(np.float32)


def compute_concept_stats(data: ProcessedData, train_mask: np.ndarray) -> np.ndarray:''',
),
(
'''        retrieval: str = "hybrid",
        feature_cache: dict | None = None,
    ) -> None:
        self.data = data''',
'''        retrieval: str = "hybrid",
        feature_cache: dict | None = None,
        item_difficulty: np.ndarray | None = None,
    ) -> None:
        self.data = data''',
),
(
'''        # Per-question global stats: (num_items, 3) — [avg_correctness, log_attempts, avg_log_time]
        if global_stats is not None:''',
'''        # 题目难度先验: (num_items, 3) — [正确率, log1p(作答数)/10, 作答数是否充足]
        if item_difficulty is not None:
            self.item_difficulty = np.asarray(item_difficulty, dtype=np.float32)
        else:
            self.item_difficulty = np.zeros((len(data.question_features), 3), dtype=np.float32)

        # Per-question global stats: (num_items, 3) — [avg_correctness, log_attempts, avg_log_time]
        if global_stats is not None:''',
),
(
'''            "global_stats": torch.from_numpy(self.global_stats[item]),
            "previous_gap":''',
'''            "global_stats": torch.from_numpy(self.global_stats[item]),
            "item_difficulty": torch.from_numpy(self.item_difficulty[item]),
            "previous_gap":''', 2,
),
])

# ---------- engine.py ----------
patch("src/dysemkt/engine.py", "question_tower", [
(
'''    semantic_extra: int = 0  # 语义额外召回条数（hybrid 用，0=等价 recent）
''',
'''    semantic_extra: int = 0  # 语义额外召回条数（hybrid 用，0=等价 recent）
    question_tower: str = "v1"  # v1=原题目塔(自历史+概念统计)  v2=难度塔(+题级难度先验+语义难度估计, IRT偏置)
    difficulty_weight: float = 0.2  # v2 的语义难度辅助损失权重
''',
),
(
'''    set_seed(config.seed)
    total_history = config.history_length + (''',
'''    item_difficulty = compute_item_difficulty(data, train_mask, concept_stats=global_stats)
    print(f"item difficulty prior computed: {item_difficulty.shape}  enough={int(item_difficulty[:, 2].sum())}", flush=True)

    set_seed(config.seed)
    total_history = config.history_length + (''',
),
(
'''            global_stats=global_stats, history_cache=history_cache,
            retrieval=config.retrieval,
        )''',
'''            global_stats=global_stats, history_cache=history_cache,
            retrieval=config.retrieval, item_difficulty=item_difficulty,
        )''',
),
(
'''            ablation=config.ablation,
            time_encoder=config.time_encoder,
        ).to(device)''',
'''            ablation=config.ablation,
            time_encoder=config.time_encoder,
            question_tower=getattr(config, "question_tower", "v1"),
        ).to(device)''',
),
(
'''            loss = criterion(model(batch), batch["label"])
            loss.backward()''',
'''            output = model(batch)
            loss = criterion(output, batch["label"])
            aux_loss = getattr(model, "aux_loss", None)
            if aux_loss is not None and torch.is_tensor(aux_loss):
                loss = loss + getattr(config, "difficulty_weight", 0.2) * aux_loss
            loss.backward()''',
),
])

# ---------- model.py ----------
patch("src/dysemkt/model.py", "question_tower_version", [
(
'''        feature_mode: str = "semantic",
        ablation: str = "none",
        time_encoder: str = "gaptime",
    ) -> None:
        super().__init__()
        if feature_mode not in {"semantic", "id", "hybrid"}:''',
'''        feature_mode: str = "semantic",
        ablation: str = "none",
        time_encoder: str = "gaptime",
        question_tower: str = "v1",
    ) -> None:
        super().__init__()
        if question_tower not in {"v1", "v2"}:
            raise ValueError("question_tower must be v1 or v2")
        self.question_tower_version = question_tower
        self.aux_loss = None
        self._ease = None
        if feature_mode not in {"semantic", "id", "hybrid"}:''',
),
(
'''        self.residual_proj = nn.Linear(feat_dim, d_model)
''',
'''        self.residual_proj = nn.Linear(feat_dim, d_model)

        # ── 题目塔 v2：难度塔 ──
        if question_tower == "v2":
            self.diff_feat = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
            self.sem_diff = nn.Sequential(nn.Linear(feat_dim, 256), nn.GELU(), nn.Linear(256, d_model))
            self.diff_ease = nn.Linear(d_model, 1)  # 预测题目"容易度" = 训练集正确率的 log-odds
            self.diff_strength = nn.Parameter(torch.tensor(-1.0))  # sigmoid 初值 0.27，逐渐学习使用
''',
),
(
'''        stats_vec = self.stats_to_question(g_stats)
        q_out = torch.where(has_history.unsqueeze(-1), q_out, stats_vec)
        return q_out
''',
'''        stats_vec = self.stats_to_question(g_stats)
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
''',
),
(
'''        B = batch["item"].shape[0]
        device = self.question_features.device
        Q = self._current_query(batch["item"]).unsqueeze(1)''',
'''        B = batch["item"].shape[0]
        device = self.question_features.device
        self._ease = torch.zeros(B, device=device)
        Q = self._current_query(batch["item"]).unsqueeze(1)''',
),
(
'''        final = torch.cat([output, Qf, output * Qf, gap], dim=-1)
        return self.predictor(final).squeeze(-1)''',
'''        final = torch.cat([output, Qf, output * Qf, gap], dim=-1)
        logit = self.predictor(final).squeeze(-1)
        if self.question_tower_version == "v2" and self.ablation != "no-question-tower":
            # IRT 式融合：能力 − 难度 → 预测 logit 加上"容易度"
            logit = logit + torch.sigmoid(self.diff_strength) * self._ease
        return logit''',
),
])
print("ALL_PATCHED")
