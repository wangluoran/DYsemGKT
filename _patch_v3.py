from pathlib import Path

root = Path("/home/ubuntu/rhr/projects/DYsemGKT")
p = root / "src/dysemkt/model.py"
s = p.read_text()

# 1) v3 允许值
old = '''        if question_tower not in {"v1", "v2"}:'''
new = '''        if question_tower not in {"v1", "v2", "v3"}:'''
assert s.count(old) == 1
s = s.replace(old, new)

# 2) v3: 难度先验直接进预测头（不加重型分支、不加辅助损失）
old = '''        self.residual_proj = nn.Linear(feat_dim, d_model)
'''
new = '''        self.residual_proj = nn.Linear(feat_dim, d_model)

        # ── 题目塔 v3：难度先验直接进入预测头（3 维：题级正确率 / 作答量 / 是否充分）──
        if question_tower == "v3":
            self.predictor = nn.Sequential(
                nn.LayerNorm(d_model * 3 + 16 + 3),
                nn.Linear(d_model * 3 + 16 + 3, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1),
            )
'''
assert s.count(old) == 1
s = s.replace(old, new)

# 3) forward 里拼接难度特征
old = '''        final = torch.cat([output, Qf, output * Qf, gap], dim=-1)
        logit = self.predictor(final).squeeze(-1)'''
new = '''        final = torch.cat([output, Qf, output * Qf, gap], dim=-1)
        if self.question_tower_version == "v3":
            idf3 = batch.get("item_difficulty")
            if idf3 is None:
                idf3 = torch.zeros(B, 3, device=device, dtype=Q.dtype)
            final = torch.cat([final, idf3], dim=-1)
        logit = self.predictor(final).squeeze(-1)'''
assert s.count(old) == 1
s = s.replace(old, new)

# 4) 不再有 v2 的 IRT 偏置（v3 不走这条路，保持原样）
p.write_text(s)
print("model.py patched for v3")

p = root / "src/dysemkt/cli.py"
s = p.read_text()
old = '''    fit.add_argument("--question-tower", choices=["v1", "v2"])'''
new = '''    fit.add_argument("--question-tower", choices=["v1", "v2", "v3"])'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("cli.py patched for v3")
