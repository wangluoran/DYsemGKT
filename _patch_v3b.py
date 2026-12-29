from pathlib import Path

root = Path("/home/ubuntu/rhr/projects/DYsemGKT")
p = root / "src/dysemkt/model.py"
s = p.read_text()

# 1) 删掉插在 residual_proj 后面那个会被覆盖的重复预测头
dup = '''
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
assert s.count(dup) == 1
s = s.replace(dup, "")

# 2) 直接改原来的预测头定义，使其按 v3 扩 3 维
old = '''        self.predictor = nn.Sequential(
            nn.LayerNorm(d_model * 3 + 16),
            nn.Linear(d_model * 3 + 16, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )'''
new = '''        head_in = d_model * 3 + 16 + (3 if question_tower == "v3" else 0)
        self.predictor = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )'''
assert s.count(old) == 1
s = s.replace(old, new)
p.write_text(s)
print("predictor head fixed for v3")
