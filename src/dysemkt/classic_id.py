from __future__ import annotations

import torch
from torch import nn


class ClassicIDAdapter(nn.Module):
    """Pure-ID KT baselines with the project's ``forward(batch)`` contract.

    These adapters intentionally do not consume question_features. They are
    compatible baselines for the original model files, whose legacy sampler
    dependencies are not part of this repository.
    """

    def __init__(self, num_items: int, d_model: int = 128, variant: str = "dkt",
                 dropout: float = 0.1) -> None:
        super().__init__()
        variants = {"dkt", "akt", "qikt", "iekt", "simplekt"}
        if variant not in variants:
            raise ValueError(f"variant must be one of {sorted(variants)}")
        self.variant = variant
        self.item_embedding = nn.Embedding(num_items, d_model)
        self.response_embedding = nn.Embedding(2, d_model)
        self.time_projection = nn.Sequential(nn.Linear(1, d_model), nn.GELU())
        self.dropout = nn.Dropout(dropout)
        if variant == "dkt":
            self.sequence = nn.GRU(d_model * 3, d_model, batch_first=True)
        elif variant in {"akt", "simplekt"}:
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4,
                                                dropout=dropout, batch_first=True)
            self.sequence = nn.TransformerEncoder(layer, num_layers=2 if variant == "akt" else 1)
        elif variant == "qikt":
            self.question_path = nn.GRU(d_model * 2, d_model, batch_first=True)
            self.response_path = nn.GRU(d_model * 2, d_model, batch_first=True)
        else:
            self.state_gate = nn.Sequential(nn.Linear(d_model * 3, d_model), nn.Sigmoid())
            self.state_update = nn.GRUCell(d_model * 2, d_model)
        self.head = nn.Sequential(nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, d_model),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        item = batch["student_item"].long()
        response = batch["student_response"].long()
        mask = batch.get("student_mask", torch.ones_like(response, dtype=torch.float32)).bool()
        delta = batch.get("student_delta", torch.zeros_like(response, dtype=torch.float32))
        item_x = self.item_embedding(item)
        response_x = self.response_embedding(response)
        time_x = self.time_projection(torch.log1p(delta.clamp_min(0)).unsqueeze(-1) / 16.0)
        sequence = torch.cat([item_x, response_x, time_x], dim=-1)
        if self.variant == "dkt":
            hidden, _ = self.sequence(sequence)
        elif self.variant in {"akt", "simplekt"}:
            hidden = self.sequence(self.dropout(item_x + response_x + time_x),
                                   src_key_padding_mask=~mask)
        elif self.variant == "qikt":
            q, _ = self.question_path(torch.cat([item_x, time_x], dim=-1))
            r, _ = self.response_path(torch.cat([response_x, time_x], dim=-1))
            hidden = q + r
        else:
            state = torch.zeros(item.shape[0], item_x.shape[-1], device=item.device)
            values = []
            for index in range(item.shape[1]):
                current = torch.cat([item_x[:, index], response_x[:, index]], dim=-1)
                gate = self.state_gate(torch.cat([item_x[:, index], response_x[:, index], state], dim=-1))
                candidate = self.state_update(current, state)
                state = gate * candidate + (1.0 - gate) * state
                values.append(state)
            hidden = torch.stack(values, dim=1)
        lengths = mask.long().sum(dim=1).clamp_min(1) - 1
        state = hidden[torch.arange(hidden.shape[0], device=hidden.device), lengths]
        current = self.item_embedding(batch["item"].long())
        return self.head(torch.cat([state, current], dim=-1))


def build_classic_id(name: str, num_items: int, d_model: int = 128,
                     dropout: float = 0.1) -> ClassicIDAdapter:
    return ClassicIDAdapter(num_items=num_items, d_model=d_model,
                            variant=name.lower(), dropout=dropout)
