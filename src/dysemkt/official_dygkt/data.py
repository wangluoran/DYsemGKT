from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader, Dataset

from ..io import to_seconds


class Data:
    """Container of interaction records used by the official DyGKT pipeline."""

    def __init__(self, src_node_ids, dst_node_ids, node_interact_times, edge_ids, labels, global_indices=None):
        self.src_node_ids = src_node_ids
        self.dst_node_ids = dst_node_ids
        self.node_interact_times = node_interact_times
        self.edge_ids = edge_ids
        self.labels = labels
        self.global_indices = global_indices
        self.num_interactions = len(src_node_ids)
        self.unique_node_ids = set(src_node_ids) | set(dst_node_ids)
        self.num_unique_nodes = len(self.unique_node_ids)


class CustomizedDataset(Dataset):
    def __init__(self, indices_list):
        super().__init__()
        self.indices_list = indices_list

    def __getitem__(self, idx):
        return self.indices_list[idx]

    def __len__(self):
        return len(self.indices_list)


def get_idx_data_loader(indices_list, batch_size, shuffle):
    return DataLoader(CustomizedDataset(indices_list), batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _skill_of(row):
    exercise = str(row.get("exercise_id") or "").strip()
    if exercise:
        return exercise
    for concept in (row.get("concepts") or []):
        concept = str(concept).strip()
        if concept:
            return concept
    return ""


def build_official_data(data_dir, split="cold"):
    """Build official-format inputs from the project data directory.

    node features: skill only (students=0, questions=skill id)
    edge features: response (0/1), row 0 kept as the neutral current-edge feature
    """
    data_dir = Path(data_dir)
    with np.load(data_dir / "events.npz") as z:
        user = z["user"].astype(np.int64)
        item = z["item"].astype(np.int64)
        timestamp = to_seconds(z["timestamp"])
        label = z["label"].astype(np.float32)
        split_array = (z["cold_split"] if split == "cold" else z["temporal_split"]).astype(np.int8)

    context = json.loads((data_dir / "question_context.json").read_text(encoding="utf-8"))
    skills = sorted({_skill_of(row) for row in context})
    skill_to_idx = {value: idx for idx, value in enumerate(skills) if value}
    item_skill = np.asarray([skill_to_idx.get(_skill_of(row), 0) for row in context], dtype=np.int64)

    num_users = int(user.max()) + 1
    num_items = int(item.max()) + 1
    if num_items != len(item_skill):
        raise ValueError(f"item count mismatch: {num_items} vs {len(item_skill)}")

    src_node_ids = user
    dst_node_ids = item + num_users
    node_interact_times = timestamp
    edge_ids = np.arange(1, len(user) + 1, dtype=np.int64)

    node_raw_features = np.zeros((num_users + num_items, 1), dtype=np.float32)
    node_raw_features[num_users:, 0] = item_skill.astype(np.float32)
    edge_raw_features = np.zeros((len(user) + 1, 1), dtype=np.float32)
    edge_raw_features[1:, 0] = label

    def make(mask):
        return Data(src_node_ids[mask], dst_node_ids[mask], node_interact_times[mask], edge_ids[mask], label[mask],
                    global_indices=np.flatnonzero(mask))

    full_data = make(np.ones(len(user), dtype=bool))
    train_data = make(split_array == 0)
    val_data = make(split_array == 1)
    test_data = make(split_array == 2)
    return node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data
