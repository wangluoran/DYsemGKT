from __future__ import annotations

import numpy as np
from torch.utils.data import DataLoader

ARRAY_FIELDS = {
    "student_item": np.int32,
    "student_response": np.int64,
    "student_delta": np.float32,
    "student_mask": np.bool_,
    "same_question": np.float32,
    "same_exercise": np.float32,
    "concept_overlap": np.float32,
    "question_response": np.int64,
    "question_delta": np.float32,
    "question_mask": np.bool_,
    "self_response": np.int64,
    "self_delta": np.float32,
    "self_mask": np.bool_,
}
SCALAR_FIELDS = ["has_repeat", "repeat_count", "last_same_correct", "last_same_delta"]


def build_feature_cache(dataset, num_workers: int = 32, batch_size: int = 8192):
    n = len(dataset)
    h = dataset.history_length
    arrays = {name: np.zeros((n, h), dtype=dtype) for name, dtype in ARRAY_FIELDS.items()}
    scalars = {name: np.zeros(n, dtype=np.float32) for name in SCALAR_FIELDS}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    position = 0
    for batch in loader:
        size = batch["student_item"].shape[0]
        for name in ARRAY_FIELDS:
            arrays[name][position:position + size] = batch[name].numpy()
        for name in SCALAR_FIELDS:
            scalars[name][position:position + size] = batch[name].numpy()
        position += size
        if position % (batch_size * 50) == 0:
            print(f"  feature cache: {position}/{n}", flush=True)
    print(f"  feature cache: {n}/{n} done", flush=True)
    return {"arrays": arrays, "scalars": scalars}


def save_feature_cache(cache, path) -> None:
    payload = {f"a_{k}": v for k, v in cache["arrays"].items()}
    payload.update({f"s_{k}": v for k, v in cache["scalars"].items()})
    np.savez(str(path), **payload)


def load_feature_cache(path):
    arrays, scalars = {}, {}
    with np.load(str(path)) as handle:
        for key in handle.files:
            if key.startswith("a_"):
                arrays[key[2:]] = handle[key]
            elif key.startswith("s_"):
                scalars[key[2:]] = handle[key]
    return {"arrays": arrays, "scalars": scalars}
