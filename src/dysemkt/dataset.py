from __future__ import annotations

from bisect import bisect_left
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import read_json, to_seconds


def compute_global_stats(data: ProcessedData, train_mask: np.ndarray) -> np.ndarray:
    """Compute per-question global statistics from training data only.

    Returns (num_items, 3): [avg_correctness, log(1+attempts), avg_log_time]
    """
    num_items = len(data.question_features)
    correct = np.zeros(num_items, dtype=np.float64)
    counts = np.zeros(num_items, dtype=np.float64)
    time_sum = np.zeros(num_items, dtype=np.float64)

    train_idx = np.flatnonzero(train_mask)
    items = data.item[train_idx]
    labels = data.label[train_idx]
    timestamps = data.timestamp[train_idx]

    for i, it in enumerate(items):
        correct[it] += labels[i]
        counts[it] += 1.0
        # Average inter-event time as a proxy for time spent
        if i > 0 and train_idx[i] == train_idx[i - 1] + 1:
            pass  # not computing per-item time for now, use 0
    # Approximate: use overall timestamp span per item
    for it in range(num_items):
        item_events = np.flatnonzero((items == it))
        if len(item_events) > 1:
            time_sum[it] = float(timestamps[item_events[-1]] - timestamps[item_events[0]])

    avg_correct = np.divide(correct, counts, where=counts > 0, out=np.full_like(correct, 0.5))
    log_attempts = np.log1p(counts) / 10.0
    mean_log_time = np.log1p(np.divide(time_sum, counts, where=counts > 0, out=np.zeros_like(time_sum)))
    avg_log_time = (mean_log_time - data.log_delta_mean) / data.log_delta_std

    return np.stack([avg_correct, log_attempts, avg_log_time], axis=-1).astype(np.float32)



def compute_item_difficulty(data: ProcessedData, train_mask: np.ndarray, concept_stats: np.ndarray | None = None,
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


def compute_concept_stats(data: ProcessedData, train_mask: np.ndarray) -> np.ndarray:
    """按同概念的其他题目聚合训练统计，给冷启动测试题提供非默认难度先验。

    Returns (num_items, 3): [avg_correctness, log(1+attempts), avg_log_time].
    """
    num_items = len(data.question_features)
    correct = np.zeros(num_items, dtype=np.float64)
    counts = np.zeros(num_items, dtype=np.float64)
    time_sum = np.zeros(num_items, dtype=np.float64)

    train_idx = np.flatnonzero(train_mask)
    items = data.item[train_idx]
    labels = data.label[train_idx]
    timestamps = data.timestamp[train_idx]

    np.add.at(correct, items, labels.astype(np.float64))
    np.add.at(counts, items, 1.0)

    for it in range(num_items):
        item_events = np.flatnonzero((items == it))
        if len(item_events) > 1:
            time_sum[it] = float(timestamps[item_events[-1]] - timestamps[item_events[0]])

    concept_items = {}
    for item, concepts in enumerate(data.item_concepts):
        for concept in concepts:
            concept_items.setdefault(concept, []).append(item)

    out_correct = np.full(num_items, 0.5, dtype=np.float64)
    out_attempts = np.zeros(num_items, dtype=np.float64)
    out_time = np.zeros(num_items, dtype=np.float64)

    for item in range(num_items):
        concepts = data.item_concepts[item]
        if not concepts:
            continue
        peers = set()
        for concept in concepts:
            for other in concept_items.get(concept, []):
                if other != item:
                    peers.add(other)
        if not peers:
            continue
        peer_array = np.asarray(sorted(peers), dtype=np.int64)
        sum_correct = correct[peer_array].sum()
        sum_count = counts[peer_array].sum()
        if sum_count > 0:
            out_correct[item] = sum_correct / sum_count
            out_attempts[item] = np.log1p(sum_count) / 10.0
            sum_time = time_sum[peer_array].sum()
            if sum_time > 0:
                mean_log_time = np.log1p(sum_time / sum_count)
                out_time[item] = (mean_log_time - data.log_delta_mean) / data.log_delta_std

    return np.stack([out_correct, out_attempts, out_time], axis=-1).astype(np.float32)



class ProcessedData:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        with np.load(self.directory / "events.npz") as values:
            for name in values.files:
                setattr(self, name, values[name])
        # Normalise event timestamps to seconds (handles millisecond datasets).
        self.timestamp = to_seconds(self.timestamp)
        self.question_features = np.load(self.directory / "question_features.npy").astype(np.float32)
        self.metadata = read_json(self.directory / "metadata.json")
        self.mappings = read_json(self.directory / "mappings.json")
        self.question_context = read_json(self.directory / "question_context.json")
        size = len(self.user)
        if any(len(getattr(self, name)) != size for name in ("item", "timestamp", "label", "temporal_split", "cold_split")):
            raise ValueError("event arrays have inconsistent lengths")
        # 考试式合成数据集会保留原始时间戳但重排事件，故允许时间戳非单调。
        if not self.metadata.get("reordered_events", False) and np.any(np.diff(self.timestamp) < 0):
            raise ValueError("events must be globally chronological")
        if len(self.question_context) != len(self.question_features):
            raise ValueError("question context and feature rows are not aligned")
        if [row["problem_id"] for row in self.question_context] != self.mappings["items"]:
            raise ValueError("question context does not follow the dense item mapping")
        exercise_values = sorted({str(row.get("exercise_id") or "") for row in self.question_context})
        exercise_to_idx = {value: idx for idx, value in enumerate(exercise_values) if value}
        self.item_exercise = np.asarray([
            exercise_to_idx.get(str(row.get("exercise_id") or ""), -1)
            for row in self.question_context
        ], dtype=np.int64)
        self.item_concepts = [
            frozenset(str(value) for value in (row.get("concepts") or []) if str(value).strip())
            for row in self.question_context
        ]
        # Log-time normalisation statistics (training events only, leak-safe).
        self.log_delta_mean, self.log_delta_std = self._log_delta_stats()

    def _log_delta_stats(self) -> tuple[float, float]:
        """Mean/std of log1p(inter-event gap) over consecutive training events.

        Inter-event gaps have dataset-specific magnitudes (seconds vs days), so
        the model standardises log1p(delta) with these per-dataset statistics
        instead of a hard-coded divisor.
        """
        return self.fit_time_statistics(self.cold_split == 0)

    def fit_time_statistics(self, train_mask: np.ndarray) -> tuple[float, float]:
        """仅用所选训练事件，按学生和时间排序，包含合法零间隔。"""
        indices = np.flatnonzero(train_mask)
        indices = indices[np.lexsort((indices, self.user[indices]))]
        users = self.user[indices]
        timestamp = self.timestamp[indices].astype(np.float64)
        gaps = np.diff(timestamp)[users[1:] == users[:-1]]
        gaps = gaps[gaps >= 0]
        if gaps.size == 0:
            return 0.0, 1.0
        logs = np.log1p(gaps)
        self.log_delta_mean = float(logs.mean())
        self.log_delta_std = max(float(logs.std()), 1.0)
        return self.log_delta_mean, self.log_delta_std


def _item_concept_masks(data: ProcessedData) -> list[int]:
    """把每道题的概念集合编码为整数位图，便于快速计算 Jaccard 重合度。"""
    index: dict[str, int] = {}
    masks: list[int] = []
    for concepts in data.item_concepts:
        mask = 0
        for concept in concepts:
            mask |= 1 << index.setdefault(concept, len(index))
        masks.append(mask)
    return masks


def build_history_cache(
    data: ProcessedData,
    allowed_mask: np.ndarray,
    history_length: int = 40,
    semantic_extra: int = 0,
    cache_path: Path | None = None,
    retrieval: str = "hybrid",
) -> np.ndarray:
    """Precompute retrieval results for all events.

    retrieval="hybrid": forced recent 16 + semantic-similarity top 24 (N=40)
    retrieval="recent": simple last N (pure recency baseline)
    retrieval="concept": forced recent 16 + concept-overlap/cosine top 24 (N=40)
    retrieval="semantic": pure BGE-cosine top-N over prior history (no forced recent)

    Returns (num_events, history_length) int64 array of event indices, with -1 for padding.
    """
    # Build user_events from allowed_mask (same as TemporalHistoryDataset)
    user_events: dict[int, list[int]] = {}
    for event in np.flatnonzero(allowed_mask):
        user_events.setdefault(int(data.user[event]), []).append(int(event))

    n_total = len(data.user)
    total_len = history_length + (semantic_extra if retrieval == "hybrid" else 0)
    cache = np.full((n_total, total_len), -1, dtype=np.int64)

    if retrieval == "recent":
        # Pure recent-N: just take the last history_length items
        for event in range(n_total):
            user = int(data.user[event])
            values = user_events.get(user, [])
            end = bisect_left(values, event)
            all_history = values[:end]
            if all_history:
                selected = all_history[-history_length:]
                cache[event, -len(selected):] = selected
            if (event + 1) % 100_000 == 0:
                print(f"  recent cache: {event+1}/{n_total} events processed", flush=True)
        print(f"  recent cache: {n_total}/{n_total} events done", flush=True)
        if cache_path is not None:
            np.save(cache_path, cache)
            print(f"  recent cache saved to {cache_path}", flush=True)
        return cache

    if retrieval == "concept":
        # Mixed retrieval: candidate pool = last 256 prior events + concept buckets,
        # scored by 0.5 * concept Jaccard + 0.5 * cosine. Row length stays at N so
        # the comparison against hybrid is not confounded by fewer context items.
        n_forced = min(16, history_length)
        n_scored = history_length - n_forced
        candidate_pool = 256
        per_concept = 40
        masks = _item_concept_masks(data)
        total_users = len(user_events)
        for user_no, (user, values) in enumerate(user_events.items(), 1):
            concept_events: dict[str, list[int]] = {}
            for pos, event in enumerate(values):
                item = int(data.item[event])
                item_mask = masks[item]
                recent = values[max(0, pos - n_forced):pos]
                if pos <= n_forced:
                    selected = values[max(0, pos - history_length):pos]
                else:
                    start = max(0, pos - n_forced - candidate_pool)
                    pool = values[start:pos - n_forced]
                    bucket: set[int] = set()
                    for concept in data.item_concepts[item]:
                        bucket.update(concept_events.get(concept, ()))
                    bucket.difference_update(pool)
                    bucket.difference_update(recent)
                    bucket = [e for e in bucket if int(data.item[e]) != item]
                    cand = np.asarray(pool + sorted(bucket), dtype=np.int64)
                    if cand.size == 0:
                        selected = recent
                    else:
                        cand_items = data.item[cand]
                        cosine = (
                            data.question_features[cand_items] @ data.question_features[item]
                        ).astype(np.float64)
                        jaccard = np.zeros(len(cand), dtype=np.float64)
                        for k in range(len(pool), len(cand)):
                            other = masks[int(cand_items[k])]
                            jaccard[k] = (other & item_mask).bit_count() / max(
                                1, (other | item_mask).bit_count()
                            )
                        score = 0.5 * jaccard + 0.5 * cosine
                        score[cand_items == item] = -np.inf
                        order = np.argsort(-score, kind="stable")[:n_scored]
                        top = [int(cand[i]) for i in order if np.isfinite(score[i])]
                        selected = sorted(set(recent + top))
                if selected:
                    cache[event, -len(selected):] = selected
                for concept in data.item_concepts[item]:
                    bucket_events = concept_events.setdefault(concept, [])
                    bucket_events.append(event)
                    if len(bucket_events) > per_concept:
                        del bucket_events[0]
            if user_no % 2000 == 0:
                print(f"  concept cache: {user_no}/{total_users} users processed", flush=True)
        print(f"  concept cache: {total_users}/{total_users} users done", flush=True)
        if cache_path is not None:
            np.save(cache_path, cache)
            print(f"  concept cache saved to {cache_path}", flush=True)
        return cache

    if retrieval == "semantic":
        # Pure semantic: top-N by BGE cosine over the most recent max_candidates prior events.
        n_scored = history_length
        max_candidates = 1024
        for event in range(n_total):
            user = int(data.user[event])
            item = int(data.item[event])
            values = user_events.get(user, [])
            end = bisect_left(values, event)
            all_history = values[:end]
            if not all_history:
                continue
            if len(all_history) > max_candidates:
                cand = np.asarray(all_history[-max_candidates:], dtype=np.int64)
            else:
                cand = np.asarray(all_history, dtype=np.int64)
            cand_items = data.item[cand]
            score = (data.question_features[cand_items] @ data.question_features[item]).astype(np.float64)
            score[cand_items == item] = -np.inf
            order = np.argsort(-score, kind="stable")[:n_scored]
            top = [int(cand[i]) for i in order if np.isfinite(score[i])]
            if top:
                cache[event, -len(top):] = sorted(top)
            if (event + 1) % 100_000 == 0:
                print(f"  semantic cache: {event+1}/{n_total} events processed", flush=True)
        print(f"  semantic cache: {n_total}/{n_total} events done", flush=True)
        if cache_path is not None:
            np.save(cache_path, cache)
            print(f"  semantic cache saved to {cache_path}", flush=True)
        return cache

    n_recent = history_length
    n_scored = semantic_extra
    max_candidates = 1024

    for event in range(n_total):
        user = int(data.user[event])
        item = int(data.item[event])
        values = user_events.get(user, [])
        end = bisect_left(values, event)
        all_history = values[:end]

        if len(all_history) <= n_recent:
            selected = all_history
        else:
            recent = all_history[-n_recent:]
            prior = all_history[:-n_recent]
            if n_scored > 0 and prior:
                if len(prior) > max_candidates:
                    cand = np.asarray(prior[-max_candidates:], dtype=np.int64)
                else:
                    cand = np.asarray(prior, dtype=np.int64)
                cand_items = data.item[cand]
                score = (data.question_features[cand_items] @ data.question_features[item]).astype(np.float64)
                score[cand_items == item] = -np.inf  # exclude same question (label leak)
                order = np.argsort(-score, kind="stable")[:n_scored]
                top = [int(cand[i]) for i in order if np.isfinite(score[i])]
                selected = sorted(set(recent + top))
            else:
                selected = recent

        if selected:
            cache[event, -len(selected):] = selected

        if (event + 1) % 100_000 == 0:
            print(f"  history cache: {event+1}/{n_total} events processed", flush=True)

    print(f"  history cache: {n_total}/{n_total} events done", flush=True)

    if cache_path is not None:
        np.save(cache_path, cache)
        print(f"  history cache saved to {cache_path}", flush=True)

    return cache


class TemporalHistoryDataset(Dataset):
    """Creates leak-safe two-sided histories for selected prediction events."""

    def __init__(
        self,
        data: ProcessedData,
        indices: np.ndarray,
        history_length: int = 40,
        allowed_history: np.ndarray | None = None,
        global_stats: np.ndarray | None = None,
        history_cache: np.ndarray | None = None,
        retrieval: str = "hybrid",
        feature_cache: dict | None = None,
        item_difficulty: np.ndarray | None = None,
    ) -> None:
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.history_length = history_length
        self.retrieval = retrieval
        if history_length < 1:
            raise ValueError("history_length must be positive")
        if allowed_history is None:
            allowed_history = np.ones(len(data.user), dtype=bool)
        allowed = np.asarray(allowed_history, dtype=bool)
        self.user_events: dict[int, list[int]] = {}
        self.item_events: dict[int, list[int]] = {}
        for event in np.flatnonzero(allowed):
            self.user_events.setdefault(int(data.user[event]), []).append(int(event))
            self.item_events.setdefault(int(data.item[event]), []).append(int(event))

        # Precomputed history cache: (num_events, history_length), -1 = padding
        self.history_cache = history_cache
        self.feature_cache = feature_cache

        # 题目难度先验: (num_items, 3) — [正确率, log1p(作答数)/10, 作答数是否充足]
        if item_difficulty is not None:
            self.item_difficulty = np.asarray(item_difficulty, dtype=np.float32)
        else:
            self.item_difficulty = np.zeros((len(data.question_features), 3), dtype=np.float32)

        # Per-question global stats: (num_items, 3) — [avg_correctness, log_attempts, avg_log_time]
        if global_stats is not None:
            self.global_stats = np.asarray(global_stats, dtype=np.float32)
        else:
            self.global_stats = np.zeros((len(data.question_features), 3), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.indices)

    def _history(self, mapping: dict[int, list[int]], key: int, event: int) -> list[int]:
        values = mapping.get(key, [])
        end = bisect_left(values, event)
        return values[max(0, end - self.history_length) : end]

    def _hybrid_retrieval(self, user: int, event: int, current_item: int) -> list[int]:
        """Retrieve history for one event.

        retrieval="hybrid": forced recent 16 + semantic-similarity top 24 = max 40 items
        retrieval="recent": pure last-N (no structure scoring)
        """
        if self.retrieval == "recent":
            values = self.user_events.get(user, [])
            end = bisect_left(values, event)
            return values[max(0, end - self.history_length):end]

        if self.retrieval == "concept":
            values = self.user_events.get(user, [])
            end = bisect_left(values, event)
            all_history = values[:end]
            n_forced = min(16, self.history_length)
            n_scored = self.history_length - n_forced
            if len(all_history) <= n_forced:
                return all_history
            recent = all_history[-n_forced:]
            prior = all_history[:-n_forced]
            pool = prior[-256:]
            pool_set = set(pool)
            target_concepts = self.data.item_concepts[current_item]
            bucket = {
                e for e in prior
                if e not in pool_set
                and int(self.data.item[e]) != current_item
                and target_concepts & self.data.item_concepts[int(self.data.item[e])]
            }
            remaining = pool + sorted(bucket)
            if not remaining:
                return recent
            masks = _item_concept_masks(self.data)
            target_mask = masks[current_item]
            cand = np.asarray(remaining, dtype=np.int64)
            cand_items = self.data.item[cand]
            cosine = (
                self.data.question_features[cand_items] @ self.data.question_features[current_item]
            ).astype(np.float64)
            jaccard = np.zeros(len(cand), dtype=np.float64)
            for k, other_item in enumerate(cand_items):
                other = masks[int(other_item)]
                jaccard[k] = (other & target_mask).bit_count() / max(1, (other | target_mask).bit_count())
            score = 0.5 * jaccard + 0.5 * cosine
            score[cand_items == current_item] = -np.inf
            order = np.argsort(-score, kind="stable")[:n_scored]
            return sorted(set(recent + [int(cand[i]) for i in order if np.isfinite(score[i])]))

        """Hybrid retrieval: forced recent 16 + semantic-similarity top 24 = max 40 items.

        Score = cosine(question embedding of current item, question embedding of
        history item). Same-question excluded from the scored pool for label-leak
        prevention, but allowed in the forced-recent window. Candidate pool is
        capped at 256 for performance.
        """
        values = self.user_events.get(user, [])
        end = bisect_left(values, event)
        all_history = values[:end]

        n_forced = min(16, self.history_length)
        n_scored = self.history_length - n_forced
        candidate_pool = 256

        if len(all_history) <= n_forced:
            return all_history

        # Force most recent N
        recent = all_history[-n_forced:]
        remaining = all_history[:-n_forced]

        # Cap candidate pool for performance
        if len(remaining) > candidate_pool:
            remaining = remaining[-candidate_pool:]

        # Pure semantic relevance: cosine of question embeddings
        qf = self.data.question_features
        cand = np.asarray(remaining, dtype=np.int64)
        cand_items = self.data.item[cand]
        score = (qf[cand_items] @ qf[current_item]).astype(np.float64)
        score[cand_items == current_item] = -np.inf  # exclude same question (label leak)
        order = np.argsort(-score)[:n_scored]
        top_scored = [int(cand[i]) for i in order if np.isfinite(score[i])]

        # Merge and sort by event index (chronological order)
        merged = sorted(set(recent + top_scored))

        return merged

    def _padded(self, events: list[int], current_time: int, include_items: bool) -> dict[str, torch.Tensor]:
        length = self.history_length
        valid = len(events)
        labels = np.zeros(length, dtype=np.int64)
        deltas = np.zeros(length, dtype=np.float32)
        mask = np.zeros(length, dtype=bool)
        items = np.zeros(length, dtype=np.int64)
        if valid:
            start = length - valid
            event_array = np.asarray(events, dtype=np.int64)
            labels[start:] = self.data.label[event_array].astype(np.int64)
            deltas[start:] = np.maximum(0, current_time - self.data.timestamp[event_array]).astype(np.float32)
            mask[start:] = True
            if include_items:
                items[start:] = self.data.item[event_array]
        result = {
            "response": torch.from_numpy(labels),
            "delta": torch.from_numpy(deltas),
            "mask": torch.from_numpy(mask),
        }
        if include_items:
            result["item"] = torch.from_numpy(items)
        return result

    def _student_structure(self, events: list[int], current_item: int, current_time: int) -> dict[str, torch.Tensor]:
        length = self.history_length
        same_question = np.zeros(length, dtype=np.float32)
        same_exercise = np.zeros(length, dtype=np.float32)
        concept_overlap = np.zeros(length, dtype=np.float32)
        if events:
            start = length - len(events)
            history_items = self.data.item[np.asarray(events, dtype=np.int64)]
            same_question[start:] = history_items == current_item
            current_exercise = int(self.data.item_exercise[current_item])
            if current_exercise >= 0:
                same_exercise[start:] = self.data.item_exercise[history_items] == current_exercise
            current_concepts = self.data.item_concepts[current_item]
            for offset, history_item in enumerate(history_items, start=start):
                history_concepts = self.data.item_concepts[int(history_item)]
                union = current_concepts | history_concepts
                concept_overlap[offset] = len(current_concepts & history_concepts) / len(union) if union else 0.0

        repeated_positions = np.flatnonzero(same_question)
        has_repeat = float(len(repeated_positions) > 0)
        repeat_count = float(len(repeated_positions))
        last_correct = 0.0
        last_delta = 0.0
        if repeated_positions.size:
            history_position = int(repeated_positions[-1] - (length - len(events)))
            last_event = events[history_position]
            last_correct = float(self.data.label[last_event])
            last_delta = float(max(0, current_time - float(self.data.timestamp[last_event])))
        return {
            "same_question": torch.from_numpy(same_question),
            "same_exercise": torch.from_numpy(same_exercise),
            "concept_overlap": torch.from_numpy(concept_overlap),
            "has_repeat": torch.tensor(has_repeat, dtype=torch.float32),
            "repeat_count": torch.tensor(repeat_count, dtype=torch.float32),
            "last_same_correct": torch.tensor(last_correct, dtype=torch.float32),
            "last_same_delta": torch.tensor(last_delta, dtype=torch.float32),
        }

    def _from_feature_cache(self, event: int) -> dict[str, torch.Tensor]:
        arrays = self.feature_cache["arrays"]
        scalars = self.feature_cache["scalars"]
        item = int(self.data.item[event])
        return {
            "event": torch.tensor(event),
            "item": torch.tensor(item),
            "label": torch.tensor(float(self.data.label[event]), dtype=torch.float32),
            "student_item": torch.from_numpy(arrays["student_item"][event].astype(np.int64)),
            "student_response": torch.from_numpy(arrays["student_response"][event].astype(np.int64)),
            "student_delta": torch.from_numpy(arrays["student_delta"][event]),
            "student_mask": torch.from_numpy(arrays["student_mask"][event]),
            "same_question": torch.from_numpy(arrays["same_question"][event]),
            "same_exercise": torch.from_numpy(arrays["same_exercise"][event]),
            "concept_overlap": torch.from_numpy(arrays["concept_overlap"][event]),
            "has_repeat": torch.tensor(float(scalars["has_repeat"][event]), dtype=torch.float32),
            "repeat_count": torch.tensor(float(scalars["repeat_count"][event]), dtype=torch.float32),
            "last_same_correct": torch.tensor(float(scalars["last_same_correct"][event]), dtype=torch.float32),
            "last_same_delta": torch.tensor(float(scalars["last_same_delta"][event]), dtype=torch.float32),
            "question_response": torch.from_numpy(arrays["question_response"][event].astype(np.int64)),
            "question_delta": torch.from_numpy(arrays["question_delta"][event]),
            "question_mask": torch.from_numpy(arrays["question_mask"][event]),
            "self_response": torch.from_numpy(arrays["self_response"][event].astype(np.int64)),
            "self_delta": torch.from_numpy(arrays["self_delta"][event]),
            "self_mask": torch.from_numpy(arrays["self_mask"][event]),
            "global_stats": torch.from_numpy(self.global_stats[item]),
            "item_difficulty": torch.from_numpy(self.item_difficulty[item]),
            "previous_gap": torch.tensor(
                self._previous_gap(int(self.data.user[event]), event), dtype=torch.float32
            ),
        }

    def _previous_gap(self, user: int, event: int) -> float:
        """该学生紧邻上一条作答与当前事件的间隔（秒），无上一条则为 -1。"""
        values = self.user_events.get(user, [])
        end = bisect_left(values, event)
        if end == 0:
            return -1.0
        return float(max(0.0, float(self.data.timestamp[event]) - float(self.data.timestamp[values[end - 1]])))

    def __getitem__(self, position: int) -> dict[str, torch.Tensor]:
        event = int(self.indices[position])
        if self.feature_cache is not None:
            return self._from_feature_cache(event)
        user = int(self.data.user[event])
        item = int(self.data.item[event])
        current_time = float(self.data.timestamp[event])
        if self.history_cache is not None:
            row = self.history_cache[event]
            student_events = [int(e) for e in row[row >= 0].tolist()]
        else:
            student_events = self._hybrid_retrieval(user, event, item)
        student = self._padded(student_events, current_time, True)
        structure = self._student_structure(student_events, item, current_time)
        question = self._padded(self._history(self.item_events, item, event), current_time, False)

        # Self-history: student's own past interactions with THIS specific question
        self_events = [e for e in student_events if int(self.data.item[e]) == item]
        self_history = self._padded(self_events, current_time, False)

        return {
            "event": torch.tensor(event),
            "item": torch.tensor(item),
            "label": torch.tensor(self.data.label[event], dtype=torch.float32),
            "student_item": student["item"],
            "student_response": student["response"],
            "student_delta": student["delta"],
            "student_mask": student["mask"],
            "same_question": structure["same_question"],
            "same_exercise": structure["same_exercise"],
            "concept_overlap": structure["concept_overlap"],
            "has_repeat": structure["has_repeat"],
            "repeat_count": structure["repeat_count"],
            "last_same_correct": structure["last_same_correct"],
            "last_same_delta": structure["last_same_delta"],
            "question_response": question["response"],
            "question_delta": question["delta"],
            "question_mask": question["mask"],
            "self_response": self_history["response"],
            "self_delta": self_history["delta"],
            "self_mask": self_history["mask"],
            "global_stats": torch.from_numpy(self.global_stats[item]),
            "item_difficulty": torch.from_numpy(self.item_difficulty[item]),
            "previous_gap": torch.tensor(self._previous_gap(user, event), dtype=torch.float32),
        }
