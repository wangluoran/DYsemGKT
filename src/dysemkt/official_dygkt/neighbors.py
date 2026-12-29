from __future__ import annotations

from pathlib import Path

import numpy as np


def build_neighbor_cache(data, sampler, num_neighbors, chunk=65536, verbose=True):
    """Precompute recent-N neighbors for every event's src and dst node."""
    n = data.num_interactions
    src_ids = np.zeros((n, num_neighbors), dtype=np.int32)
    src_edges = np.zeros((n, num_neighbors), dtype=np.int32)
    src_times = np.zeros((n, num_neighbors), dtype=np.float32)
    dst_ids = np.zeros((n, num_neighbors), dtype=np.int32)
    dst_edges = np.zeros((n, num_neighbors), dtype=np.int32)
    dst_times = np.zeros((n, num_neighbors), dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        src = data.src_node_ids[start:stop]
        dst = data.dst_node_ids[start:stop]
        times = data.node_interact_times[start:stop]
        s_ids, s_edges, s_times = sampler.get_historical_neighbors(src, times, num_neighbors)
        d_ids, d_edges, d_times = sampler.get_historical_neighbors(dst, times, num_neighbors)
        src_ids[start:stop] = s_ids
        src_edges[start:stop] = s_edges
        src_times[start:stop] = s_times
        dst_ids[start:stop] = d_ids
        dst_edges[start:stop] = d_edges
        dst_times[start:stop] = d_times
        if verbose:
            print(f"  neighbor cache: {stop}/{n}", flush=True)
    return {
        "src_ids": src_ids, "src_edges": src_edges, "src_times": src_times,
        "dst_ids": dst_ids, "dst_edges": dst_edges, "dst_times": dst_times,
    }


def save_neighbor_cache(cache, path):
    np.savez(str(path), **cache)


def load_neighbor_cache(path):
    with np.load(str(path)) as handle:
        return {name: handle[name] for name in handle.files}


def gather(cache, global_indices, prefix):
    ids = cache[f"{prefix}_ids"][global_indices].astype(np.int64)
    edges = cache[f"{prefix}_edges"][global_indices].astype(np.int64)
    times = cache[f"{prefix}_times"][global_indices]
    return ids, edges, times
