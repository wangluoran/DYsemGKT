from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

from ..io import write_json
from .data import build_official_data, get_idx_data_loader
from .evaluate import evaluate_model_link_classification
from .model import DyGKT
from .modules import MergeLayer
from .neighbors import build_neighbor_cache, gather, load_neighbor_cache, save_neighbor_cache
from .sampler import NegativeEdgeSampler, get_neighbor_sampler


@dataclass
class OfficialDyGKTConfig:
    seed: int = 42
    split: str = "cold"
    num_neighbors: int = 40
    batch_size: int = 8192
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    epochs: int = 30
    patience: int = 5
    dropout: float = 0.5
    ablation: str = "-1"
    time_dim: int = 16
    history_scope: str = "prefix"
    device: str = "auto"
    num_workers: int = 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def train_official_dygkt(data_dir: Path, output_dir: Path, config: OfficialDyGKTConfig) -> dict:
    set_seed(config.seed)
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data = build_official_data(
        data_dir, config.split,
    )

    sampler_data = train_data if config.history_scope == "train" else full_data
    train_sampler = get_neighbor_sampler(sampler_data, sample_neighbor_strategy="recent", time_scaling_factor=1e-6, seed=0)
    eval_sampler = get_neighbor_sampler(sampler_data, sample_neighbor_strategy="recent", time_scaling_factor=1e-6, seed=1)

    cache_path = data_dir / f"neighbor_cache_{config.history_scope}_{config.num_neighbors}.npz"
    if cache_path.exists():
        neighbor_cache = load_neighbor_cache(cache_path)
        print(f"neighbor cache loaded: {cache_path}", flush=True)
    else:
        print(f"building neighbor cache (history_scope={config.history_scope}) ...", flush=True)
        neighbor_cache = build_neighbor_cache(full_data, train_sampler, config.num_neighbors)
        save_neighbor_cache(neighbor_cache, cache_path)
        print(f"neighbor cache saved: {cache_path}", flush=True)
    train_neg = NegativeEdgeSampler(train_data.src_node_ids, train_data.dst_node_ids)
    val_neg = NegativeEdgeSampler(full_data.src_node_ids, full_data.dst_node_ids, seed=0)
    test_neg = NegativeEdgeSampler(full_data.src_node_ids, full_data.dst_node_ids, seed=2)

    train_loader = get_idx_data_loader(list(range(train_data.num_interactions)), config.batch_size, shuffle=False)
    val_loader = get_idx_data_loader(list(range(val_data.num_interactions)), config.batch_size, shuffle=False)
    test_loader = get_idx_data_loader(list(range(test_data.num_interactions)), config.batch_size, shuffle=False)

    device_name = "cuda" if config.device == "auto" and torch.cuda.is_available() else config.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)

    print(
        f"official_dygkt config: device={device} split={config.split} epochs={config.epochs} "
        f"patience={config.patience} batch_size={config.batch_size} learning_rate={config.learning_rate:g} "
        f"num_neighbors={config.num_neighbors} time_dim={config.time_dim} history_scope={config.history_scope} dropout={config.dropout:g} "
        f"ablation={config.ablation}",
        flush=True,
    )
    print(
        f"dataset sizes: train={train_data.num_interactions} "
        f"validation={val_data.num_interactions} test={test_data.num_interactions}",
        flush=True,
    )

    backbone = DyGKT(
        node_raw_features=node_raw_features,
        edge_raw_features=edge_raw_features,
        time_dim=config.time_dim,
        num_neighbors=config.num_neighbors,
        ablation=config.ablation,
        dropout=config.dropout,
        device=str(device),
    )
    link_predictor = MergeLayer(input_dim1=64, input_dim2=64, hidden_dim=64, output_dim=1)
    model = nn.Sequential(backbone, link_predictor).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.BCELoss()

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "config.json", asdict(config))

    best_score = None
    stale = 0
    history = []
    run_start = time.monotonic()

    for epoch in range(1, config.epochs + 1):
        model.train()
        backbone.set_neighbor_sampler(train_sampler)
        losses = []
        epoch_start = time.monotonic()
        total_batches = len(train_loader)
        progress_every = max(1, min(50, total_batches // 10))
        print(f"epoch {epoch}/{config.epochs} start, train batches={total_batches}", flush=True)
        for batch_index, indices in enumerate(train_loader, start=1):
            indices = indices.numpy()
            src = train_data.src_node_ids[indices]
            dst = train_data.dst_node_ids[indices]
            times = train_data.node_interact_times[indices]
            edge_ids = train_data.edge_ids[indices]
            labels = torch.tensor(train_data.labels[indices], dtype=torch.float32, device=device)
            global_indices = train_data.global_indices[indices]
            src_emb, dst_emb = backbone.compute_src_dst_node_temporal_embeddings(
                src, edge_ids, times, dst,
                src_neighbors=gather(neighbor_cache, global_indices, "src"),
                dst_neighbors=gather(neighbor_cache, global_indices, "dst"),
            )
            predicts = link_predictor(src_emb, dst_emb).squeeze(-1).sigmoid()
            loss = criterion(predicts, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if batch_index == 1 or batch_index == total_batches or batch_index % progress_every == 0:
                elapsed = time.monotonic() - epoch_start
                batches_per_second = batch_index / max(elapsed, 1e-9)
                eta_epoch = (total_batches - batch_index) / max(batches_per_second, 1e-9)
                print(
                    f"  train progress: batch {batch_index}/{total_batches} loss={losses[-1]:.4f} "
                    f"avg_loss={float(np.mean(losses)):.4f} speed={batches_per_second:.2f} batch/s "
                    f"eta_epoch={_format_duration(eta_epoch)}",
                    flush=True,
                )

        print(f"epoch {epoch}/{config.epochs} validation start", flush=True)
        _, val_metrics = evaluate_model_link_classification(
            model_name="DyGKT", model=model, neighbor_sampler=eval_sampler,
            evaluate_idx_data_loader=val_loader, evaluate_neg_edge_sampler=val_neg,
            evaluate_data=val_data, loss_func=criterion, num_neighbors=config.num_neighbors, neighbor_cache=neighbor_cache,
        )
        validation = val_metrics[0]
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation": validation}
        history.append(row)
        epoch_seconds = time.monotonic() - epoch_start
        elapsed_run = time.monotonic() - run_start
        average_epoch = elapsed_run / epoch
        eta_run = average_epoch * (config.epochs - epoch)
        print(
            f"epoch {epoch}/{config.epochs} done in {_format_duration(epoch_seconds)} "
            f"loss={row['train_loss']:.4f} val_auc={validation['roc_auc']:.4f} "
            f"val_ap={validation['average_precision']:.4f} elapsed={_format_duration(elapsed_run)} "
            f"eta_total={_format_duration(eta_run)}",
            flush=True,
        )

        indicator = [validation["average_precision"], validation["roc_auc"]]
        if best_score is None or all(value >= best for value, best in zip(indicator, best_score)):
            best_score = indicator
            stale = 0
            torch.save({"model": model.state_dict(), "config": asdict(config)}, output_dir / "best.pt")
            print(f"  checkpoint saved: {output_dir / 'best.pt'}", flush=True)
        else:
            stale += 1
            print(f"  no validation improvement, stale={stale}/{config.patience}", flush=True)
            if stale >= config.patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break

    checkpoint = torch.load(output_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    print("final validation and test evaluation start", flush=True)
    _, val_metrics = evaluate_model_link_classification(
        model_name="DyGKT", model=model, neighbor_sampler=eval_sampler,
        evaluate_idx_data_loader=val_loader, evaluate_neg_edge_sampler=val_neg,
        evaluate_data=val_data, loss_func=criterion, num_neighbors=config.num_neighbors, neighbor_cache=neighbor_cache,
    )
    _, test_metrics = evaluate_model_link_classification(
        model_name="DyGKT", model=model, neighbor_sampler=eval_sampler,
        evaluate_idx_data_loader=test_loader, evaluate_neg_edge_sampler=test_neg,
        evaluate_data=test_data, loss_func=criterion, num_neighbors=config.num_neighbors, neighbor_cache=neighbor_cache,
    )
    result = {
        "best_validation": val_metrics[0],
        "test": test_metrics[0],
        "epochs": len(history),
        "split_counts": {
            "train": train_data.num_interactions,
            "validation": val_data.num_interactions,
            "test": test_data.num_interactions,
        },
        "history": history,
    }
    write_json(output_dir / "metrics.json", result)
    print(
        f"test roc_auc={result['test']['roc_auc']:.5f} "
        f"average_precision={result['test']['average_precision']:.5f}",
        flush=True,
    )
    return result
