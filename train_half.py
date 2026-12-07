"""Train Instant-NGP (train.py) and score it with the hash table stored in float16.

The competition scores S = P + E², with P the size of the ONNX file in MB and E
the misclassified training points. half_precision.py halves P by storing the
hash table as float16, but the rounding can flip predictions. This script trains
as train.py does, then rounds every large weight the same way half_precision.py
does, counts E with the rounded weights, exports the half-precision ONNX file
and measures its size. The sweep in sweep_half.yaml minimises log10 of that S.

    uv run python train_half.py              # one run with train.py's defaults
    uv run wandb sweep sweep_half.yaml       # or a sweep (see sweep.yaml)
"""

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import onnx
import torch
import wandb

from half_precision import to_half
from train import InstantNGP, load_points, parse_args, predict, train


def round_to_half(model, min_size):
    """Round the weights that half_precision.py stores as float16, in place."""
    for parameter in model.parameters():
        if parameter.numel() >= min_size:
            parameter.data = parameter.data.half().float()
    return model


def export_half(model, path, min_size):
    """Write the model as ONNX with float16 storage; returns the file size in MB."""
    float32_path = path.with_name(path.stem + "_float32.onnx")
    program = torch.onnx.export(
        copy.deepcopy(model).cpu().eval(),
        (torch.zeros(2, 2),),
        input_names=["coords"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch", min=1)},),
        dynamo=True,
    )
    program.save(float32_path)
    onnx.save(to_half(onnx.load(float32_path), min_size), path)
    return float32_path.stat().st_size / 1e6, path.stat().st_size / 1e6


def main():
    # train.py's flags, plus one of our own, which is taken out before them.
    extra = argparse.ArgumentParser(add_help=False)
    # Tensors with at least this many values are stored as float16 (the hash
    # table); the small MLP stays float32. The same rule as half_precision.py.
    extra.add_argument("--half_min_size", type=int, default=100_000)
    extra_args, rest = extra.parse_known_args()
    sys.argv = [sys.argv[0], *rest]
    config = {**vars(parse_args()), **vars(extra_args)}

    run = wandb.init(project="neuralearthfields-team1", config=config)
    cfg = run.config
    torch.manual_seed(cfg.seed)
    coords, targets = load_points("data/worldcover_train.parquet")
    test_coords, test_targets = load_points("data/worldcover_test.parquet")

    model = InstantNGP(
        cfg.hash_levels,
        cfg.hash_features,
        cfg.hash_log2_size,
        cfg.hash_base_resolution,
        cfg.hash_finest_resolution,
        neurons=cfg.mlp_neurons,
        layers=cfg.mlp_layers,
        seed=cfg.seed,
    ).cuda()
    start = time.perf_counter()
    steps = train(model, coords, targets, test_coords, test_targets, cfg, run)
    seconds = time.perf_counter() - start

    model = model.exportable().eval()
    parameters = sum(p.numel() for p in model.parameters())
    errors_float32 = int((predict(model, coords) != targets).sum())
    round_to_half(model, cfg.half_min_size)
    errors = int((predict(model, coords) != targets).sum())

    output = Path("outputs") / "sweep_half"
    output.mkdir(parents=True, exist_ok=True)
    size_float32, size = export_half(
        model, output / f"model_{run.id}.onnx", cfg.half_min_size
    )
    summary = {
        "parameters": parameters,
        "size_mb": size,  # P of the competition, float16 table
        "size_mb_float32": size_float32,
        "train_errors": errors,  # E after rounding to float16
        "train_errors_float32": errors_float32,
        "efficiency_score": size + errors**2,
        "log10_efficiency_score": math.log10(size + errors**2),  # sweep target
        "test_accuracy": float(
            (predict(model, test_coords) == test_targets).float().mean()
        ),
        "trained_steps": steps,
        "train_seconds": round(seconds, 1),
    }
    run.summary.update(summary)
    print(summary)

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"checkpoints/sweep_half_{run.id}.pt")
    run.finish()


if __name__ == "__main__":
    main()
