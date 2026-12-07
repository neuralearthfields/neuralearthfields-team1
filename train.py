"""Fit Instant-NGP to the land-cover map and log the run to Weights & Biases.

Longitude and latitude are the x and y of an image whose pixels are the 5.5
million training points, and the model is Instant-NGP (Müller et al., 2022,
https://arxiv.org/abs/2201.05989): a multiresolution hash grid and a small
fully fused MLP, both from tiny-cuda-nn, trained with Instant-NGP's Adam.
tiny-cuda-nn needs a GPU and a separate install (see sweep.yaml).

Run it alone (`uv run python train.py`) or let a sweep call it (sweep.yaml).
"""

import argparse
import math
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import tinycudann
import torch
import torch.nn.functional as F
import wandb
from torch import nn

# The 11 WorldCover class codes, in the order the competition expects.
CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")
NUM_CLASSES = len(CLASS_CODES)


def parse_args():
    """Defaults: the best setting found (6,610,944 parameters, no training errors)."""
    parser = argparse.ArgumentParser()
    # The hash grid, with the names of the Instant-NGP paper in brackets.
    parser.add_argument("--hash_levels", type=int, default=12)  # L
    parser.add_argument("--hash_features", type=int, default=4)  # F
    parser.add_argument("--hash_log2_size", type=int, default=18)  # log2 T
    parser.add_argument("--hash_base_resolution", type=int, default=16)  # N_min
    parser.add_argument("--hash_finest_resolution", type=int, default=8192)  # N_max
    # The fully fused MLP: ReLU, no biases.
    parser.add_argument(
        "--mlp_neurons", type=int, choices=[16, 32, 64, 128], default=32
    )
    parser.add_argument("--mlp_layers", type=int, default=2)  # hidden layers
    # Training. The learning rate falls smoothly to learning_rate * lr_final_factor.
    parser.add_argument("--learning_rate", type=float, default=5.5e-3)
    parser.add_argument("--lr_final_factor", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=262144)
    parser.add_argument("--train_steps", type=int, default=100_000)
    # Early stopping on the training loss, its median over eval_every steps (some
    # steps have loss spikes, which would dominate an average): stop after
    # `patience` medians in a row without an improvement of `min_delta`.
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--early_stopping_patience", type=int, default=20)  # 0 = off
    parser.add_argument("--early_stopping_min_delta", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_points(path):
    """The (lon, lat) points of a WorldCover file and their class indices, on GPU."""
    table = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(table["geometry"], "x").to_numpy()
    lat = pc.struct_field(table["geometry"], "y").to_numpy()
    coords = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
    targets = torch.from_numpy(
        np.searchsorted(CLASS_CODES, table["worldcover"].to_numpy())
    )
    return coords.cuda(), targets.cuda()


def shuffled_batches(coords, targets, batch_size):
    """Endless shuffled batches, epoch after epoch.

    Each epoch shuffles all points once on the GPU (a few milliseconds); a batch
    is then a slice of the shuffled tensors, which costs next to nothing.
    """
    while True:
        order = torch.randperm(len(targets), device=targets.device)
        epoch_coords, epoch_targets = coords[order], targets[order]
        for start in range(0, len(targets), batch_size):
            stop = start + batch_size
            yield epoch_coords[start:stop], epoch_targets[start:stop]


class ToImage(nn.Module):
    """[lon, lat] in degrees -> the position in a world map image, in [0, 1]²."""

    def forward(self, coords):
        offset, size = (
            coords.new_tensor([180.0, 90.0]),
            coords.new_tensor([360.0, 180.0]),
        )
        return ((coords + offset) / size).clamp(0, 1)


def per_level_scale(levels, base_resolution, finest_resolution):
    """Growth factor between the resolutions of two neighbouring grid levels."""
    return math.exp(math.log(finest_resolution / base_resolution) / max(levels - 1, 1))


class InstantNGP(nn.Module):
    """[lon, lat] in degrees -> class logits, with Instant-NGP from tiny-cuda-nn.

    tiny-cuda-nn cannot be exported to ONNX, the format of a submission;
    exportable() gives the same model in plain PyTorch, with the trained
    numbers copied in.
    """

    def __init__(self, *grid, neurons, layers, seed=0):
        levels, features, log2_size, base_resolution, finest_resolution = grid
        super().__init__()
        self.grid = grid
        self.neurons, self.layers = neurons, layers
        self.to_image = ToImage()
        self.network = tinycudann.NetworkWithInputEncoding(
            n_input_dims=2,
            n_output_dims=NUM_CLASSES,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": levels,
                "n_features_per_level": features,
                "log2_hashmap_size": log2_size,
                "base_resolution": base_resolution,
                "per_level_scale": per_level_scale(
                    levels, base_resolution, finest_resolution
                ),
            },
            network_config={
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": neurons,
                "n_hidden_layers": layers,
            },
            seed=seed,
        )

    def forward(self, coords):
        return self.network(self.to_image(coords)).float()

    def exportable(self):
        grid = HashGrid(*self.grid)
        params = self.network.params.detach().float()
        # tiny-cuda-nn stores the MLP weights first, then the grid table. It pads
        # the MLP input and output to multiples of 16; the padding is dropped here.
        widths = [-(-grid.embedding_dim // 16) * 16, *[self.neurons] * self.layers, 16]
        layers, offset = [self.to_image, grid], 0
        for index, (dim_in, dim_out) in enumerate(pairwise(widths)):
            weight = params[offset : offset + dim_in * dim_out].view(dim_out, dim_in)
            offset += dim_in * dim_out
            if index == 0:
                weight = weight[:, : grid.embedding_dim]  # padded inputs are zero
            if index == len(widths) - 2:
                weight = weight[:NUM_CLASSES]  # padded outputs are not classes
            linear = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            linear.weight.data = weight.clone()
            layers += [linear, nn.ReLU()]
        grid.table.data = params[offset:].view_as(grid.table).clone()
        return nn.Sequential(*layers[:-1]).to(params.device)  # no ReLU on the logits


class HashGrid(nn.Module):
    """The 2D hash grid of tiny-cuda-nn in plain PyTorch: the same table and lookups.

    Positions in [0, 1]² -> features. Every level is a grid of learned feature
    vectors; a point gets the bilinear interpolation of the 4 grid corners
    around it. Coarse levels store every corner; fine levels have more corners
    than table rows and share rows through a hash.
    """

    def __init__(self, levels, features, log2_size, base_resolution, finest_resolution):
        super().__init__()
        # The same float32 arithmetic as tiny-cuda-nn, so the grids line up exactly.
        log2_scale = np.log2(
            np.float32(per_level_scale(levels, base_resolution, finest_resolution))
        )
        self.levels = []  # (scale, corners per axis, table rows, hashed?, first row)
        first_row = 0
        for level in range(levels):
            scale = np.exp2(np.float32(level) * log2_scale) * base_resolution - 1
            resolution = math.ceil(np.float32(scale)) + 1
            rows = min(-(-(resolution**2) // 8) * 8, 2**log2_size)  # multiple of 8
            # Hash when the level has more corners than rows (or far too many).
            hashed = resolution > 0xFFFF or rows < resolution**2
            self.levels.append((float(scale), resolution, rows, hashed, first_row))
            first_row += rows
        self.table = nn.Parameter(torch.zeros(first_row, features))
        self.embedding_dim = levels * features

    def forward(self, position):
        features = []
        for scale, resolution, rows, hashed, first_row in self.levels:
            scaled = position * scale + 0.5  # the 0.5 staggers the levels
            corner = scaled.floor()  # lower grid corner
            weight = scaled - corner  # 0 at the lower corner, 1 at the upper
            corner = corner.long()
            level = 0
            for dx in (0, 1):
                for dy in (0, 1):
                    x, y = corner[:, 0] + dx, corner[:, 1] + dy
                    if hashed:  # corners share rows through a 32-bit hash
                        row = x ^ ((y * 2654435761) & 0xFFFFFFFF)
                    else:  # every corner has its own row
                        row = x + y * resolution
                    share = (weight[:, 0] if dx else 1 - weight[:, 0]) * (
                        weight[:, 1] if dy else 1 - weight[:, 1]
                    )
                    level = level + share[:, None] * self.table[first_row + row % rows]
            features.append(level)
        return torch.cat(features, dim=1)


class NGPAdam:
    """Instant-NGP's Adam: betas (0.9, 0.99), eps 1e-15, zero gradients skipped.

    A batch touches only a small part of the hash table. Entries whose gradient
    is exactly zero are left alone, values and moments, so the update costs time
    in proportion to the touched entries, not to the size of the table.
    """

    def __init__(self, parameter, beta1=0.9, beta2=0.99, eps=1e-15):
        self.parameter, self.beta1, self.beta2, self.eps = parameter, beta1, beta2, eps
        self.mean, self.square = (
            torch.zeros_like(parameter),
            torch.zeros_like(parameter),
        )
        self.steps = 0

    @torch.no_grad()
    def step(self, learning_rate):
        self.steps += 1
        gradient = self.parameter.grad
        touched = gradient.nonzero(as_tuple=True)[0]
        gradient = gradient[touched]
        mean = self.mean[touched].mul_(self.beta1).add_(gradient, alpha=1 - self.beta1)
        square = (
            self.square[touched]
            .mul_(self.beta2)
            .addcmul_(gradient, gradient, value=1 - self.beta2)
        )
        self.mean[touched], self.square[touched] = mean, square
        # The usual Adam correction for the moments starting at zero.
        learning_rate *= math.sqrt(1 - self.beta2**self.steps) / (
            1 - self.beta1**self.steps
        )
        update = mean / (square.sqrt() + self.eps)
        self.parameter.index_add_(0, touched, update, alpha=-learning_rate)


@torch.inference_mode()
def predict(network, coords, chunk_size=2**18):
    """Class index for every (lon, lat) row, computed in batches."""
    return torch.cat([network(chunk).argmax(1) for chunk in coords.split(chunk_size)])


def train(model, coords, targets, test_coords, test_targets, cfg, run):
    """The training loop; returns the number of steps done."""
    optimizer = NGPAdam(model.network.params)
    losses = torch.zeros(cfg.eval_every, device=targets.device)  # the current window
    best, waited = math.inf, 0  # early stopping
    batches = shuffled_batches(coords, targets, cfg.batch_size)
    for step, (batch_coords, batch_targets) in enumerate(batches, start=1):
        loss = F.cross_entropy(model(batch_coords), batch_targets)
        model.network.params.grad = None
        loss.backward()
        decay = cfg.lr_final_factor ** ((step - 1) / cfg.train_steps)
        optimizer.step(cfg.learning_rate * decay)
        losses[(step - 1) % cfg.eval_every] = loss.detach()

        last = step == cfg.train_steps
        if step % cfg.eval_every == 0 or last:
            train_loss = float(losses[: (step - 1) % cfg.eval_every + 1].median())
            val_accuracy = (predict(model, test_coords) == test_targets).float().mean()
            run.log(
                {"train_loss": train_loss, "val_accuracy": float(val_accuracy)},
                step=step,
            )
            if train_loss < best - cfg.early_stopping_min_delta:
                best, waited = train_loss, 0
            else:
                waited += 1
            if 0 < cfg.early_stopping_patience <= waited:
                last = True
        if last:
            return step


def main():
    # In a sweep, wandb overwrites the defaults with the values it picked.
    run = wandb.init(project="neuralearthfields-team1", config=vars(parse_args()))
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

    # The two competition scores, from the model that can be exported to ONNX.
    model = model.exportable().eval()
    parameters = sum(p.numel() for p in model.parameters())
    errors = int((predict(model, coords) != targets).sum())
    summary = {
        "parameters": parameters,
        "train_errors": errors,
        # P here counts model parameters; the ONNX file adds a few constants.
        "efficiency_score": parameters + errors**2,
        "log10_efficiency_score": math.log10(parameters + errors**2),  # sweep target
        "test_accuracy": float(
            (predict(model, test_coords) == test_targets).float().mean()
        ),
        "trained_steps": steps,  # below train_steps if stopped early
        "train_seconds": round(seconds, 1),
    }
    run.summary.update(summary)
    print(summary)

    Path("checkpoints").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"checkpoints/sweep_{run.id}.pt")
    run.finish()


if __name__ == "__main__":
    main()
