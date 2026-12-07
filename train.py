"""Train the Wrap + MLP baseline once and log it to Weights & Biases.

The data, model and training code mirror starter.ipynb. Run it alone
(`uv run python train.py --learning_rate 3e-4`) or let a sweep call it
(see sweep.yaml).
"""

import argparse
from pathlib import Path

import lightning as L
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
import wandb
from lightning.pytorch.loggers import WandbLogger
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchmetrics.classification import MulticlassAccuracy

# The 11 WorldCover class codes, in the order the competition expects.
CLASS_CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")
NUM_CLASSES = len(CLASS_CODES)


def parse_args():
    """Hyperparameters; the defaults are the notebook's Config values."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dim", type=int, default=992)
    parser.add_argument("--hidden_dim", type=int, default=496)
    parser.add_argument("--output_dim", type=int, default=992)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--train_steps", type=int, default=5000)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--project", default="neuralearthfields-team1")
    return parser.parse_args()


class WorldCoverDataset(Dataset):
    """(lon, lat) points with WorldCover class indices."""

    def __init__(self, path):
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} is missing: run starter.ipynb once")
        table = pq.read_table(path, columns=["worldcover", "geometry"])
        lon = pc.struct_field(table["geometry"], "x").to_numpy()
        lat = pc.struct_field(table["geometry"], "y").to_numpy()
        codes = table["worldcover"].to_numpy()
        self.coords = torch.from_numpy(np.column_stack((lon, lat)).astype("float32"))
        self.targets = torch.from_numpy(np.searchsorted(CLASS_CODES, codes))

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.coords[index], self.targets[index]


class Wrap(nn.Module):
    def forward(self, coords):
        # [lon, lat] in degrees -> [cos(lon), sin(lon), cos(lat), sin(lat)]
        radians = coords * (torch.pi / 180)
        return torch.stack((radians.cos(), radians.sin()), dim=-1).flatten(1)


def build_model(cfg):
    return nn.Sequential(
        Wrap(),
        nn.Linear(4, cfg.input_dim),
        nn.ReLU(),
        nn.Linear(cfg.input_dim, cfg.hidden_dim),
        nn.ReLU(),
        nn.Linear(cfg.hidden_dim, cfg.output_dim),
        nn.ReLU(),
        nn.Linear(cfg.output_dim, NUM_CLASSES),
    )


class LandCoverTask(L.LightningModule):
    def __init__(self, network, learning_rate):
        super().__init__()
        self.network = network
        self.learning_rate = learning_rate
        self.train_accuracy = MulticlassAccuracy(NUM_CLASSES, average="micro")
        self.val_accuracy = MulticlassAccuracy(NUM_CLASSES, average="micro")

    def training_step(self, batch, batch_idx):
        coords, target = batch
        logits = self.network(coords)
        loss = F.cross_entropy(logits, target)
        self.train_accuracy(logits, target)
        self.log_dict({"train_loss": loss, "train_accuracy": self.train_accuracy})
        return loss

    def validation_step(self, batch, batch_idx):
        coords, target = batch
        logits = self.network(coords)
        self.val_accuracy(logits, target)
        self.log_dict(
            {
                "val_loss": F.cross_entropy(logits, target),
                "val_accuracy": self.val_accuracy,
            }
        )

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)


@torch.inference_mode()
def predict(network, coords, device, chunk_size=2**18):
    """Class index for every (lon, lat) row, computed in batches."""
    return torch.cat(
        [
            network(chunk.to(device)).argmax(1).cpu()
            for chunk in coords.split(chunk_size)
        ]
    )


def main():
    args = parse_args()
    # In a sweep, wandb overwrites these defaults with the values it picked.
    run = wandb.init(project=args.project, config=vars(args))
    cfg = run.config

    L.seed_everything(cfg.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = Path(cfg.data)
    train_data = WorldCoverDataset(data / "worldcover_train.parquet")
    test_data = WorldCoverDataset(data / "worldcover_test.parquet")
    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=cfg.batch_size)

    model = build_model(cfg)
    parameters = sum(p.numel() for p in model.parameters())

    trainer = L.Trainer(
        accelerator=device.type,
        devices=1,
        max_steps=cfg.train_steps,
        val_check_interval=cfg.eval_every,
        check_val_every_n_epoch=None,
        log_every_n_steps=50,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=WandbLogger(experiment=run),
    )
    trainer.fit(LandCoverTask(model, cfg.learning_rate), train_loader, test_loader)

    # Final numbers for the two competition scores.
    model.to(device).eval()
    errors = int(
        (predict(model, train_data.coords, device) != train_data.targets).sum()
    )
    test_accuracy = float(
        (predict(model, test_data.coords, device) == test_data.targets).float().mean()
    )
    summary = {
        "parameters": parameters,
        "train_errors": errors,
        # P here counts model parameters; the ONNX file adds a few constants.
        "efficiency_score": parameters + errors**2,
        "test_accuracy": test_accuracy,
    }
    run.summary.update(summary)
    print(summary)

    checkpoints = Path(cfg.checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoints / f"sweep_{run.id}.pt")
    run.finish()


if __name__ == "__main__":
    main()
