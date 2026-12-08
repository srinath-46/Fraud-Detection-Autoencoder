"""Mini-batch PyTorch Autoencoder training, early stopping, and visualization."""

import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.autoencoder import (
    TransactionAutoencoder,
    build_autoencoder_from_config,
    save_autoencoder_checkpoint,
)
from src.utils.config import resolve_device, set_global_seed

logger = logging.getLogger(__name__)


def _create_dataloader(features: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    tensor = torch.tensor(features, dtype=torch.float32)
    dataset = TensorDataset(tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_autoencoder(
    model: TransactionAutoencoder,
    X_train: np.ndarray,
    X_val: np.ndarray,
    epochs: int = 50,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    early_stopping_patience: int = 7,
    input_noise_std: float = 0.0,
    checkpoint_path: str | Path = "models/autoencoder/best_autoencoder.pt",
    device: torch.device | str = "cpu",
) -> Tuple[TransactionAutoencoder, Dict[str, Any]]:
    """Train Autoencoder strictly on normal transactions with validation early stopping."""
    dev = torch.device(device)
    model = model.to(dev)

    train_loader = _create_dataloader(X_train, batch_size=batch_size, shuffle=True)
    val_loader = _create_dataloader(X_val, batch_size=batch_size, shuffle=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history: List[Dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    start_time = time.perf_counter()

    ckpt_file = Path(checkpoint_path)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for (batch_x,) in train_loader:
            batch_x = batch_x.to(dev)
            model_in = (
                batch_x + torch.randn_like(batch_x) * input_noise_std
                if input_noise_std > 0.0
                else batch_x
            )
            optimizer.zero_grad()
            recon = model(model_in)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()

            bs = batch_x.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_samples += bs

        avg_train_loss = train_loss_sum / max(train_samples, 1)

        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        with torch.no_grad():
            for (batch_x,) in val_loader:
                batch_x = batch_x.to(dev)
                recon = model(batch_x)
                loss = criterion(recon, batch_x)
                bs = batch_x.size(0)
                val_loss_sum += float(loss.item()) * bs
                val_samples += bs

        avg_val_loss = val_loss_sum / max(val_samples, 1)
        scheduler.step(avg_val_loss)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 6),
                "val_loss": round(avg_val_loss, 6),
            }
        )

        if avg_val_loss < best_val_loss - 1e-6:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            save_autoencoder_checkpoint(
                model,
                ckpt_file,
                extra_metadata={
                    "best_epoch": best_epoch,
                    "best_val_loss": float(best_val_loss),
                    "train_samples": int(len(X_train)),
                    "val_samples": int(len(X_val)),
                },
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stopping_patience:
                logger.info(
                    "Early stopping triggered at epoch %d (best epoch %d, best val loss %.6f)",
                    epoch,
                    best_epoch,
                    best_val_loss,
                )
                break

    elapsed_sec = round(time.perf_counter() - start_time, 3)

    # Restore best checkpoint weights before returning
    payload = torch.load(ckpt_file, map_location=dev, weights_only=True)
    model.load_state_dict(payload["state_dict"])
    model.eval()

    training_summary: Dict[str, Any] = {
        "device": dev.type,
        "epochs_configured": int(epochs),
        "epochs_ran": len(history),
        "best_epoch": int(best_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "training_time_seconds": elapsed_sec,
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "early_stopping_patience": int(early_stopping_patience),
        "input_noise_std": float(input_noise_std),
        "checkpoint_path": str(ckpt_file),
        "model_config": model.get_config(),
        "parameter_count": model.count_parameters(),
        "history": history,
    }
    return model, training_summary


def plot_training_history(history: List[Dict[str, float]], out_path: str | Path) -> Path:
    """Save training vs validation MSE loss curve using dark-navy financial theme."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.patch.set_facecolor("#0B1220")
    ax.set_facecolor("#111A2E")
    ax.plot(epochs, train_losses, color="#38BDF8", linewidth=2.0, label="Train MSE Loss (Normal Only)")
    ax.plot(epochs, val_losses, color="#22D3EE", linewidth=2.0, linestyle="--", label="Val MSE Loss (Normal Only)")
    ax.set_title("Autoencoder Training & Validation Reconstruction Loss", color="#E2E8F0", fontsize=12, fontweight="bold")
    ax.set_xlabel("Epoch", color="#E2E8F0")
    ax.set_ylabel("Mean Squared Error (MSE)", color="#E2E8F0")
    ax.tick_params(colors="#E2E8F0")
    for spine in ax.spines.values():
        spine.set_color("#1E293B")
    ax.grid(True, color="#1E293B", linestyle="--", alpha=0.6)
    ax.legend(facecolor="#0B1220", edgecolor="#1E293B", labelcolor="#E2E8F0")

    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def run_autoencoder_training_stage(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute Autoencoder training using preprocessed normal-only arrays."""
    seed = int(config["project"]["random_seed"])
    set_global_seed(seed)
    device = resolve_device(str(config["project"].get("device", "auto")))

    processed_dir = Path(config["paths"]["processed_data_dir"])
    x_train_path = processed_dir / "X_train.npy"
    x_val_path = processed_dir / "X_val.npy"
    if not x_train_path.exists() or not x_val_path.exists():
        raise FileNotFoundError(
            "Preprocessed arrays not found. Run `--stage preprocess` before `--stage train`."
        )

    X_train = np.load(x_train_path)
    X_val = np.load(x_val_path)

    model = build_autoencoder_from_config(config, input_dim=X_train.shape[1])
    train_cfg = config["training"]
    ckpt_path = Path(train_cfg["checkpoint_dir"]) / "best_autoencoder.pt"

    _, summary = train_autoencoder(
        model=model,
        X_train=X_train,
        X_val=X_val,
        epochs=int(train_cfg["epochs"]),
        batch_size=int(train_cfg["batch_size"]),
        learning_rate=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
        early_stopping_patience=int(train_cfg["early_stopping_patience"]),
        input_noise_std=float(train_cfg.get("input_noise_std", 0.0)),
        checkpoint_path=ckpt_path,
        device=device,
    )

    metrics_dir = Path(config["paths"]["reports_metrics_dir"])
    figures_dir = Path(config["paths"]["reports_figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    history_json = metrics_dir / "autoencoder_training_history.json"
    with history_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    curve_path = plot_training_history(
        summary["history"], figures_dir / "autoencoder_training_curve.png"
    )
    summary["history_json_path"] = str(history_json)
    summary["training_curve_path"] = str(curve_path)
    return summary
