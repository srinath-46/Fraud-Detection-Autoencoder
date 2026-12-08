"""Unit tests for Autoencoder training and early stopping."""

from pathlib import Path

import numpy as np

from src.models.autoencoder import TransactionAutoencoder, load_autoencoder_checkpoint
from src.training.trainer import plot_training_history, train_autoencoder


def test_train_autoencoder_reduces_loss_and_saves_checkpoint(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    # Correlated normal structure so an Autoencoder can meaningfully learn reconstruction
    latent = rng.normal(size=(300, 4))
    proj = rng.normal(size=(4, 12))
    data = (latent @ proj + 0.05 * rng.normal(size=(300, 12))).astype(np.float32)

    X_train = data[:240]
    X_val = data[240:]

    model = TransactionAutoencoder(input_dim=12, encoder_dims=[8], latent_dim=4, decoder_dims=[8])
    ckpt_path = tmp_path / "best_ae.pt"

    trained_model, summary = train_autoencoder(
        model=model,
        X_train=X_train,
        X_val=X_val,
        epochs=15,
        batch_size=32,
        learning_rate=0.01,
        early_stopping_patience=5,
        checkpoint_path=ckpt_path,
        device="cpu",
    )

    assert ckpt_path.exists()
    assert summary["epochs_ran"] >= 2
    assert summary["history"][-1]["train_loss"] < summary["history"][0]["train_loss"]
    assert summary["best_val_loss"] <= summary["history"][0]["val_loss"]

    loaded, meta = load_autoencoder_checkpoint(ckpt_path)
    assert meta["best_epoch"] == summary["best_epoch"]
    assert trained_model.count_parameters() == loaded.count_parameters()


def test_plot_training_history_creates_image(tmp_path: Path) -> None:
    history = [
        {"epoch": 1, "train_loss": 0.8, "val_loss": 0.75},
        {"epoch": 2, "train_loss": 0.4, "val_loss": 0.42},
    ]
    out_file = plot_training_history(history, tmp_path / "curve.png")
    assert out_file.exists()
    assert out_file.stat().st_size > 0
