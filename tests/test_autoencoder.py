"""Unit tests for PyTorch Autoencoder architecture."""

from pathlib import Path

import pytest
import torch

from src.models.autoencoder import (
    TransactionAutoencoder,
    build_autoencoder_from_config,
    load_autoencoder_checkpoint,
    save_autoencoder_checkpoint,
)
from src.utils.config import load_config


def test_autoencoder_forward_and_bottleneck_shapes() -> None:
    model = TransactionAutoencoder(
        input_dim=30,
        encoder_dims=[24, 16],
        latent_dim=8,
        decoder_dims=[16, 24],
        activation="relu",
    )
    batch = torch.randn(16, 30)

    recon, latent = model.reconstruct_with_latent(batch)
    out = model(batch)

    assert latent.shape == (16, 8)
    assert recon.shape == (16, 30)
    assert torch.allclose(recon, out)
    assert model.count_parameters() > 0


def test_autoencoder_supports_custom_architecture_from_config() -> None:
    cfg = load_config("config.yaml")
    model = build_autoencoder_from_config(cfg, input_dim=30)

    assert model.input_dim == 30
    assert model.encoder_dims == cfg["autoencoder"]["encoder_dims"]
    assert model.latent_dim == cfg["autoencoder"]["latent_dim"]
    assert model.decoder_dims == cfg["autoencoder"]["decoder_dims"]


def test_autoencoder_backward_gradient_flow() -> None:
    model = TransactionAutoencoder(input_dim=30, encoder_dims=[20], latent_dim=6, decoder_dims=[20])
    x = torch.randn(8, 30)
    out = model(x)
    loss = torch.nn.functional.mse_loss(out, x)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(torch.abs(g).sum().item() > 0 for g in grads if g is not None)


def test_autoencoder_save_and_load_checkpoint_exact_weights(tmp_path: Path) -> None:
    model = TransactionAutoencoder(
        input_dim=30,
        encoder_dims=[32, 16],
        latent_dim=6,
        decoder_dims=[16, 32],
        activation="leaky_relu",
        use_layer_norm=True,
    )
    model.eval()
    x = torch.randn(5, 30)
    with torch.no_grad():
        expected = model(x)

    ckpt_path = save_autoencoder_checkpoint(
        model,
        tmp_path / "ae_test.pt",
        extra_metadata={"best_val_loss": 0.1234},
    )
    loaded_model, meta = load_autoencoder_checkpoint(ckpt_path, device="cpu")
    with torch.no_grad():
        actual = loaded_model(x)

    assert torch.allclose(expected, actual, atol=1e-6)
    assert meta["best_val_loss"] == 0.1234


def test_autoencoder_rejects_invalid_bottleneck_dim() -> None:
    with pytest.raises(ValueError, match="latent_dim"):
        TransactionAutoencoder(input_dim=30, latent_dim=30)
