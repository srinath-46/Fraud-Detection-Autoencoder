"""PyTorch Autoencoder architecture for unsupervised transaction anomaly detection."""

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


def _build_activation(name: str) -> nn.Module:
    key = name.strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "leaky_relu":
        return nn.LeakyReLU(0.1)
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation '{name}'. Use 'relu', 'leaky_relu', or 'gelu'.")


class TransactionAutoencoder(nn.Module):
    """Symmetric or configurable MLP Autoencoder for tabular transaction features.

    Architecture:
        INPUT -> ENCODER -> LATENT BOTTLENECK -> DECODER -> RECONSTRUCTED OUTPUT
    """

    def __init__(
        self,
        input_dim: int = 30,
        encoder_dims: Sequence[int] = (24, 16),
        latent_dim: int = 8,
        decoder_dims: Sequence[int] = (16, 24),
        activation: str = "relu",
        dropout: float = 0.0,
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if latent_dim <= 0 or latent_dim >= input_dim:
            raise ValueError(
                f"latent_dim ({latent_dim}) must be between 1 and input_dim - 1 ({input_dim - 1})"
            )
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.input_dim = int(input_dim)
        self.encoder_dims: List[int] = [int(d) for d in encoder_dims]
        self.latent_dim = int(latent_dim)
        self.decoder_dims: List[int] = [int(d) for d in decoder_dims]
        self.activation_name = str(activation)
        self.dropout_rate = float(dropout)
        self.use_layer_norm = bool(use_layer_norm)

        # Build Encoder -> Bottleneck
        enc_layers: List[nn.Module] = []
        in_features = self.input_dim
        for hidden_dim in self.encoder_dims:
            if hidden_dim <= 0:
                raise ValueError(f"Encoder hidden dimension must be positive, got {hidden_dim}")
            enc_layers.append(nn.Linear(in_features, hidden_dim))
            if self.use_layer_norm:
                enc_layers.append(nn.LayerNorm(hidden_dim))
            enc_layers.append(_build_activation(self.activation_name))
            if self.dropout_rate > 0.0:
                enc_layers.append(nn.Dropout(p=self.dropout_rate))
            in_features = hidden_dim

        enc_layers.append(nn.Linear(in_features, self.latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Build Bottleneck -> Decoder -> Linear Reconstruction Output
        dec_layers: List[nn.Module] = []
        in_features = self.latent_dim
        for hidden_dim in self.decoder_dims:
            if hidden_dim <= 0:
                raise ValueError(f"Decoder hidden dimension must be positive, got {hidden_dim}")
            dec_layers.append(nn.Linear(in_features, hidden_dim))
            if self.use_layer_norm:
                dec_layers.append(nn.LayerNorm(hidden_dim))
            dec_layers.append(_build_activation(self.activation_name))
            if self.dropout_rate > 0.0:
                dec_layers.append(nn.Dropout(p=self.dropout_rate))
            in_features = hidden_dim

        # Final output layer uses linear activation to reconstruct standardized continuous features
        dec_layers.append(nn.Linear(in_features, self.input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project input transactions into the latent bottleneck space."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct transactions from latent bottleneck representations."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full encoder-decoder forward pass returning reconstructed input features."""
        latent = self.encode(x)
        return self.decode(latent)

    def reconstruct_with_latent(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return both reconstructed output and latent bottleneck tensor."""
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed, latent

    def get_config(self) -> Dict[str, Any]:
        """Return JSON-serializable architecture configuration."""
        return {
            "input_dim": self.input_dim,
            "encoder_dims": list(self.encoder_dims),
            "latent_dim": self.latent_dim,
            "decoder_dims": list(self.decoder_dims),
            "activation": self.activation_name,
            "dropout": self.dropout_rate,
            "use_layer_norm": self.use_layer_norm,
        }

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_autoencoder_from_config(
    config: Dict[str, Any], input_dim: int = 30
) -> TransactionAutoencoder:
    """Instantiate TransactionAutoencoder from project YAML configuration."""
    ae_cfg = config["autoencoder"]
    return TransactionAutoencoder(
        input_dim=input_dim,
        encoder_dims=ae_cfg["encoder_dims"],
        latent_dim=int(ae_cfg["latent_dim"]),
        decoder_dims=ae_cfg["decoder_dims"],
        activation=str(ae_cfg.get("activation", "relu")),
        dropout=float(ae_cfg.get("dropout", 0.0)),
        use_layer_norm=bool(ae_cfg.get("use_layer_norm", False)),
    )


def save_autoencoder_checkpoint(
    model: TransactionAutoencoder,
    path: str | Path,
    extra_metadata: Dict[str, Any] | None = None,
) -> Path:
    """Save Autoencoder state_dict and architecture config to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_config": model.get_config(),
        "state_dict": model.state_dict(),
        "metadata": extra_metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_autoencoder_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> Tuple[TransactionAutoencoder, Dict[str, Any]]:
    """Load TransactionAutoencoder weights and metadata from a checkpoint file."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Autoencoder checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    model_cfg = payload["model_config"]
    model = TransactionAutoencoder(**model_cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload.get("metadata", {})
