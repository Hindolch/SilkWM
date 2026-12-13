"""Latent dynamics world model (stage 2): three small MLPs plus heads.

    state encoder     x_t (pos, vel, masked strain; 933 values)  -> z_t   (96)
    material encoder  law parameters (4)                          -> m     (16)
    transition        [z_t, m, drop features]                     -> z_t+1 (residual)

Heads read the state latent only (``make_head``): time-to-failure (countdown clipped at
60 frames + logit for "a rupture happens within 60 frames"), observable (node
positions) and per-edge rupture (registered; trained only if time allows).

The material encoder is a separate module so the material latent is addressable alone
(held-out-silk evaluation, ablation, latent projection).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

TTF_CLIP: float = 60.0


@dataclass(frozen=True)
class ModelConfig:
    state_dim: int            # input features per frame
    n_nodes: int
    n_edges: int
    latent: int = 96
    material_latent: int = 16
    material_dim: int = 4
    drop_dim: int = 4         # mass, height, landing-node rest x, y (normalised)
    hidden: int = 256
    ttf_clip: float = TTF_CLIP  # countdown clip in model steps (stage 4, E5: 60 frames / stride)


def mlp(sizes: list[int], final_act: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(sizes) - 2 or final_act:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class Head(Protocol):
    """A readout from the state latent z (..., latent)."""

    def __call__(self, z: torch.Tensor) -> dict[str, torch.Tensor]: ...

    def parameters(self): ...


class TimeToFailureHead(nn.Module):
    """Countdown ttf in [0, ttf_clip] model steps and the logit of rupture within TTF_CLIP frames."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.clip = cfg.ttf_clip
        self.net = mlp([cfg.latent, cfg.hidden // 2, 2])

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.net(z)
        return {"ttf": self.clip * torch.sigmoid(out[..., 0]), "event_logit": out[..., 1]}


class ObservableHead(nn.Module):
    """Normalised node positions (..., n_nodes * 3)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.net = mlp([cfg.latent, cfg.hidden, cfg.hidden, cfg.n_nodes * 3])

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"pos": self.net(z)}


class PerEdgeHead(nn.Module):
    """Logit per edge of rupture within 10 frames (stretch goal)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.net = mlp([cfg.latent, cfg.hidden, cfg.n_edges])

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"edge_logit": self.net(z)}


_HEADS = {
    "time_to_failure": TimeToFailureHead,
    "observable": ObservableHead,
    "per_edge": PerEdgeHead,
}


def make_head(kind: str, cfg: ModelConfig) -> nn.Module:
    """Factory for latent readout heads."""
    try:
        return _HEADS[kind](cfg)
    except KeyError:
        raise ValueError(f"unknown head {kind!r}; known: {sorted(_HEADS)}")


class WorldModel(nn.Module):
    """Encoders, transition and the heads in use."""

    def __init__(self, cfg: ModelConfig, heads: tuple[str, ...] = ("time_to_failure", "observable"),
                 zero_material: bool = False) -> None:
        super().__init__()
        self.cfg = cfg
        self.zero_material = zero_material
        self.state_encoder = mlp([cfg.state_dim, 512, cfg.hidden, cfg.latent])
        self.material_encoder = mlp([cfg.material_dim, 32, cfg.material_latent])
        self.transition = mlp([cfg.latent + cfg.material_latent + cfg.drop_dim,
                               cfg.hidden, cfg.hidden, cfg.latent])
        self.heads = nn.ModuleDict({k: make_head(k, cfg) for k in heads})

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.state_encoder(x)

    def material(self, mat: torch.Tensor) -> torch.Tensor:
        m = self.material_encoder(mat)
        # Ablation (stage 4, E1): same parameters, material latent replaced by zeros.
        return torch.zeros_like(m) if self.zero_material else m

    def step(self, z: torch.Tensor, m: torch.Tensor, drop: torch.Tensor) -> torch.Tensor:
        return z + self.transition(torch.cat([z, m, drop], dim=-1))

    def rollout(self, z0: torch.Tensor, m: torch.Tensor, drop: torch.Tensor, steps: int) -> torch.Tensor:
        """Open-loop latent rollout: (B, latent) -> (B, steps + 1, latent), z0 first."""
        zs = [z0]
        for _ in range(steps):
            zs.append(self.step(zs[-1], m, drop))
        return torch.stack(zs, dim=1)

    def read(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for head in self.heads.values():
            out.update(head(z))
        return out
