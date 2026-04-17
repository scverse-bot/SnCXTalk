# modules.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------

EPS = 1e-8


def softplus_pos(x: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """Stable positivity transform."""
    return F.softplus(x, beta=beta) + EPS


# ---------------------------------------------------------------------
# Masked positive linear layer
# ---------------------------------------------------------------------

class MaskedPositiveLinear(nn.Module):
    """
    Linear map with:
      1. nonnegative weights via softplus
      2. fixed binary mask
      3. optional bias

    Weight shape:
        [out_features, in_features]

    Forward:
        x @ W^T + b
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mask: torch.Tensor,
        bias: bool = False,
    ) -> None:
        super().__init__()

        if mask.shape != (out_features, in_features):
            raise ValueError(
                f"mask must have shape {(out_features, in_features)}, "
                f"got {tuple(mask.shape)}"
            )

        self.in_features = in_features
        self.out_features = out_features

        self.raw_weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.raw_weight)

        self.register_buffer("mask", mask.float())

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def positive_weight(self) -> torch.Tensor:
        return softplus_pos(self.raw_weight) * self.mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.positive_weight()
        out = x @ w.T
        if self.bias is not None:
            out = out + self.bias
        return out


# ---------------------------------------------------------------------
# Gene-set encoder
# ---------------------------------------------------------------------

class GeneSetEncoder(nn.Module):
    """
    Encodes a gene subset into variational parameters for a latent layer.

    Returns:
        mean, logvar
    """

    def __init__(
        self,
        n_input: int,
        n_hidden: int,
        n_latent: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_input, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.ReLU(),
        )

        self.mean_head = nn.Linear(n_hidden, n_latent)
        self.logvar_head = nn.Linear(n_hidden, n_latent)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mean = self.mean_head(h)
        logvar = self.logvar_head(h).clamp(min=-8.0, max=8.0)
        return mean, logvar


# ---------------------------------------------------------------------
# Conditional encoder for hierarchy
# ---------------------------------------------------------------------

class ConditionalEncoder(nn.Module):
    """
    Encodes a layer conditioned on the previous layer in the hierarchy.
    """

    def __init__(
        self,
        n_input: int,
        n_condition: int,
        n_hidden: int,
        n_latent: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_input + n_condition, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(n_hidden, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.ReLU(),
        )

        self.mean_head = nn.Linear(n_hidden, n_latent)
        self.logvar_head = nn.Linear(n_hidden, n_latent)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([x, cond], dim=-1))
        mean = self.mean_head(h)
        logvar = self.logvar_head(h).clamp(min=-8.0, max=8.0)
        return mean, logvar


# ---------------------------------------------------------------------
# Hierarchical transitions
# ---------------------------------------------------------------------

class PositiveTransition(nn.Module):
    """
    Nonnegative latent-to-latent transition:
        next_mean = softplus(z @ W^T + b)

    Used for:
        receptors -> TFs
        TFs -> targets
    """

    def __init__(
        self,
        in_latent: int,
        out_latent: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.raw_weight = nn.Parameter(torch.empty(out_latent, in_latent))
        nn.init.xavier_uniform_(self.raw_weight)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_latent))
        else:
            self.register_parameter("bias", None)

    def positive_weight(self) -> torch.Tensor:
        return softplus_pos(self.raw_weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        w = self.positive_weight()
        out = z @ w.T
        if self.bias is not None:
            out = out + self.bias
        return softplus_pos(out)


# ---------------------------------------------------------------------
# Decoder heads
# ---------------------------------------------------------------------

class MaskedGeneHead(nn.Module):
    """
    Maps one latent layer to all genes, but only a designated gene set
    can receive nonzero weights through the mask.
    """

    def __init__(
        self,
        n_latent: int,
        n_genes: int,
        gene_mask: torch.Tensor,
    ) -> None:
        super().__init__()

        if gene_mask.shape != (n_genes, n_latent):
            raise ValueError(
                f"gene_mask must have shape {(n_genes, n_latent)}, "
                f"got {tuple(gene_mask.shape)}"
            )

        self.layer = MaskedPositiveLinear(
            in_features=n_latent,
            out_features=n_genes,
            mask=gene_mask,
            bias=False,
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.layer(z)


# ---------------------------------------------------------------------
# Library size / size factor module
# ---------------------------------------------------------------------

class LibrarySizeEncoder(nn.Module):
    """
    Small network to infer a positive size factor offset.
    """

    def __init__(self, n_input: int, n_hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_input, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softplus_pos(self.net(x))


# ---------------------------------------------------------------------
# NB likelihood helper
# ---------------------------------------------------------------------

def negative_binomial_nll(
    x: torch.Tensor,
    mu: torch.Tensor,
    theta: torch.Tensor,
) -> torch.Tensor:
    """
    Elementwise NB negative log-likelihood with mean-dispersion parameterization.

    x: observed counts
    mu: mean > 0
    theta: inverse dispersion > 0, shape [genes] or broadcastable
    """
    mu = mu.clamp_min(EPS)
    theta = theta.clamp_min(EPS)

    log_prob = (
        torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1.0)
        + theta * (torch.log(theta + EPS) - torch.log(theta + mu + EPS))
        + x * (torch.log(mu + EPS) - torch.log(theta + mu + EPS))
    )

    return -log_prob


# ---------------------------------------------------------------------
# KL helper
# ---------------------------------------------------------------------

def kl_normal_standard(
    mean: torch.Tensor,
    logvar: torch.Tensor,
) -> torch.Tensor:
    """
    KL[q(z|x) || p(z)] where q is diagonal normal and p is standard normal.
    """
    return 0.5 * (
        torch.exp(logvar) + mean.pow(2) - 1.0 - logvar
    ).sum(dim=-1)


def reparameterize(
    mean: torch.Tensor,
    logvar: torch.Tensor,
) -> torch.Tensor:
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mean + eps * std


# ---------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------

@dataclass
class ForwardOutput:
    mu: torch.Tensor
    z_receptor: torch.Tensor
    z_tf: torch.Tensor
    z_target: torch.Tensor
    qz_receptor_mean: torch.Tensor
    qz_receptor_logvar: torch.Tensor
    qz_tf_mean: torch.Tensor
    qz_tf_logvar: torch.Tensor
    qz_target_mean: torch.Tensor
    qz_target_logvar: torch.Tensor
    prior_z_tf_mean: torch.Tensor
    prior_z_target_mean: torch.Tensor
    lib_size: torch.Tensor
    z_other: Optional[torch.Tensor] = None
    qz_other_mean: Optional[torch.Tensor] = None
    qz_other_logvar: Optional[torch.Tensor] = None