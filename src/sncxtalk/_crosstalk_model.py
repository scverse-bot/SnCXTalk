# model.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ._crosstalk_module import (
    EPS,
    ConditionalEncoder,
    ForwardOutput,
    GeneSetEncoder,
    LibrarySizeEncoder,
    MaskedGeneHead,
    PositiveTransition,
    kl_normal_standard,
    negative_binomial_nll,
    reparameterize,
    softplus_pos,
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

@dataclass
class HDEFConfig:
    n_genes: int
    n_targets: int
    n_tfs: int
    n_receptors: int

    k_target: int = 32   # target latent dimension
    k_tf: int = 16   # TF latent dimension
    k_receptor: int = 8    # receptor latent dimension

    n_hidden: int = 128
    dropout: float = 0.1

    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 200

    kl_warmup_epochs: int = 40
    grad_clip_norm: float = 5.0

    use_library_encoder: bool = True
    use_other_head: bool = False
    k_resid: int = 16

    device: str = "mps"
    dtype: torch.dtype = torch.float32


# ---------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------

class HierarchicalDEF(nn.Module):
    """
    Three-layer biologically constrained hierarchical factorization:

        z_receptor: receptors
        z_tf: transcription factors
        z_target: downstream target genes

    Observation:
        x ~ NB(mu, theta)

    where
        mu = size_factor * (
            receptor_head(z_receptor)
          + tf_head(z_tf)
          + target_head(z_target)
          + optional other_head(z_other)
        )
    """

    def __init__(
        self,
        config: HDEFConfig,
        target_gene_mask: torch.Tensor,
        tf_gene_mask: torch.Tensor,
        receptor_gene_mask: torch.Tensor,
        other_gene_mask: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.config = config

        # -----------------------------
        # Encoders
        # -----------------------------
        self.encoder_z_receptor = GeneSetEncoder(
            n_input=config.n_receptors,
            n_hidden=config.n_hidden,
            n_latent=config.k_receptor,
            dropout=config.dropout,
        )

        self.encoder_z_tf = ConditionalEncoder(
            n_input=config.n_tfs,
            n_condition=config.k_receptor,
            n_hidden=config.n_hidden,
            n_latent=config.k_tf,
            dropout=config.dropout,
        )

        self.encoder_z_target = ConditionalEncoder(
            n_input=config.n_targets,
            n_condition=config.k_tf,
            n_hidden=config.n_hidden,
            n_latent=config.k_target,
            dropout=config.dropout,
        )

        # -----------------------------
        # Hierarchical transitions
        # -----------------------------
        self.z_receptor_to_z_tf = PositiveTransition(config.k_receptor, config.k_tf)
        self.z_tf_to_z_target = PositiveTransition(config.k_tf, config.k_target)

        # -----------------------------
        # Decoder heads
        # -----------------------------
        self.target_head = MaskedGeneHead(
            n_latent=config.k_target,
            n_genes=config.n_genes,
            gene_mask=target_gene_mask,
        )

        self.tf_head = MaskedGeneHead(
            n_latent=config.k_tf,
            n_genes=config.n_genes,
            gene_mask=tf_gene_mask,
        )

        self.receptor_head = MaskedGeneHead(
            n_latent=config.k_receptor,
            n_genes=config.n_genes,
            gene_mask=receptor_gene_mask,
        )

        if config.use_other_head:
            self.other_encoder = GeneSetEncoder(
                n_input=config.n_genes,
                n_hidden=config.n_hidden,
                n_latent=config.k_resid,
                dropout=config.dropout,
            )
            self.other_head = MaskedGeneHead(
                        n_latent=config.k_resid,
                        n_genes=config.n_genes,
                        gene_mask=other_gene_mask,
    )
        else:
            self.other_encoder = None
            self.other_head = None

        # -----------------------------
        # Library size handling
        # -----------------------------
        if config.use_library_encoder:
            self.library_encoder = LibrarySizeEncoder(config.n_genes)
        else:
            self.library_encoder = None

        # -----------------------------
        # Gene-wise inverse dispersion
        # -----------------------------
        self.raw_theta = nn.Parameter(torch.zeros(config.n_genes))

    # -----------------------------------------------------------------
    # Device helper
    # -----------------------------------------------------------------

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    # -----------------------------------------------------------------
    # Prior means for conditional layers
    # -----------------------------------------------------------------

    def conditional_prior_means(
        self,
        z_receptor: torch.Tensor,
        z_tf: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prior_z_tf_mean = self.z_receptor_to_z_tf(z_receptor)
        prior_z_target_mean = self.z_tf_to_z_target(z_tf)
        return prior_z_tf_mean, prior_z_target_mean

    # -----------------------------------------------------------------
    # Encode
    # -----------------------------------------------------------------

    def encode(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        qz_receptor_mean, qz_receptor_logvar = self.encoder_z_receptor(x_receptors)
        z_receptor = softplus_pos(reparameterize(qz_receptor_mean, qz_receptor_logvar))

        qz_tf_mean, qz_tf_logvar = self.encoder_z_tf(x_tfs, z_receptor)
        z_tf = softplus_pos(reparameterize(qz_tf_mean, qz_tf_logvar))

        qz_target_mean, qz_target_logvar = self.encoder_z_target(x_targets, z_tf)
        z_target = softplus_pos(reparameterize(qz_target_mean, qz_target_logvar))

        out = {
            "z_receptor": z_receptor,
            "z_tf": z_tf,
            "z_target": z_target,
            "qz_receptor_mean": qz_receptor_mean,
            "qz_receptor_logvar": qz_receptor_logvar,
            "qz_tf_mean": qz_tf_mean,
            "qz_tf_logvar": qz_tf_logvar,
            "qz_target_mean": qz_target_mean,
            "qz_target_logvar": qz_target_logvar,
        }

        if self.other_encoder is not None:
            qz_other_mean, qz_other_logvar = self.other_encoder(x_all)
            z_other = softplus_pos(reparameterize(qz_other_mean, qz_other_logvar))
            
            out["z_other"] = z_other
            out["qz_other_mean"] = qz_other_mean
            out["qz_other_logvar"] = qz_other_logvar

        return out

    # -----------------------------------------------------------------
    # Decode
    # -----------------------------------------------------------------

    def decode(
        self,
        x_all: torch.Tensor,
        z_target: torch.Tensor,
        z_tf: torch.Tensor,
        z_receptor: torch.Tensor,
        z_other: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = (
            self.target_head(z_target)
            + self.tf_head(z_tf)
            + self.receptor_head(z_receptor)
        )

        if z_other is not None and self.other_head is not None:
            mu = mu + self.other_head(z_other)

        mu = softplus_pos(mu)

        if self.library_encoder is not None:
            lib_size = self.library_encoder(x_all)
        else:
            lib_size = x_all.sum(dim=-1, keepdim=True).clamp_min(EPS)

        mu = mu * lib_size
        return mu, lib_size

    # -----------------------------------------------------------------
    # Forward
    # -----------------------------------------------------------------

    def forward(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
    ) -> ForwardOutput:
        enc = self.encode(x_all, x_targets, x_tfs, x_receptors)

        prior_z_tf_mean, prior_z_target_mean = self.conditional_prior_means(
            enc["z_receptor"], enc["z_tf"]
        )

        mu, lib_size = self.decode(
                                    x_all=x_all,
                                    z_target=enc["z_target"],
                                    z_tf=enc["z_tf"],
                                    z_receptor=enc["z_receptor"],
                                    z_other=enc.get("z_other"),
                                )

        return ForwardOutput(
            mu=mu,
            z_receptor=enc["z_receptor"],
            z_tf=enc["z_tf"],
            z_target=enc["z_target"],
            qz_receptor_mean=enc["qz_receptor_mean"],
            qz_receptor_logvar=enc["qz_receptor_logvar"],
            qz_tf_mean=enc["qz_tf_mean"],
            qz_tf_logvar=enc["qz_tf_logvar"],
            qz_target_mean=enc["qz_target_mean"],
            qz_target_logvar=enc["qz_target_logvar"],
            prior_z_tf_mean=prior_z_tf_mean,
            prior_z_target_mean=prior_z_target_mean,
            lib_size=lib_size,
            z_other=enc.get("z_other"),
            qz_other_mean=enc.get("qz_other_mean"),
            qz_other_logvar=enc.get("qz_other_logvar"),
        )

    # -----------------------------------------------------------------
    # Loss
    # -----------------------------------------------------------------

    def conditional_gaussian_kl(
        self,
        q_mean: torch.Tensor,
        q_logvar: torch.Tensor,
        p_mean: torch.Tensor,
    ) -> torch.Tensor:
        """
        KL between q=N(q_mean, diag(exp(q_logvar))) and
        p=N(p_mean, I), summed across latent dims.
        """
        return 0.5 * (
            torch.exp(q_logvar) + (q_mean - p_mean).pow(2) - 1.0 - q_logvar
        ).sum(dim=-1)

    def loss(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
        kl_weight: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        out = self.forward(x_all, x_targets, x_tfs, x_receptors)

        theta = softplus_pos(self.raw_theta)
        recon = negative_binomial_nll(x_all, out.mu, theta).sum(dim=-1).mean()

        kl_z_receptor = kl_normal_standard(out.qz_receptor_mean, out.qz_receptor_logvar).mean()
        kl_z_tf = self.conditional_gaussian_kl(
            out.qz_tf_mean,
            out.qz_tf_logvar,
            torch.log(out.prior_z_tf_mean + EPS),
        ).mean()
        kl_z_target = self.conditional_gaussian_kl(
            out.qz_target_mean,
            out.qz_target_logvar,
            torch.log(out.prior_z_target_mean + EPS),
        ).mean()

        # Optional add loss due to residual head
        if out.qz_other_mean is not None and out.qz_other_logvar is not None:
            kl_z_other = kl_normal_standard(out.qz_other_mean, out.qz_other_logvar).mean()
        else:
            kl_z_other = torch.tensor(0.0, device=x_all.device, dtype=x_all.dtype)
        
        total_kl = kl_z_receptor + kl_z_tf + kl_z_target + kl_z_other
        total = recon + kl_weight * total_kl

        return {
            "loss": total,
            "recon": recon,
            "kl_total": total_kl,
            "kl_z_receptor": kl_z_receptor,
            "kl_z_tf": kl_z_tf,
            "kl_z_target": kl_z_target,
            "kl_z_other": kl_z_other,
        }

    # -----------------------------------------------------------------
    # Convenience methods
    # -----------------------------------------------------------------

    @torch.no_grad()
    def get_latents(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
        use_means: bool = True,
    ) -> Dict[str, np.ndarray]:
        if use_means:
            qz_receptor_mean, qz_receptor_logvar = self.encoder_z_receptor(x_receptors)
            z_receptor = softplus_pos(qz_receptor_mean).detach().cpu().numpy()

            qz_tf_mean, qz_tf_logvar = self.encoder_z_tf(x_tfs, z_receptor)
            z_tf = softplus_pos(qz_tf_mean).detach().cpu().numpy()

            qz_target_mean, qz_target_logvar = self.encoder_z_target(x_targets, z_tf)
            z_target = softplus_pos(qz_target_mean).detach().cpu().numpy()
        else:
            enc = self.encode(x_all, x_targets, x_tfs, x_receptors)
            z_receptor, z_tf, z_target = enc["z_receptor"], enc["z_tf"], enc["z_target"]

        out = {"z_receptor": z_receptor, "z_tf": z_tf, "z_target": z_target}

        z_other = None
        if self.other_encoder is not None:
            qz_other_mean, qz_other_logvar = self.other_encoder(x_all)
            z_other = softplus_pos(qz_other_mean).detach().cpu().numpy()

        out["z_other"] = z_other
        return out


    @torch.no_grad()
    def get_cell_enrichments(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
        use_means: bool = True,
    ) -> Dict[str, np.ndarray]:
        if use_means:
            qz_receptor_mean, qz_receptor_logvar = self.encoder_z_receptor(x_receptors)
            z_receptor = softplus_pos(qz_receptor_mean)

            qz_tf_mean, qz_tf_logvar = self.encoder_z_tf(x_tfs, z_receptor)
            z_tf = softplus_pos(qz_tf_mean)

            qz_target_mean, qz_target_logvar = self.encoder_z_target(x_targets, z_tf)
            z_target = softplus_pos(qz_target_mean)
        else:
            enc = self.encode(x_all, x_targets, x_tfs, x_receptors)
            z_receptor, z_tf, z_target = enc["z_receptor"], enc["z_tf"], enc["z_target"]

        # Softmax all latent variables to get relative enrichments per cell
        theta_receptor = nn.Softmax(dim=-1)(z_receptor).detach().cpu().numpy()
        theta_tf = nn.Softmax(dim=-1)(z_tf).detach().cpu().numpy()
        theta_target = nn.Softmax(dim=-1)(z_target).detach().cpu().numpy()

        out = {"receptor": theta_receptor, "tf": theta_tf, "target": theta_target}

        z_other = None
        theta_other = None
        if self.other_encoder is not None:
            qz_other_mean, qz_other_logvar = self.other_encoder(x_all)
            z_other = softplus_pos(qz_other_mean)
            theta_other = nn.Softmax(dim=-1)(z_other).detach().cpu().numpy()
            out["other"] = theta_other

        return out

    @torch.no_grad()
    def get_transition_weights(self) -> Dict[str, np.ndarray]:
        return {
            "z_receptor_to_z_tf": self.z_receptor_to_z_tf.positive_weight().detach().cpu().numpy(),
            "z_tf_to_z_target": self.z_tf_to_z_target.positive_weight().detach().cpu().numpy()
        }
    
    @torch.no_grad()
    def get_cell_transition_scores(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
        use_means: bool = True,
        use_coactivation: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Returns cell-specific transition enrichment scores.

        receptor_to_tf:
            shape [n_cells, k_tf, k_receptor]

        tf_to_target:
            shape [n_cells, k_target, k_tf]
        """
        cell_usages = self.get_cell_enrichments(
            x_all=x_all,
            x_targets=x_targets,
            x_tfs=x_tfs,
            x_receptors=x_receptors,
            use_means=use_means,
        )

        theta_receptor = cell_usages["receptor"]
        theta_tf = cell_usages["tf"]
        theta_target = cell_usages["target"]

        W_r_tf = self.z_receptor_to_z_tf.positive_weight()   # [k_tf, k_receptor]
        W_tf_t = self.z_tf_to_z_target.positive_weight()     # [k_target, k_tf]

        # Source activity times edge weight
        score_r_tf = theta_receptor[:, None, :] * W_r_tf[None, :, :]
        score_tf_t = theta_tf[:, None, :] * W_tf_t[None, :, :]

        if use_coactivation:
            score_r_tf = score_r_tf * theta_tf[:, :, None]
            score_tf_t = score_tf_t * theta_target[:, :, None]

        return {
            "receptor_to_tf": score_r_tf.detach().cpu().numpy(),
            "tf_to_target": score_tf_t.detach().cpu().numpy(),
        }
    
    @torch.no_grad()
    def get_factor_gene_weights(self) -> Dict[str, np.ndarray]:
        out = {
            "target": self.target_head.layer.positive_weight().T.detach().cpu().numpy(),
            "tf": self.tf_head.layer.positive_weight().T.detach().cpu().numpy(),
            "receptor": self.receptor_head.layer.positive_weight().T.detach().cpu().numpy()
            }
        
        if self.other_head is not None:
            out["other"] = self.other_head.layer.positive_weight().T.detach().cpu().numpy()

        return out

    @torch.no_grad()
    def reconstruct(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
    ) -> torch.Tensor:
        out = self.forward(x_all, x_targets, x_tfs, x_receptors)
        return out.mu


# ---------------------------------------------------------------------
# Training wrapper
# ---------------------------------------------------------------------

class HDEFTrainer:
    def __init__(self, model: HierarchicalDEF) -> None:
        self.model = model
        self.config = model.config

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        self.history = {
            "train_loss": [],
            "train_recon": [],
            "train_kl": [],
            "val_loss": [],
            "val_recon": [],
            "val_kl": [],
        }

        self.best_val_loss = float("inf")
        self.best_model_state = None
        self.best_epoch = -1

    def _get_device(self) -> torch.device:
        preferred = self.config.device

        if preferred == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")

        return torch.device("cpu")

    def to_device(self) -> None:
        device = self._get_device()
        self.model.to(device=device, dtype=self.config.dtype)

    def make_loader(
        self,
        x_all: torch.Tensor,
        x_targets: torch.Tensor,
        x_tfs: torch.Tensor,
        x_receptors: torch.Tensor,
        shuffle: bool = True,
    ) -> DataLoader:
        dataset = TensorDataset(x_all, x_targets, x_tfs, x_receptors)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            drop_last=False,
        )

    def kl_weight(self, epoch: int) -> float:
        if self.config.kl_warmup_epochs <= 0:
            return 1.0
        return min(1.0, (epoch + 1) / self.config.kl_warmup_epochs)

    def train_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.train()

        running_loss = 0.0
        running_recon = 0.0
        running_kl = 0.0
        n_batches = 0

        kw = self.kl_weight(epoch)

        for batch in loader:
            x_all, x_targets, x_tfs, x_receptors = [
                b.to(self.model.device, dtype=self.config.dtype) for b in batch
            ]

            self.optimizer.zero_grad(set_to_none=True)

            losses = self.model.loss(
                x_all=x_all,
                x_targets=x_targets,
                x_tfs=x_tfs,
                x_receptors=x_receptors,
                kl_weight=kw,
            )
            losses["loss"].backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.config.grad_clip_norm,
            )

            self.optimizer.step()

            running_loss += losses["loss"].item()
            running_recon += losses["recon"].item()
            running_kl += losses["kl_total"].item()
            n_batches += 1

        metrics = {
            "loss": running_loss / max(n_batches, 1),
            "recon": running_recon / max(n_batches, 1),
            "kl": running_kl / max(n_batches, 1),
        }

        return metrics

    @torch.no_grad()
    def evaluate_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        self.model.eval()

        running_loss = 0.0
        running_recon = 0.0
        running_kl = 0.0
        n_batches = 0

        kw = self.kl_weight(epoch)

        for batch in loader:
            x_all, x_targets, x_tfs, x_receptors = [
                b.to(self.model.device, dtype=self.config.dtype) for b in batch
            ]

            losses = self.model.loss(
                x_all=x_all,
                x_targets=x_targets,
                x_tfs=x_tfs,
                x_receptors=x_receptors,
                kl_weight=kw,
            )

            running_loss += losses["loss"].item()
            running_recon += losses["recon"].item()
            running_kl += losses["kl_total"].item()
            n_batches += 1

        metrics = {
            "loss": running_loss / max(n_batches, 1),
            "recon": running_recon / max(n_batches, 1),
            "kl": running_kl / max(n_batches, 1),
        }
        return metrics

    def fit(
        self,
        x_all_train: torch.Tensor,
        x_targets_train: torch.Tensor,
        x_tfs_train: torch.Tensor,
        x_receptors_train: torch.Tensor,
        x_all_val: Optional[torch.Tensor] = None,
        x_targets_val: Optional[torch.Tensor] = None,
        x_tfs_val: Optional[torch.Tensor] = None,
        x_receptors_val: Optional[torch.Tensor] = None,
        verbose: bool = True,
        print_every_n_epochs: int = 25,
        early_stopping: bool = True,
        patience: int = 20,
        min_delta: float = 1e-4,
        restore_best_weights: bool = True,
    ) -> Dict[str, list]:
        """
        Train the model, optionally with validation and early stopping.
        """

        if print_every_n_epochs <= 0:
            raise ValueError("print_every_n_epochs must be >= 1.")

        self.to_device()

        # -------------------------------------------------------------
        # Build train loader
        # -------------------------------------------------------------
        train_loader = self.make_loader(
            x_all_train,
            x_targets_train,
            x_tfs_train,
            x_receptors_train,
            shuffle=True,
        )

        # -------------------------------------------------------------
        # Build validation loader only if all validation tensors exist
        # -------------------------------------------------------------
        val_inputs = [x_all_val, x_targets_val, x_tfs_val, x_receptors_val]
        has_validation = all(v is not None for v in val_inputs)

        if any(v is not None for v in val_inputs) and not has_validation:
            raise ValueError(
                "Validation was only partially provided. "
                "Either provide all validation tensors or none of them."
            )

        val_loader = None
        if has_validation:
            val_loader = self.make_loader(
                x_all_val,
                x_targets_val,
                x_tfs_val,
                x_receptors_val,
                shuffle=False,
            )

        # -------------------------------------------------------------
        # Ensure best-state tracking attributes exist
        # -------------------------------------------------------------
        if not hasattr(self, "best_val_loss"):
            self.best_val_loss = float("inf")
        if not hasattr(self, "best_epoch"):
            self.best_epoch = -1
        if not hasattr(self, "best_model_state"):
            self.best_model_state = None

        epochs_without_improvement = 0

        # -------------------------------------------------------------
        # Main training loop
        # -------------------------------------------------------------
        for epoch in range(self.config.max_epochs):
            train_metrics = self.train_epoch(train_loader, epoch)

            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_recon"].append(train_metrics["recon"])
            self.history["train_kl"].append(train_metrics["kl"])

            msg = (
                f"[Epoch {epoch + 1:03d}] "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"train_recon={train_metrics['recon']:.4f} | "
                f"train_kl={train_metrics['kl']:.4f}"
            )

            # ---------------------------------------------------------
            # Validation branch
            # ---------------------------------------------------------
            if val_loader is not None:
                val_metrics = self.evaluate_epoch(val_loader, epoch)

                self.history["val_loss"].append(val_metrics["loss"])
                self.history["val_recon"].append(val_metrics["recon"])
                self.history["val_kl"].append(val_metrics["kl"])

                msg += (
                    f" || val_loss={val_metrics['loss']:.4f} | "
                    f"val_recon={val_metrics['recon']:.4f} | "
                    f"val_kl={val_metrics['kl']:.4f}"
                )

                improved = val_metrics["loss"] < (self.best_val_loss - min_delta)

                if improved:
                    self.best_val_loss = val_metrics["loss"]
                    self.best_epoch = epoch
                    self.best_model_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.model.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                should_stop = early_stopping and epochs_without_improvement >= patience

            # ---------------------------------------------------------
            # No validation branch
            # ---------------------------------------------------------
            else:
                self.history["val_loss"].append(float("nan"))
                self.history["val_recon"].append(float("nan"))
                self.history["val_kl"].append(float("nan"))
                should_stop = False

            # ---------------------------------------------------------
            # Periodic printing
            # ---------------------------------------------------------
            if verbose and (((epoch + 1) % print_every_n_epochs == 0) or (epoch == 0)):
                print(msg)

            if should_stop:
                if verbose:
                        print(
                            f"Early stopping triggered at epoch {epoch + 1}. "
                            f"Best validation loss: {self.best_val_loss:.4f} "
                            f"at epoch {self.best_epoch + 1}."
                        )
                break
        # -------------------------------------------------------------
        # Restore best validation model if requested
        # -------------------------------------------------------------
        if restore_best_weights and self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        return self.history