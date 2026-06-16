from __future__ import annotations

import math
from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
    BinaryMatthewsCorrCoef,
    MulticlassF1Score,
)

from portal_nf.model import MLPNet, PortalNet, PortalOutput


class PortalLitModule(L.LightningModule):
    def __init__(
        self,
        model_config: dict[str, Any],
        training_config: dict[str, Any],
        data_metadata: dict[str, Any],
        stage_name: str,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.stage_name = stage_name
        self.model_config = model_config
        self.training_config = training_config
        self.data_metadata = data_metadata
        common = {
            "num_numeric": len(data_metadata["numeric_features"]),
            "categorical_cardinalities": data_metadata[
                "categorical_cardinalities"
            ],
            "num_domains": data_metadata["num_domains"],
            "token_dim": int(model_config["token_dim"]),
            "dropout": float(model_config.get("dropout", 0.1)),
        }
        if model_config.get("variant", "portal") == "mlp":
            self.model = MLPNet(**common)
        else:
            self.model = PortalNet(
                **common,
                num_heads=int(model_config["num_heads"]),
                num_layers=int(model_config["num_layers"]),
                feedforward_multiplier=int(
                    model_config.get("feedforward_multiplier", 4)
                ),
            )
        self.val_auroc = BinaryAUROC()
        self.val_auprc = BinaryAveragePrecision()
        self.val_f1 = BinaryF1Score()
        self.val_mcc = BinaryMatthewsCorrCoef()
        self.val_family_f1 = MulticlassF1Score(num_classes=7, average="macro")
        self.test_auroc = BinaryAUROC()
        self.test_auprc = BinaryAveragePrecision()
        self.test_f1 = BinaryF1Score()
        self.test_mcc = BinaryMatthewsCorrCoef()
        self.test_family_f1 = MulticlassF1Score(num_classes=7, average="macro")

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        *,
        mask_probability: float = 0.0,
        domain_coefficient: float = 0.0,
    ) -> PortalOutput:
        return self.model(
            batch["numeric"],
            batch["numeric_missing"],
            batch["categorical"],
            mask_probability=mask_probability,
            domain_coefficient=domain_coefficient,
        )

    def _domain_coefficient(self) -> float:
        if self.trainer is None:
            return 0.0
        total = max(1, int(self.trainer.estimated_stepping_batches))
        progress = min(1.0, self.global_step / total)
        return float(2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0)

    @staticmethod
    def _reconstruction_loss(output: PortalOutput) -> torch.Tensor:
        if not output.mask.any():
            return output.reconstructed_tokens.sum() * 0.0
        return F.smooth_l1_loss(
            output.reconstructed_tokens[output.mask],
            output.target_tokens[output.mask],
        )

    def _supervised_losses(
        self, batch: dict[str, torch.Tensor], output: PortalOutput
    ) -> dict[str, torch.Tensor]:
        binary = F.binary_cross_entropy_with_logits(
            output.binary_logits, batch["label"]
        )
        family = F.cross_entropy(
            output.family_logits,
            batch["family"],
            label_smoothing=float(
                self.training_config.get("family_label_smoothing", 0.05)
            ),
        )
        if output.domain_logits.shape[-1] == 1:
            domain = output.domain_logits.sum() * 0.0
        else:
            domain = F.cross_entropy(output.domain_logits, batch["domain"])
        reconstruction = self._reconstruction_loss(output)
        total = (
            binary
            + float(self.training_config.get("family_loss_weight", 0.3)) * family
            + float(self.training_config.get("domain_loss_weight", 0.2)) * domain
            + float(self.training_config.get("reconstruction_loss_weight", 0.1))
            * reconstruction
        )
        return {
            "total": total,
            "binary": binary,
            "family": family,
            "domain": domain,
            "reconstruction": reconstruction,
        }

    def training_step(
        self, batch: dict[str, torch.Tensor], batch_index: int
    ) -> torch.Tensor:
        mask_probability = float(self.model_config.get("mask_probability", 0.15))
        if self.stage_name == "pretrain":
            output = self(batch, mask_probability=mask_probability)
            loss = self._reconstruction_loss(output)
            self.log(
                "train/pretrain_loss",
                loss,
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch["label"].shape[0],
            )
            return loss

        output = self(
            batch,
            mask_probability=mask_probability,
            domain_coefficient=self._domain_coefficient(),
        )
        losses = self._supervised_losses(batch, output)
        for name, value in losses.items():
            self.log(
                f"train/{name}_loss",
                value,
                on_step=(name == "total"),
                on_epoch=True,
                prog_bar=(name == "total"),
                batch_size=batch["label"].shape[0],
            )
        return losses["total"]

    def validation_step(
        self, batch: dict[str, torch.Tensor], batch_index: int
    ) -> None:
        if self.stage_name == "pretrain":
            masked = self(
                batch,
                mask_probability=float(
                    self.model_config.get("mask_probability", 0.15)
                ),
            )
            loss = self._reconstruction_loss(masked)
            self.log(
                "val/pretrain_loss",
                loss,
                on_epoch=True,
                prog_bar=True,
                batch_size=batch["label"].shape[0],
            )
            return

        output = self(batch)
        losses = self._supervised_losses(batch, output)
        probabilities = torch.sigmoid(output.binary_logits)
        self.val_auroc.update(probabilities, batch["label"].long())
        self.val_auprc.update(probabilities, batch["label"].long())
        self.val_f1.update(probabilities, batch["label"].long())
        self.val_mcc.update(probabilities, batch["label"].long())
        self.val_family_f1.update(output.family_logits, batch["family"])
        batch_size = batch["label"].shape[0]
        self.log(
            "val/loss",
            losses["total"],
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log("val/auroc", self.val_auroc, on_epoch=True, batch_size=batch_size)
        self.log(
            "val/auprc",
            self.val_auprc,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log("val_auprc", self.val_auprc, on_epoch=True, batch_size=batch_size)
        self.log("val/f1", self.val_f1, on_epoch=True, batch_size=batch_size)
        self.log("val/mcc", self.val_mcc, on_epoch=True, batch_size=batch_size)
        self.log(
            "val/family_macro_f1",
            self.val_family_f1,
            on_epoch=True,
            batch_size=batch_size,
        )

    def test_step(self, batch: dict[str, torch.Tensor], batch_index: int) -> None:
        output = self(batch)
        probabilities = torch.sigmoid(output.binary_logits)
        self.test_auroc.update(probabilities, batch["label"].long())
        self.test_auprc.update(probabilities, batch["label"].long())
        self.test_f1.update(probabilities, batch["label"].long())
        self.test_mcc.update(probabilities, batch["label"].long())
        self.test_family_f1.update(output.family_logits, batch["family"])
        self.log("test/auroc", self.test_auroc, on_epoch=True)
        self.log("test/auprc", self.test_auprc, on_epoch=True)
        self.log("test/f1", self.test_f1, on_epoch=True)
        self.log("test/mcc", self.test_mcc, on_epoch=True)
        self.log("test/family_macro_f1", self.test_family_f1, on_epoch=True)

    def predict_step(
        self, batch: dict[str, torch.Tensor], batch_index: int
    ) -> dict[str, torch.Tensor]:
        output = self(batch)
        return {
            "probability": torch.sigmoid(output.binary_logits),
            "family_probability": torch.softmax(output.family_logits, dim=-1),
            "representation": output.representation,
        }

    def configure_optimizers(self):
        optimizer_kwargs = {
            "lr": float(self.training_config["learning_rate"]),
            "weight_decay": float(self.training_config.get("weight_decay", 1e-4)),
        }
        if torch.cuda.is_available():
            optimizer_kwargs["fused"] = True
        optimizer = torch.optim.AdamW(self.parameters(), **optimizer_kwargs)
        epochs = int(
            self.training_config[
                "pretrain_epochs"
                if self.stage_name == "pretrain"
                else "finetune_epochs"
            ]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=float(self.training_config["learning_rate"]) * 0.05,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
