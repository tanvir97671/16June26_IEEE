from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from portal_nf.callbacks import (
    PeriodicPortableCheckpoint,
    StructuredMetricsWriter,
    ThroughputMonitor,
)
from portal_nf.config import dump_json, load_config, with_overrides
from portal_nf.data import NetFlowDataModule
from portal_nf.module import PortalLitModule
from portal_nf.utils import newest_checkpoint, seed_everything


def _resolve_batch_size(config: dict[str, Any]) -> int:
    configured = config["training"]["batch_size"]
    if configured != "auto":
        return int(configured)
    tuning_path = (
        Path(config["run"]["output_dir"]) / "hardware" / "l4_tuning.json"
    )
    if not tuning_path.exists():
        raise FileNotFoundError(
            f"Automatic batch size requested, but {tuning_path} does not exist. "
            "Turn on the L4 and run `python -m portal_nf.tune_batch --config "
            f"{config['_config_path']}` first."
        )
    return int(json.loads(tuning_path.read_text(encoding="utf-8"))["recommended"])


def _find_resume(run_dir: Path, requested: str) -> Path | None:
    if requested == "none":
        return None
    explicit = Path(requested)
    if requested != "auto":
        if not explicit.exists():
            raise FileNotFoundError(f"Checkpoint does not exist: {explicit}")
        return explicit.resolve()
    candidates = [run_dir / "checkpoints" / "last.ckpt"]
    recovery_pointer = run_dir / "recovery" / "latest.txt"
    if recovery_pointer.exists():
        candidate = run_dir / "recovery" / recovery_pointer.read_text(
            encoding="utf-8"
        ).strip()
        candidates.append(candidate)
    return newest_checkpoint(
        [
            *candidates,
            *run_dir.glob("**/*.ckpt"),
        ]
    )


def _next_log_version(run_dir: Path) -> str:
    logs_dir = run_dir / "logs"
    existing = []
    if logs_dir.exists():
        for path in logs_dir.glob("session-*"):
            try:
                existing.append(int(path.name.rsplit("-", 1)[1]))
            except ValueError:
                continue
    return f"session-{max(existing, default=-1) + 1:03d}"


def _load_pretrained_encoder(module: PortalLitModule, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    prefixes = (
        "model.tokenizer.",
        "model.cls_token",
        "model.mask_token",
        "model.encoder.",
        "model.norm.",
        "model.reconstruction_head.",
    )
    encoder_state = {
        key: value for key, value in state.items() if key.startswith(prefixes)
    }
    missing, unexpected = module.load_state_dict(encoder_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected pretrained keys: {unexpected}")
    print(
        f"[pretrain] loaded {len(encoder_state)} encoder tensors from {checkpoint}; "
        f"{len(missing)} task-head tensors initialized for fine-tuning"
    )


def _find_pretrain_checkpoint(config: dict[str, Any], run_id: str) -> Path:
    pretrain_dir = (
        Path(config["run"]["output_dir"]) / "runs" / run_id / "pretrain"
    )
    candidate = newest_checkpoint(
        [
            pretrain_dir / "checkpoints" / "last.ckpt",
            *pretrain_dir.glob("**/*.ckpt"),
        ]
    )
    if candidate is None:
        raise FileNotFoundError(
            f"No pretraining checkpoint found below {pretrain_dir}. "
            "Run the pretrain command first or pass --encoder-checkpoint."
        )
    return candidate


def _apply_variant(config: dict[str, Any], variant: str | None) -> None:
    if variant is None:
        return
    config["model"]["variant"] = variant
    if variant == "plain_transformer":
        config["model"]["mask_probability"] = 0.0
        config["training"]["family_loss_weight"] = 0.0
        config["training"]["domain_loss_weight"] = 0.0
        config["training"]["reconstruction_loss_weight"] = 0.0
    elif variant == "mlp":
        config["model"]["mask_probability"] = 0.0
        config["training"]["family_loss_weight"] = 0.0
        config["training"]["domain_loss_weight"] = 0.0
        config["training"]["reconstruction_loss_weight"] = 0.0
    elif variant == "no_domain":
        config["training"]["domain_loss_weight"] = 0.0
    elif variant == "no_family":
        config["training"]["family_loss_weight"] = 0.0
    elif variant == "no_reconstruction":
        config["training"]["reconstruction_loss_weight"] = 0.0
        config["model"]["mask_probability"] = 0.0


def build_trainer(
    config: dict[str, Any],
    *,
    stage_name: str,
    run_dir: Path,
) -> tuple[L.Trainer, ModelCheckpoint]:
    training = config["training"]
    checkpoint_dir = run_dir / "checkpoints"
    monitor = "val/pretrain_loss" if stage_name == "pretrain" else "val/auprc"
    mode = "min" if stage_name == "pretrain" else "max"
    best_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best-epoch={epoch:03d}-step={step}",
        monitor=monitor,
        mode=mode,
        save_top_k=2,
        save_last=True,
        every_n_epochs=1,
        auto_insert_metric_name=False,
    )
    callbacks = [
        best_checkpoint,
        PeriodicPortableCheckpoint(
            run_dir / "recovery",
            every_minutes=float(training.get("checkpoint_every_minutes", 20)),
            keep_last=int(training.get("recovery_checkpoints_to_keep", 3)),
        ),
        StructuredMetricsWriter(run_dir / "metrics" / "epoch_metrics.jsonl"),
        ThroughputMonitor(),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    logger = CSVLogger(
        save_dir=run_dir / "logs",
        name="",
        version=_next_log_version(run_dir),
    )
    max_epochs = int(
        training[
            "pretrain_epochs" if stage_name == "pretrain" else "finetune_epochs"
        ]
    )
    trainer = L.Trainer(
        accelerator=training.get("accelerator", "auto"),
        devices=training.get("devices", 1),
        precision=training.get("precision", "32-true"),
        max_epochs=max_epochs,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=float(training.get("gradient_clip_val", 1.0)),
        accumulate_grad_batches=int(training.get("accumulate_grad_batches", 1)),
        benchmark=bool(training.get("benchmark", torch.cuda.is_available())),
        deterministic=training.get("deterministic", False),
        log_every_n_steps=int(training.get("log_every_n_steps", 10)),
        num_sanity_val_steps=int(training.get("num_sanity_val_steps", 2)),
        limit_train_batches=training.get("limit_train_batches", 1.0),
        limit_val_batches=training.get("limit_val_batches", 1.0),
        enable_progress_bar=True,
    )
    return trainer, best_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PORTAL-NF")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=("pretrain", "finetune"), required=True)
    parser.add_argument("--held-out")
    parser.add_argument("--run-id")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--variant",
        choices=(
            "portal",
            "plain_transformer",
            "mlp",
            "no_domain",
            "no_family",
            "no_reconstruction",
        ),
    )
    parser.add_argument(
        "--resume",
        default="auto",
        help="'auto', 'none', or a checkpoint path",
    )
    parser.add_argument(
        "--encoder-checkpoint",
        default="auto",
        help="Fine-tuning only: 'auto' or a pretraining checkpoint path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = with_overrides(
        load_config(args.config),
        held_out=args.held_out,
        run_id=args.run_id,
        batch_size=args.batch_size,
    )
    _apply_variant(config, args.variant)
    seed = int(config["seed"])
    seed_everything(seed)
    L.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("high")

    run_id = config["run"]["id"]
    run_dir = (
        Path(config["run"]["output_dir"]) / "runs" / run_id / args.stage
    ).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_json(config, run_dir / "resolved_config.json")
    batch_size = _resolve_batch_size(config)
    print(f"[train] stage={args.stage} batch_size={batch_size} run_dir={run_dir}")

    data_module = NetFlowDataModule(
        config,
        batch_size=batch_size,
        scaler_output_path=run_dir / "preprocessor.json",
    )
    data_module.prepare_data()
    data_module.setup("fit")
    module = PortalLitModule(
        config["model"],
        config["training"],
        data_module.metadata,
        args.stage,
    )

    resume_path = _find_resume(run_dir, args.resume)
    if resume_path is not None:
        print(f"[resume] restoring complete state from {resume_path}")
    elif args.stage == "finetune":
        variant = config["model"].get("variant", "portal")
        if args.encoder_checkpoint != "none" and variant != "mlp":
            encoder_checkpoint = (
                _find_pretrain_checkpoint(config, run_id)
                if args.encoder_checkpoint == "auto"
                else Path(args.encoder_checkpoint).expanduser().resolve()
            )
            _load_pretrained_encoder(module, encoder_checkpoint)

    trainer, best_checkpoint = build_trainer(
        config, stage_name=args.stage, run_dir=run_dir
    )
    trainer.fit(
        module,
        datamodule=data_module,
        ckpt_path=str(resume_path) if resume_path is not None else None,
    )
    if trainer.is_global_zero:
        summary = {
            "run_id": run_id,
            "stage": args.stage,
            "held_out": config["data"]["held_out"],
            "batch_size": batch_size,
            "best_model_path": best_checkpoint.best_model_path,
            "best_model_score": (
                float(best_checkpoint.best_model_score)
                if best_checkpoint.best_model_score is not None
                else None
            ),
            "last_model_path": best_checkpoint.last_model_path,
        }
        dump_json(summary, run_dir / "training_summary.json")
        print(f"[done] best checkpoint: {best_checkpoint.best_model_path}")


if __name__ == "__main__":
    main()
