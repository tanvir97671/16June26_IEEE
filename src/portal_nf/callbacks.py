from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import lightning as L
import torch

from portal_nf.utils import atomic_text


class StructuredMetricsWriter(L.Callback):
    def __init__(self, output_path: str | Path) -> None:
        self.output_path = Path(output_path)

    @staticmethod
    def _metrics(trainer: L.Trainer) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for name, value in trainer.callback_metrics.items():
            if isinstance(value, torch.Tensor) and value.numel() == 1:
                metrics[name] = float(value.detach().cpu())
            elif isinstance(value, (float, int)):
                metrics[name] = float(value)
        return metrics

    def _write(self, trainer: L.Trainer, event: str) -> None:
        if not trainer.is_global_zero:
            return
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "event": event,
            "epoch": trainer.current_epoch,
            "global_step": trainer.global_step,
            "metrics": self._metrics(trainer),
            "timestamp_unix": time.time(),
        }
        with self.output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def on_validation_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self._write(trainer, "validation_epoch_end")

    def on_test_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self._write(trainer, "test_epoch_end")


class PeriodicPortableCheckpoint(L.Callback):
    def __init__(
        self,
        directory: str | Path,
        *,
        every_minutes: float,
        keep_last: int,
    ) -> None:
        self.directory = Path(directory)
        self.every_seconds = float(every_minutes) * 60.0
        self.keep_last = int(keep_last)
        self.last_saved_at = 0.0

    def on_fit_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self.last_saved_at = time.monotonic()

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if not trainer.is_global_zero or self.every_seconds <= 0:
            return
        now = time.monotonic()
        if now - self.last_saved_at < self.every_seconds:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"recovery-step={trainer.global_step:09d}.ckpt"
        trainer.save_checkpoint(path)
        atomic_text(self.directory / "latest.txt", path.name + "\n")
        self.last_saved_at = now
        checkpoints = sorted(
            self.directory.glob("recovery-step=*.ckpt"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        for old in checkpoints[self.keep_last :]:
            old.unlink(missing_ok=True)


class ThroughputMonitor(L.Callback):
    def __init__(self) -> None:
        self.started_at = 0.0
        self.samples = 0

    def on_train_epoch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self.started_at = time.perf_counter()
        self.samples = 0
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.samples += int(batch["label"].shape[0])

    def on_train_epoch_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        elapsed = max(time.perf_counter() - self.started_at, 1e-6)
        pl_module.log(
            "perf/train_samples_per_second",
            self.samples / elapsed,
            on_epoch=True,
        )
        if torch.cuda.is_available():
            pl_module.log(
                "perf/peak_gpu_memory_gb",
                torch.cuda.max_memory_allocated() / (1024**3),
                on_epoch=True,
            )


def copy_checkpoint(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    shutil.copy2(source, temporary)
    temporary.replace(destination)

