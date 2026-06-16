from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from portal_nf.config import dump_json
from portal_nf.data_sources import (
    CATEGORICAL_CARDINALITIES,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
)


ARRAY_KEYS = (
    "numeric",
    "numeric_missing",
    "categorical",
    "label",
    "family",
    "timestamp",
    "attack",
)


@dataclass
class RobustScaler:
    median: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> "RobustScaler":
        median = np.median(values, axis=0)
        lower = np.quantile(values, 0.25, axis=0)
        upper = np.quantile(values, 0.75, axis=0)
        scale = np.maximum(upper - lower, 1e-3)
        return cls(median=median.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        transformed = (values - self.median) / self.scale
        return np.clip(transformed, -12.0, 12.0).astype(np.float32)

    def as_dict(self) -> dict[str, Any]:
        return {
            "features": NUMERIC_COLUMNS,
            "median": self.median.tolist(),
            "scale": self.scale.tolist(),
        }


class FlowDataset(Dataset[dict[str, Any]]):
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.arrays = arrays

    def __len__(self) -> int:
        return len(self.arrays["label"])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "numeric": torch.from_numpy(self.arrays["numeric"][index]),
            "numeric_missing": torch.from_numpy(
                self.arrays["numeric_missing"][index]
            ),
            "categorical": torch.from_numpy(self.arrays["categorical"][index]),
            "label": torch.tensor(self.arrays["label"][index], dtype=torch.float32),
            "family": torch.tensor(self.arrays["family"][index], dtype=torch.long),
            "domain": torch.tensor(self.arrays["domain"][index], dtype=torch.long),
            "timestamp": torch.tensor(
                self.arrays["timestamp"][index], dtype=torch.long
            ),
            "attack": str(self.arrays["attack"][index]),
        }


def _select(arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    return {key: arrays[key][indices] for key in ARRAY_KEYS}


def _concat(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not parts:
        raise ValueError("Cannot concatenate an empty dataset list")
    return {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in parts[0]
    }


class NetFlowDataModule(L.LightningDataModule):
    def __init__(
        self,
        config: dict[str, Any],
        *,
        batch_size: int,
        scaler_output_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.batch_size = int(batch_size)
        self.scaler_output_path = (
            Path(scaler_output_path) if scaler_output_path is not None else None
        )
        self.train_dataset: FlowDataset | None = None
        self.validation_dataset: FlowDataset | None = None
        self.calibration_dataset: FlowDataset | None = None
        self.test_dataset: FlowDataset | None = None
        self.scaler: RobustScaler | None = None
        self.source_domains: list[str] = []
        self._is_setup = False

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "numeric_features": NUMERIC_COLUMNS,
            "categorical_features": CATEGORICAL_COLUMNS,
            "categorical_cardinalities": [
                CATEGORICAL_CARDINALITIES[name] for name in CATEGORICAL_COLUMNS
            ],
            "num_domains": len(self.source_domains),
        }

    def prepare_data(self) -> None:
        processed = Path(self.config["data"]["processed_dir"])
        missing = [
            name
            for name in self.config["data"]["sources"]
            if not (processed / f"{name}.npz").exists()
        ]
        if missing:
            raise FileNotFoundError(
                "Prepared datasets are missing: "
                f"{missing}. Run `python -m portal_nf.prepare --config "
                f"{self.config['_config_path']}` on CPU first."
            )

    def setup(self, stage: str | None = None) -> None:
        if self._is_setup:
            return
        data_config = self.config["data"]
        processed = Path(data_config["processed_dir"])
        held_out = data_config["held_out"]
        source_names = list(data_config["sources"])
        if held_out not in source_names:
            raise ValueError(f"Held-out dataset {held_out!r} is not in data.sources")
        self.source_domains = [name for name in source_names if name != held_out]
        if not self.source_domains:
            raise ValueError("At least one source domain is required")

        train_parts: list[dict[str, np.ndarray]] = []
        validation_parts: list[dict[str, np.ndarray]] = []
        calibration_parts: list[dict[str, np.ndarray]] = []
        test_part: dict[str, np.ndarray] | None = None
        val_fraction = float(data_config.get("validation_fraction", 0.15))
        calibration_fraction = float(data_config.get("calibration_fraction", 0.15))
        if val_fraction + calibration_fraction >= 0.5:
            raise ValueError("Validation plus calibration fractions must be below 0.5")

        for name in source_names:
            with np.load(processed / f"{name}.npz", allow_pickle=False) as loaded:
                arrays = {key: loaded[key] for key in ARRAY_KEYS}
            ordering = np.argsort(arrays["timestamp"], kind="stable")
            arrays = _select(arrays, ordering)
            if name == held_out:
                arrays["domain"] = np.full(len(ordering), -1, dtype=np.int64)
                test_part = arrays
                continue

            domain_id = self.source_domains.index(name)
            count = len(ordering)
            train_end = int(count * (1.0 - val_fraction - calibration_fraction))
            validation_end = int(count * (1.0 - calibration_fraction))
            split_indices = (
                np.arange(0, train_end),
                np.arange(train_end, validation_end),
                np.arange(validation_end, count),
            )
            for destination, indices in zip(
                (train_parts, validation_parts, calibration_parts), split_indices
            ):
                selected = _select(arrays, indices)
                selected["domain"] = np.full(
                    len(indices), domain_id, dtype=np.int64
                )
                destination.append(selected)

        if test_part is None:
            raise RuntimeError("Held-out dataset was not loaded")
        train = _concat(train_parts)
        validation = _concat(validation_parts)
        calibration = _concat(calibration_parts)
        self.scaler = RobustScaler.fit(train["numeric"])
        for arrays in (train, validation, calibration, test_part):
            arrays["numeric"] = self.scaler.transform(arrays["numeric"])

        self.train_dataset = FlowDataset(train)
        self.validation_dataset = FlowDataset(validation)
        self.calibration_dataset = FlowDataset(calibration)
        self.test_dataset = FlowDataset(test_part)
        self._is_setup = True

        if self.scaler_output_path is not None:
            dump_json(
                {
                    **self.scaler.as_dict(),
                    "held_out": held_out,
                    "source_domains": self.source_domains,
                },
                self.scaler_output_path,
            )

    def _loader(
        self,
        dataset: FlowDataset | None,
        *,
        shuffle: bool,
        drop_last: bool,
    ) -> DataLoader:
        if dataset is None:
            raise RuntimeError("DataModule.setup() has not completed")
        workers = int(self.config["data"].get("num_workers", 0))
        kwargs: dict[str, Any] = {
            "dataset": dataset,
            "batch_size": self.batch_size,
            "shuffle": shuffle,
            "drop_last": drop_last,
            "num_workers": workers,
            "pin_memory": bool(self.config["data"].get("pin_memory", True)),
        }
        if workers > 0:
            kwargs.update(
                persistent_workers=True,
                prefetch_factor=int(self.config["data"].get("prefetch_factor", 4)),
            )
        return DataLoader(**kwargs)

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True, drop_last=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(
            self.validation_dataset, shuffle=False, drop_last=False
        )

    def calibration_dataloader(self) -> DataLoader:
        return self._loader(
            self.calibration_dataset, shuffle=False, drop_last=False
        )

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, shuffle=False, drop_last=False)

