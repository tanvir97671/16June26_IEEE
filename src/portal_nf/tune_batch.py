from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import torch

from portal_nf.config import dump_json, load_config
from portal_nf.data import NetFlowDataModule
from portal_nf.module import PortalLitModule
from portal_nf.utils import seed_everything


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if isinstance(value, torch.Tensor)
    }


def _benchmark_candidate(
    config: dict[str, Any],
    batch_size: int,
    *,
    warmup_steps: int,
    benchmark_steps: int,
) -> dict[str, float | int | str]:
    data_module = NetFlowDataModule(config, batch_size=batch_size)
    data_module.prepare_data()
    data_module.setup("fit")
    batch = next(iter(data_module.train_dataloader()))
    actual_batch_size = int(batch["label"].shape[0])
    device = torch.device("cuda")
    tensor_batch = _to_device(batch, device)
    module = PortalLitModule(
        config["model"],
        config["training"],
        data_module.metadata,
        "finetune",
    ).to(device)
    module.train()
    optimizer = torch.optim.AdamW(
        module.parameters(),
        lr=float(config["training"]["learning_rate"]),
        fused=True,
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    total_steps = warmup_steps + benchmark_steps
    started = 0.0
    try:
        for step in range(total_steps):
            optimizer.zero_grad(set_to_none=True)
            if step == warmup_steps:
                torch.cuda.synchronize()
                started = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = module(
                    tensor_batch,
                    mask_probability=float(
                        config["model"].get("mask_probability", 0.15)
                    ),
                    domain_coefficient=1.0,
                )
                losses = module._supervised_losses(tensor_batch, output)
            losses["total"].backward()
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated()
        total_memory = torch.cuda.get_device_properties(0).total_memory
        return {
            "candidate": batch_size,
            "actual_batch_size": actual_batch_size,
            "status": "ok",
            "samples_per_second": actual_batch_size * benchmark_steps / elapsed,
            "peak_memory_gb": peak / (1024**3),
            "memory_fraction": peak / total_memory,
        }
    except torch.OutOfMemoryError:
        return {
            "candidate": batch_size,
            "actual_batch_size": actual_batch_size,
            "status": "out_of_memory",
        }
    finally:
        del optimizer, module, tensor_batch, batch, data_module
        gc.collect()
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark real NetFlow batches and choose an L4 batch size"
    )
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for L4 batch-size tuning")
    device_name = torch.cuda.get_device_name(0)
    if bool(config["hardware"].get("require_l4", True)) and "L4" not in device_name:
        raise RuntimeError(
            f"This configuration requires an NVIDIA L4, but detected {device_name}"
        )
    seed_everything(int(config["seed"]))
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    results = []
    for candidate in config["hardware"]["batch_candidates"]:
        print(f"[tune] benchmarking batch_size={candidate} on {device_name}")
        result = _benchmark_candidate(
            config,
            int(candidate),
            warmup_steps=int(config["hardware"].get("warmup_steps", 2)),
            benchmark_steps=int(config["hardware"].get("benchmark_steps", 5)),
        )
        results.append(result)
        print(f"[tune] {result}")

    successful = [result for result in results if result["status"] == "ok"]
    if not successful:
        raise RuntimeError("All configured batch sizes ran out of memory")
    target = float(config["hardware"].get("target_memory_fraction", 0.9))
    preferred = [
        result for result in successful if result["memory_fraction"] <= target
    ] or successful
    best = max(
        preferred,
        key=lambda result: (
            float(result["samples_per_second"]),
            int(result["actual_batch_size"]),
        ),
    )
    output = {
        "device": device_name,
        "recommended": int(best["actual_batch_size"]),
        "selection_rule": (
            "Highest measured real-batch throughput below the configured peak "
            "memory fraction; OOM candidates are caught and excluded."
        ),
        "target_memory_fraction": target,
        "results": results,
    }
    output_path = (
        Path(config["run"]["output_dir"]) / "hardware" / "l4_tuning.json"
    )
    dump_json(output, output_path)
    print(f"[done] recommended batch size: {output['recommended']}")
    print(f"[done] tuning report: {output_path.resolve()}")


if __name__ == "__main__":
    main()
