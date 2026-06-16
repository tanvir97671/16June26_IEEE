from __future__ import annotations

import argparse
import ipaddress
import math
import random
import struct
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import requests

from portal_nf.config import dump_json, load_config
from portal_nf.data_sources import (
    CATEGORICAL_CARDINALITIES,
    CATEGORICAL_COLUMNS,
    FAMILY_NAMES,
    NUMERIC_COLUMNS,
    RAW_COLUMNS,
    SOURCES,
    DatasetSource,
    attack_family,
)
from portal_nf.utils import stable_bucket


API_ROOT = "https://api.rdm.uq.edu.au"
EOCD_SIGNATURE = b"PK\x05\x06"
CENTRAL_SIGNATURE = b"PK\x01\x02"
LOCAL_SIGNATURE = b"PK\x03\x04"


@dataclass
class RemoteEntry:
    filename: str
    compression: int
    compressed_size: int
    uncompressed_size: int
    local_header_offset: int
    data_offset: int


class RemoteZipCSV:
    def __init__(
        self,
        source: DatasetSource,
        *,
        chunk_bytes: int,
        timeout_seconds: int = 90,
        retries: int = 5,
    ) -> None:
        self.source = source
        self.chunk_bytes = chunk_bytes
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.session = requests.Session()
        self.url = ""
        self.total_archive_bytes = 0
        self.bytes_downloaded = 0
        self.entry: RemoteEntry | None = None
        self._refresh_url()
        self.entry = self._locate_csv()

    def _refresh_url(self) -> None:
        response = self.session.get(
            f"{API_ROOT}/datasets/{self.source.uuid}/download",
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        payload = response.json()
        if payload.get("packagingStatus") != 0 or not payload.get("url"):
            raise RuntimeError(f"{self.source.name} is not ready for public download")
        self.url = payload["url"]

    def _range_get(self, start: int, end: int) -> bytes:
        last_error: Exception | None = None
        for attempt in range(self.retries):
            try:
                response = self.session.get(
                    self.url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=self.timeout_seconds,
                )
                if response.status_code == 403:
                    self._refresh_url()
                    continue
                if response.status_code != 206:
                    raise RuntimeError(
                        f"Expected HTTP 206, got {response.status_code} for "
                        f"{self.source.name} bytes {start}-{end}"
                    )
                content_range = response.headers.get("Content-Range", "")
                if "/" in content_range:
                    self.total_archive_bytes = int(content_range.rsplit("/", 1)[1])
                self.bytes_downloaded += len(response.content)
                return response.content
            except (requests.RequestException, RuntimeError) as error:
                last_error = error
                time.sleep(min(2**attempt, 15))
        raise RuntimeError(
            f"Range download failed for {self.source.name}: {last_error}"
        ) from last_error

    def _locate_csv(self) -> RemoteEntry:
        first = self._range_get(0, 0)
        if len(first) != 1 or not self.total_archive_bytes:
            raise RuntimeError(f"Could not determine archive size for {self.source.name}")
        tail_start = max(0, self.total_archive_bytes - 131_072)
        tail = self._range_get(tail_start, self.total_archive_bytes - 1)
        eocd_index = tail.rfind(EOCD_SIGNATURE)
        if eocd_index < 0:
            raise RuntimeError(f"ZIP end-of-directory not found for {self.source.name}")
        eocd = struct.unpack("<4s4H2IH", tail[eocd_index : eocd_index + 22])
        central_size, central_offset = eocd[5], eocd[6]
        central = self._range_get(
            central_offset, central_offset + central_size - 1
        )

        offset = 0
        selected: tuple[str, int, int, int, int] | None = None
        while offset + 46 <= len(central):
            fields = struct.unpack("<4s6H3I5H2I", central[offset : offset + 46])
            if fields[0] != CENTRAL_SIGNATURE:
                break
            compression = fields[4]
            compressed_size = fields[8]
            uncompressed_size = fields[9]
            filename_length, extra_length, comment_length = fields[10:13]
            local_offset = fields[16]
            name_start = offset + 46
            name_end = name_start + filename_length
            filename = central[name_start:name_end].decode("utf-8")
            extra = central[name_end : name_end + extra_length]
            if compressed_size == 0xFFFFFFFF or uncompressed_size == 0xFFFFFFFF:
                compressed_size, uncompressed_size = self._zip64_sizes(
                    extra, compressed_size, uncompressed_size
                )
            if filename.endswith(self.source.expected_csv_suffix):
                selected = (
                    filename,
                    compression,
                    compressed_size,
                    uncompressed_size,
                    local_offset,
                )
                break
            offset = name_end + extra_length + comment_length

        if selected is None:
            raise RuntimeError(
                f"CSV ending in {self.source.expected_csv_suffix} not found"
            )
        filename, compression, compressed_size, uncompressed_size, local_offset = (
            selected
        )
        local = self._range_get(local_offset, local_offset + 65_535)
        local_fields = struct.unpack("<4s5H3I2H", local[:30])
        if local_fields[0] != LOCAL_SIGNATURE:
            raise RuntimeError(f"Invalid local ZIP header for {self.source.name}")
        filename_length, extra_length = local_fields[-2:]
        data_offset = local_offset + 30 + filename_length + extra_length
        if compression != 8:
            raise RuntimeError(
                f"Unsupported ZIP compression {compression}; expected DEFLATE"
            )
        return RemoteEntry(
            filename=filename,
            compression=compression,
            compressed_size=compressed_size,
            uncompressed_size=uncompressed_size,
            local_header_offset=local_offset,
            data_offset=data_offset,
        )

    @staticmethod
    def _zip64_sizes(
        extra: bytes, compressed_size: int, uncompressed_size: int
    ) -> tuple[int, int]:
        cursor = 0
        while cursor + 4 <= len(extra):
            header_id, data_size = struct.unpack("<HH", extra[cursor : cursor + 4])
            payload = extra[cursor + 4 : cursor + 4 + data_size]
            if header_id == 0x0001:
                payload_cursor = 0
                if uncompressed_size == 0xFFFFFFFF:
                    uncompressed_size = struct.unpack(
                        "<Q", payload[payload_cursor : payload_cursor + 8]
                    )[0]
                    payload_cursor += 8
                if compressed_size == 0xFFFFFFFF:
                    compressed_size = struct.unpack(
                        "<Q", payload[payload_cursor : payload_cursor + 8]
                    )[0]
                return compressed_size, uncompressed_size
            cursor += 4 + data_size
        return compressed_size, uncompressed_size

    def iter_lines(self, max_rows: int | None = None) -> Iterator[bytes]:
        if self.entry is None:
            raise RuntimeError("ZIP entry has not been located")
        decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
        position = self.entry.data_offset
        compressed_end = position + self.entry.compressed_size
        buffer = b""
        yielded = 0

        while position < compressed_end:
            end = min(position + self.chunk_bytes - 1, compressed_end - 1)
            compressed = self._range_get(position, end)
            position = end + 1
            buffer += decompressor.decompress(compressed)
            lines = buffer.split(b"\n")
            buffer = lines.pop()
            for line in lines:
                if line.endswith(b"\r"):
                    line = line[:-1]
                if not line:
                    continue
                yield line
                yielded += 1
                if max_rows is not None and yielded >= max_rows + 1:
                    return

        buffer += decompressor.flush()
        for line in buffer.splitlines():
            if line:
                yield line


class FamilyReservoir:
    def __init__(self, capacity_per_family: int, seed: int) -> None:
        self.capacity = capacity_per_family
        self.rng = random.Random(seed)
        self.seen = Counter()
        self.rows: dict[int, list[bytes]] = {index: [] for index in range(7)}

    def add(self, family: int, row: bytes) -> None:
        self.seen[family] += 1
        reservoir = self.rows[family]
        if len(reservoir) < self.capacity:
            reservoir.append(row)
            return
        replacement = self.rng.randrange(self.seen[family])
        if replacement < self.capacity:
            reservoir[replacement] = row

    def finalize(self, target_rows: int) -> list[bytes]:
        benign_target = target_rows // 2
        selected: list[bytes] = []
        benign = self.rows[0][:]
        self.rng.shuffle(benign)
        selected.extend(benign[:benign_target])

        attack_families = [family for family in range(1, 7) if self.rows[family]]
        attack_target = target_rows - len(selected)
        if not attack_families:
            raise RuntimeError("No attack rows were observed in the selected scan window")
        per_family = max(1, attack_target // len(attack_families))
        leftovers: list[bytes] = []
        for family in attack_families:
            rows = self.rows[family][:]
            self.rng.shuffle(rows)
            selected.extend(rows[:per_family])
            leftovers.extend(rows[per_family:])
        self.rng.shuffle(leftovers)
        selected.extend(leftovers[: max(0, target_rows - len(selected))])

        if len(selected) < target_rows:
            benign_leftovers = benign[benign_target:]
            selected.extend(benign_leftovers[: target_rows - len(selected)])
        self.rng.shuffle(selected)
        return selected[:target_rows]


def _ip_scope(value: str) -> int:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return 0
    if address.is_loopback:
        return 1
    if address.is_link_local:
        return 2
    if address.is_multicast:
        return 3
    if address.is_private:
        return 4
    if address.is_reserved:
        return 5
    if address.is_global:
        return 6
    return 7


def _same_subnet_24(source: str, destination: str) -> int:
    try:
        src = ipaddress.ip_address(source)
        dst = ipaddress.ip_address(destination)
        if src.version != 4 or dst.version != 4:
            return 0
        return int(int(src) >> 8 == int(dst) >> 8)
    except ValueError:
        return 0


def encode_rows(rows: list[bytes], header: list[str]) -> dict[str, np.ndarray]:
    column_index = {name: index for index, name in enumerate(header)}
    missing = [column for column in RAW_COLUMNS if column not in column_index]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    numeric = np.zeros((len(rows), len(NUMERIC_COLUMNS)), dtype=np.float32)
    numeric_missing = np.zeros_like(numeric, dtype=np.bool_)
    categorical = np.zeros(
        (len(rows), len(CATEGORICAL_COLUMNS)), dtype=np.int64
    )
    labels = np.zeros(len(rows), dtype=np.int64)
    families = np.zeros(len(rows), dtype=np.int64)
    timestamps = np.zeros(len(rows), dtype=np.int64)
    attacks = np.empty(len(rows), dtype="<U40")

    for row_number, raw in enumerate(rows):
        values = raw.decode("utf-8", errors="replace").split(",")
        if len(values) != len(header):
            raise ValueError(
                f"Malformed CSV row {row_number}: {len(values)} != {len(header)}"
            )
        for feature_index, name in enumerate(NUMERIC_COLUMNS):
            value = values[column_index[name]]
            try:
                parsed = float(value)
                if not math.isfinite(parsed):
                    raise ValueError
                numeric[row_number, feature_index] = math.copysign(
                    math.log1p(abs(parsed)), parsed
                )
            except (ValueError, OverflowError):
                numeric_missing[row_number, feature_index] = True

        source_ip = values[column_index["IPV4_SRC_ADDR"]]
        destination_ip = values[column_index["IPV4_DST_ADDR"]]
        source_scope = _ip_scope(source_ip)
        destination_scope = _ip_scope(destination_ip)
        derived = {
            "SRC_SCOPE": source_scope,
            "DST_SCOPE": destination_scope,
            "SAME_SUBNET_24": _same_subnet_24(source_ip, destination_ip),
            "SCOPE_PAIR": source_scope * 16 + destination_scope,
        }
        for feature_index, name in enumerate(CATEGORICAL_COLUMNS):
            if name in derived:
                categorical[row_number, feature_index] = (
                    derived[name] % CATEGORICAL_CARDINALITIES[name]
                )
            else:
                categorical[row_number, feature_index] = stable_bucket(
                    values[column_index[name]],
                    CATEGORICAL_CARDINALITIES[name],
                    name,
                )

        attack = values[column_index["Attack"]].strip()
        label_value = values[column_index["Label"]].strip().lower()
        family = attack_family(attack)
        labels[row_number] = int(
            family != 0 or label_value not in {"0", "benign", "normal"}
        )
        families[row_number] = family
        attacks[row_number] = attack
        timestamps[row_number] = int(
            float(values[column_index["FLOW_START_MILLISECONDS"]])
        )

    return {
        "numeric": numeric,
        "numeric_missing": numeric_missing,
        "categorical": categorical,
        "label": labels,
        "family": families,
        "timestamp": timestamps,
        "attack": attacks,
    }


def prepare_source(
    source: DatasetSource,
    *,
    output_dir: Path,
    rows_per_dataset: int,
    scan_mode: str,
    max_scan_rows: int | None,
    chunk_mb: int,
    seed: int,
    force: bool,
) -> dict[str, object]:
    output_path = output_dir / f"{source.name}.npz"
    manifest_path = output_dir / f"{source.name}.manifest.json"
    if output_path.exists() and manifest_path.exists() and not force:
        print(f"[skip] {source.name}: prepared subset already exists")
        return {"name": source.name, "status": "skipped"}

    print(f"[prepare] {source.name}: opening official UQ archive")
    stream = RemoteZipCSV(source, chunk_bytes=chunk_mb * 1024 * 1024)
    reservoir = FamilyReservoir(rows_per_dataset, seed)
    header: list[str] | None = None
    scanned_rows = 0
    row_limit = max_scan_rows if scan_mode == "prefix" else None

    for line in stream.iter_lines(max_rows=row_limit):
        if header is None:
            header = line.decode("utf-8-sig").split(",")
            continue
        values = line.rsplit(b",", 1)
        if len(values) != 2:
            continue
        family = attack_family(values[-1].decode("utf-8", errors="replace"))
        reservoir.add(family, line)
        scanned_rows += 1
        if scanned_rows % 1_000_000 == 0:
            print(
                f"[prepare] {source.name}: scanned {scanned_rows:,} rows, "
                f"downloaded {stream.bytes_downloaded / 1e6:.1f} MB"
            )

    if header is None:
        raise RuntimeError(f"No CSV header received for {source.name}")
    selected = reservoir.finalize(rows_per_dataset)
    arrays = encode_rows(selected, header)
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(output_path)

    selected_counts = Counter(arrays["family"].tolist())
    manifest = {
        "dataset": source.name,
        "source_uuid": source.uuid,
        "citation_url": source.citation_url,
        "archive_bytes": stream.total_archive_bytes,
        "compressed_csv_bytes": stream.entry.compressed_size if stream.entry else None,
        "uncompressed_csv_bytes": (
            stream.entry.uncompressed_size if stream.entry else None
        ),
        "bytes_downloaded": stream.bytes_downloaded,
        "scan_mode": scan_mode,
        "rows_scanned": scanned_rows,
        "rows_selected": len(selected),
        "official_rows": source.official_rows,
        "subset_percent_of_official": round(
            100.0 * len(selected) / source.official_rows, 6
        ),
        "observed_family_counts": {
            FAMILY_NAMES[index]: reservoir.seen[index] for index in range(7)
        },
        "selected_family_counts": {
            FAMILY_NAMES[index]: selected_counts[index] for index in range(7)
        },
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "categorical_cardinalities": CATEGORICAL_CARDINALITIES,
        "privacy_policy": (
            "Raw IP addresses and absolute timestamps are excluded from model inputs. "
            "IPs are reduced to scope and same-/24 indicators."
        ),
        "seed": seed,
    }
    dump_json(manifest, manifest_path)
    print(
        f"[done] {source.name}: selected {len(selected):,} real rows "
        f"({manifest['subset_percent_of_official']}% of official row count)"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare small, real subsets of official NetFlow-v3 datasets"
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data_config = config["data"]
    output_dir = Path(data_config["processed_dir"]).expanduser().resolve()
    source_names = data_config["sources"]
    unknown = sorted(set(source_names) - set(SOURCES))
    if unknown:
        raise ValueError(f"Unknown data sources: {unknown}")
    scan_mode = data_config.get("scan_mode", "full")
    if scan_mode not in {"full", "prefix"}:
        raise ValueError("data.scan_mode must be 'full' or 'prefix'")

    manifests = []
    for source_index, source_name in enumerate(source_names):
        manifests.append(
            prepare_source(
                SOURCES[source_name],
                output_dir=output_dir,
                rows_per_dataset=int(data_config["rows_per_dataset"]),
                scan_mode=scan_mode,
                max_scan_rows=(
                    int(data_config["max_scan_rows"])
                    if data_config.get("max_scan_rows") is not None
                    else None
                ),
                chunk_mb=int(data_config.get("range_chunk_mb", 4)),
                seed=int(config["seed"]) + source_index * 1009,
                force=args.force,
            )
        )
    dump_json(
        {"config": str(config["_config_path"]), "datasets": manifests},
        output_dir / "preparation_summary.json",
    )


if __name__ == "__main__":
    main()
