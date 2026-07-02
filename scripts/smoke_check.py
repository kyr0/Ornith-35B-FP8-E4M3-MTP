#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path


def safetensors_keys(path: Path) -> list[str]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise RuntimeError(f"{path} is too small to be safetensors")
        (header_len,) = struct.unpack("<Q", raw_len)
        header = f.read(header_len)
    data = json.loads(header)
    return sorted(k for k in data if k != "__metadata__")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-check the grafted MTP checkpoint layout.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mtp-file", required=True)
    args = parser.parse_args()

    index_path = args.out_dir / "model.safetensors.index.json"
    config_path = args.out_dir / "config.json"
    mtp_path = args.out_dir / args.mtp_file

    if not index_path.exists():
        raise SystemExit(f"missing index: {index_path}")
    if not config_path.exists():
        raise SystemExit(f"missing config: {config_path}")
    if not mtp_path.exists():
        raise SystemExit(f"missing MTP file: {mtp_path}")

    idx = json.loads(index_path.read_text())
    weight_map = idx["weight_map"]
    mtp_index_keys = sorted(
        k for k, v in weight_map.items()
        if k.startswith("mtp.") and v == args.mtp_file
    )

    mtp_file_keys = [k for k in safetensors_keys(mtp_path) if k.startswith("mtp.")]

    print(f"indexed mtp keys: {len(mtp_index_keys)}")
    print(f"sidecar mtp keys: {len(mtp_file_keys)}")

    if not mtp_index_keys:
        raise SystemExit("no mtp keys indexed")
    if len(mtp_index_keys) != len(mtp_file_keys):
        raise SystemExit("indexed mtp key count does not match sidecar mtp key count")

    cfg = json.loads(config_path.read_text())
    print("num_nextn_predict_layers:", cfg.get("num_nextn_predict_layers"))

    quant_config = cfg.get("quantization_config", {})
    for field in ("ignore", "ignored_modules", "modules_to_not_convert"):
        value = quant_config.get(field)
        if isinstance(value, list):
            mtp_ignored = [x for x in value if isinstance(x, str) and x.startswith("mtp.")]
            print(f"quantization_config.{field}: {len(value)} entries; mtp={len(mtp_ignored)}")

    info_path = args.out_dir / "GRAFT_INFO.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        print("mtp_quantized_fp8_detected:", info.get("mtp_quantized_fp8_detected"))
        print("mtp_linear_ignore_count:", info.get("mtp_linear_ignore_count"))


if __name__ == "__main__":
    main()
