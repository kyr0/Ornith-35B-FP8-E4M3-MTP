#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import struct
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n")


def read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise RuntimeError(f"{path} is too small to be safetensors")
        (header_len,) = struct.unpack("<Q", raw_len)
        header = f.read(header_len)
    return json.loads(header)


def patch_mtp_fields(config_dict: dict[str, Any], num_nextn_predict_layers: int) -> None:
    config_dict["num_nextn_predict_layers"] = int(
        config_dict.get("num_nextn_predict_layers", num_nextn_predict_layers)
        or num_nextn_predict_layers
    )
    config_dict.setdefault("mtp_loss_scaling_factor", 0.1)


def merge_unique(existing: list[Any], additions: list[str]) -> list[Any]:
    out = list(existing)
    seen = set(out)
    for item in additions:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def remove_mtp_entries(values: list[Any]) -> list[Any]:
    return [
        item for item in values
        if not (isinstance(item, str) and item.startswith("mtp."))
    ]


def patch_metadata(
    *,
    out_dir: Path,
    mtp_file: str,
    donor_repo: str,
    target_repo: str,
    allow_existing_mtp: bool,
) -> None:
    index_path = out_dir / "model.safetensors.index.json"
    config_path = out_dir / "config.json"
    mtp_path = out_dir / mtp_file

    if not index_path.exists():
        raise SystemExit(f"missing index: {index_path}")
    if not config_path.exists():
        raise SystemExit(f"missing config: {config_path}")
    if not mtp_path.exists():
        raise SystemExit(f"missing mtp sidecar: {mtp_path}")

    header = read_safetensors_header(mtp_path)
    tensor_meta = {k: v for k, v in header.items() if k != "__metadata__"}

    mtp_keys = sorted(k for k in tensor_meta if k.startswith("mtp."))
    if not mtp_keys:
        raise SystemExit(f"{mtp_path} contains no mtp.* tensors")

    non_mtp_keys = sorted(k for k in tensor_meta if not k.startswith("mtp."))
    if non_mtp_keys:
        print(
            f"warning: {len(non_mtp_keys)} non-mtp tensors found in {mtp_file}; "
            "index will only add mtp.* keys"
        )

    layer_ids: set[int] = set()
    for key in mtp_keys:
        match = re.match(r"^mtp\.layers\.(\d+)\.", key)
        if match:
            layer_ids.add(int(match.group(1)))

    num_nextn_predict_layers = max(layer_ids) + 1 if layer_ids else 1

    has_mtp_fp8_scales = any(
        key.endswith("_scale_inv") or key.endswith("_weight_scale_inv")
        for key in mtp_keys
    )

    # BF16/unquantized MTP sidecar: ignore its Linear modules in the FP8 config.
    # FP8 MTP sidecar: do not ignore; vLLM must instantiate scale_inv params.
    ignore_modules: list[str] = []
    if not has_mtp_fp8_scales:
        for key in mtp_keys:
            meta = tensor_meta[key]
            shape = meta.get("shape")
            if key.endswith(".weight") and isinstance(shape, list) and len(shape) == 2:
                ignore_modules.append(key[: -len(".weight")])
        ignore_modules = sorted(set(ignore_modules))

    idx = read_json(index_path)
    weight_map = idx.setdefault("weight_map", {})

    existing_mtp = sorted(k for k in weight_map if k.startswith("mtp."))
    if existing_mtp and not allow_existing_mtp:
        raise SystemExit(
            f"target index already contains {len(existing_mtp)} mtp.* keys; "
            "use a clean target trunk or pass --allow-existing-mtp"
        )

    for key in mtp_keys:
        weight_map[key] = mtp_file

    metadata = idx.setdefault("metadata", {})
    if isinstance(metadata.get("total_size"), int) and not existing_mtp:
        metadata["total_size"] += os.path.getsize(mtp_path)

    metadata["mtp_source_repo"] = donor_repo
    metadata["mtp_file"] = mtp_file
    metadata["mtp_tensor_count"] = len(mtp_keys)
    metadata["mtp_quantized_fp8_detected"] = has_mtp_fp8_scales
    metadata["mtp_linear_ignore_count"] = len(ignore_modules)

    write_json(index_path, idx)

    cfg = read_json(config_path)

    patch_mtp_fields(cfg, num_nextn_predict_layers)
    if isinstance(cfg.get("text_config"), dict):
        patch_mtp_fields(cfg["text_config"], num_nextn_predict_layers)

    quant_config = cfg.get("quantization_config")
    if isinstance(quant_config, dict):
        if ignore_modules:
            found_list = False
            for field in ("ignore", "ignored_modules", "modules_to_not_convert"):
                if isinstance(quant_config.get(field), list):
                    found_list = True
                    quant_config[field] = merge_unique(
                        quant_config[field],
                        ignore_modules,
                    )
            if not found_list:
                quant_config["ignore"] = ignore_modules
        else:
            for field in ("ignore", "ignored_modules", "modules_to_not_convert"):
                if isinstance(quant_config.get(field), list):
                    quant_config[field] = remove_mtp_entries(quant_config[field])

    if isinstance(cfg.get("modules_to_not_convert"), list):
        if ignore_modules:
            cfg["modules_to_not_convert"] = merge_unique(
                cfg["modules_to_not_convert"],
                ignore_modules,
            )
        else:
            cfg["modules_to_not_convert"] = remove_mtp_entries(
                cfg["modules_to_not_convert"]
            )

    write_json(config_path, cfg)

    info = {
        "target_repo": target_repo,
        "donor_repo": donor_repo,
        "mtp_file": mtp_file,
        "mtp_tensor_count": len(mtp_keys),
        "mtp_quantized_fp8_detected": has_mtp_fp8_scales,
        "mtp_linear_ignore_count": len(ignore_modules),
        "num_nextn_predict_layers": num_nextn_predict_layers,
        "note": (
            "MTP tensors are sidecar-mapped through model.safetensors.index.json; "
            "trunk shards are unchanged."
        ),
    }
    write_json(out_dir / "GRAFT_INFO.json", info)

    readme = f"""# Ornith-1.0-35B-FP8-MTP

FP8 trunk with adjacent MTP sidecar.

Target trunk: `{target_repo}`

MTP donor: `{donor_repo}`

Sidecar: `{mtp_file}`

Build result:

- added `{len(mtp_keys)}` `mtp.*` tensors to `model.safetensors.index.json`
- detected MTP FP8 scale tensors: `{has_mtp_fp8_scales}`
- marked `{len(ignore_modules)}` MTP Linear modules as unquantized/ignored
- set `num_nextn_predict_layers={num_nextn_predict_layers}`
- left original target safetensors shards unchanged

## Serving

```bash
vllm serve ./Ornith-1.0-35B-FP8-MTP \\
  --served-model-name ornith-35b-fp8-mtp \\
  --trust-remote-code \\
  --reasoning-parser qwen3 \\
  --enable-auto-tool-choice \\
  --tool-call-parser qwen3_xml \\
  --speculative-config '{{"method":"mtp","num_speculative_tokens":2}}'
```
"""
    (out_dir / "README.md").write_text(readme)

    print(
        "OK:",
        f"{len(mtp_keys)} mtp tensors,",
        f"fp8_scales={has_mtp_fp8_scales},",
        f"{len(ignore_modules)} ignored Linear modules,",
        f"num_nextn_predict_layers={num_nextn_predict_layers}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch an HF safetensors checkpoint layout with an adjacent MTP sidecar."
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mtp-file", required=True)
    parser.add_argument("--donor-repo", required=True)
    parser.add_argument("--target-repo", required=True)
    parser.add_argument(
        "--allow-existing-mtp",
        action="store_true",
        help="Overwrite existing mtp.* weight_map entries instead of failing.",
    )
    args = parser.parse_args()

    patch_metadata(
        out_dir=args.out_dir,
        mtp_file=args.mtp_file,
        donor_repo=args.donor_repo,
        target_repo=args.target_repo,
        allow_existing_mtp=args.allow_existing_mtp,
    )


if __name__ == "__main__":
    main()
