# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment checks for the HY4 BF16-boundary CANN Prolog build.

Recording hashes does not build the kernel or qualify its accuracy. Only run
the CLI after rebuilding and packaging the supplied CANN source patch.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

CONTRACT = "hy4-mxfp8-bf16-pre-rmsnorm-v1"
MANIFEST_NAME = "hy4_prolog_bf16.json"
CONFIG_PATH = Path("op_impl/ai_core/tbe/kernel/config/ascend950/ops_transformer/mla_prolog_v3.json")
BINARY_DIR = Path("op_impl/ai_core/tbe/kernel/ascend950/ops_transformer/mla_prolog_v3")
SOURCE_PATCH_SHA256 = "66fbabb718514b2446e6f1abfa491ad643cad764defdbcaac2f3a2f429f00487"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _artifacts(root):
    config = json.loads((root / CONFIG_PATH).read_text())
    matches = []
    for entry in config["binList"]:
        types = {item["name"]: item["dtype"] for item in entry["inputs"]}
        if (
            types.get("token_x") == "float8_e4m3fn"
            and types.get("dequant_scale_x") == "float8_e8m0"
            and types.get("kv_cache") == "bfloat16"
        ):
            matches.append(entry)
    if len(matches) != 1:
        raise ValueError("Expected one MXFP8/BF16 MlaPrologV3 dispatch entry")
    name = Path(matches[0]["binInfo"]["jsonFilePath"]).name
    metadata = BINARY_DIR / name
    binary = metadata.with_suffix(".o")
    return (CONFIG_PATH, metadata, binary)


def verify_bf16_prolog_kernel():
    """Check the highest-priority custom package providing the operator."""
    for item in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if not item:
            continue
        root = Path(item).resolve()
        if not (root / CONFIG_PATH).is_file():
            continue
        try:
            manifest = json.loads((root / MANIFEST_NAME).read_text())
            if manifest.get("contract") != CONTRACT or manifest.get("source_patch_sha256") != SOURCE_PATCH_SHA256:
                raise ValueError("BF16 projection-boundary contract mismatch")
            artifacts = _artifacts(root)
            if set(manifest["artifacts"]) != {path.as_posix() for path in artifacts}:
                raise ValueError("Incomplete kernel/dispatch artifact manifest")
            for path in artifacts:
                resolved = (root / path).resolve()
                if not resolved.is_relative_to(root):
                    raise ValueError("Kernel artifact must be inside the custom OPP package")
                if _sha256(resolved) != manifest["artifacts"][path.as_posix()]:
                    raise ValueError(f"Kernel artifact hash mismatch: {path}")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"HY4 BF16 fused Prolog custom package is invalid: {root}: {exc}") from exc
        return
    raise RuntimeError(
        "HY4 BF16 fused Prolog requires the rebuilt BF16-boundary CANN custom OPP package "
        "and hy4_prolog_bf16.json in ASCEND_CUSTOM_OPP_PATH. "
        "The stock FP32-intermediate kernel is not accepted. "
        "See docs/source/developer_guide/hy4_decode_fusions.md."
    )


def record_manifest(root, source_header):
    """Record a rebuilt package; the deployer must first compile the patch."""
    root = Path(root).resolve()
    source = Path(source_header).read_text()
    if (
        "xBf16Local = xFp32Local[cnt]" not in source
        or "Cast(xBf16Local, xFp32Local, RoundMode::CAST_RINT, cnt)" not in source
        or "Cast(xFp32Local, xBf16Local, RoundMode::CAST_NONE, cnt)" not in source
    ):
        raise ValueError("Source header does not contain the BF16 pre-RMSNorm boundary patch")
    artifacts = _artifacts(root)
    manifest = {
        "contract": CONTRACT,
        "source_patch_sha256": SOURCE_PATCH_SHA256,
        "artifacts": {path.as_posix(): _sha256(root / path) for path in artifacts},
    }
    (root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opp-root", required=True)
    parser.add_argument("--source-header", required=True)
    args = parser.parse_args()
    record_manifest(args.opp_root, args.source_header)
