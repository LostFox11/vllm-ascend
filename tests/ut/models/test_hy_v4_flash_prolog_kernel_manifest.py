# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from vllm_ascend.models.hy_v4_flash import prolog_kernel_manifest as kernel


def make_package(root):
    config = root / kernel.CONFIG_PATH
    config.parent.mkdir(parents=True)
    entry = {
        "inputs": [
            {"name": "token_x", "dtype": "float8_e4m3fn"},
            {"name": "dequant_scale_x", "dtype": "float8_e8m0"},
            {"name": "kv_cache", "dtype": "bfloat16"},
        ],
        "binInfo": {"jsonFilePath": "ascend950/mla_prolog_v3/test.json"},
    }
    config.write_text(json.dumps({"binList": [entry]}))
    binary_dir = root / kernel.BINARY_DIR
    binary_dir.mkdir(parents=True)
    (binary_dir / "test.json").write_text("{}")
    (binary_dir / "test.o").write_bytes(b"test-only kernel artifact; not executable")
    header = root / "source.h"
    header.write_text(
        "xBf16Local = xFp32Local[cnt]\n"
        "Cast(xBf16Local, xFp32Local, RoundMode::CAST_RINT, cnt)\n"
        "Cast(xFp32Local, xBf16Local, RoundMode::CAST_NONE, cnt)\n"
    )
    kernel.record_manifest(root, header)
    return binary_dir


def test_verified_package(monkeypatch, tmp_path):
    make_package(tmp_path)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(tmp_path))
    kernel.verify_bf16_prolog_kernel()


@pytest.mark.parametrize("target", ["binary", "metadata", "dispatch", "manifest", "contract", "patch"])
def test_package_tampering_is_rejected(monkeypatch, tmp_path, target):
    directory = make_package(tmp_path)
    if target == "binary":
        (directory / "test.o").write_bytes(b"replaced binary")
    elif target == "metadata":
        (directory / "test.json").write_text('{"changed": true}')
    elif target == "dispatch":
        config = tmp_path / kernel.CONFIG_PATH
        config.write_text(config.read_text() + "\n")
    elif target == "manifest":
        (tmp_path / kernel.MANIFEST_NAME).write_text("{}")
    else:
        manifest_file = tmp_path / kernel.MANIFEST_NAME
        manifest = json.loads(manifest_file.read_text())
        manifest["contract" if target == "contract" else "source_patch_sha256"] = "wrong"
        manifest_file.write_text(json.dumps(manifest))
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="custom package is invalid"):
        kernel.verify_bf16_prolog_kernel()


def test_stock_kernel_is_not_silently_reenabled(monkeypatch):
    monkeypatch.delenv("ASCEND_CUSTOM_OPP_PATH", raising=False)
    with pytest.raises(RuntimeError, match="stock FP32-intermediate kernel is not accepted"):
        kernel.verify_bf16_prolog_kernel()


def test_first_custom_package_wins(monkeypatch, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    make_package(first)
    make_package(second)
    (first / kernel.MANIFEST_NAME).write_text("{}")
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", f"{first}{kernel.os.pathsep}{second}")
    with pytest.raises(RuntimeError, match="custom package is invalid"):
        kernel.verify_bf16_prolog_kernel()


def test_record_rejects_unpatched_header(tmp_path):
    header = tmp_path / "source.h"
    header.write_text("unpatched")
    with pytest.raises(ValueError, match="does not contain"):
        kernel.record_manifest(tmp_path, header)
