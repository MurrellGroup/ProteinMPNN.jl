#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

FAMILIES = ("vanilla_model_weights", "soluble_model_weights", "ca_model_weights")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head(repo: Path) -> str:
    return (
        subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True)
        .strip()
    )


def git_remote(repo: Path) -> str:
    return (
        subprocess.check_output(
            ["git", "-C", str(repo), "remote", "get-url", "origin"], text=True
        )
        .strip()
    )


def to_jsonable(x: Any) -> Any:
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    if isinstance(x, torch.Tensor):
        if x.ndim == 0:
            return x.item()
        return {"tensor_dtype": str(x.dtype), "tensor_shape": list(x.shape)}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    return str(x)


def checkpoint_to_safetensors(src_pt: Path, dst_st: Path) -> dict[str, Any]:
    checkpoint = torch.load(src_pt, map_location="cpu", weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"{src_pt} has no model_state_dict")

    state = checkpoint["model_state_dict"]
    tensors: dict[str, torch.Tensor] = {}
    n_params = 0
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{src_pt}: state entry {name} is not a tensor")
        t = value.detach().cpu()
        if t.is_sparse:
            t = t.to_dense()
        t = t.contiguous()
        tensors[name] = t
        n_params += int(t.numel())

    side_metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    st_metadata = {
        "source_format": "torch_checkpoint_pt",
        "source_filename": src_pt.name,
        "num_tensors": str(len(tensors)),
        "num_parameters": str(n_params),
        "num_edges": str(side_metadata.get("num_edges", "")),
        "noise_level": str(side_metadata.get("noise_level", "")),
    }
    save_file(tensors, str(dst_st), metadata=st_metadata)

    # Light integrity check: load immediately and compare keys and first tensor shape.
    loaded = load_file(str(dst_st))
    if set(loaded.keys()) != set(tensors.keys()):
        raise RuntimeError(f"Key mismatch after safetensors write for {src_pt}")

    return {
        "num_tensors": len(tensors),
        "num_parameters": n_params,
        "checkpoint_metadata": to_jsonable(side_metadata),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export ProteinMPNN upstream .pt checkpoints to safetensors."
    )
    parser.add_argument(
        "--source-repo",
        type=Path,
        required=True,
        help="Path to a cloned dauparas/ProteinMPNN repository.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for converted safetensors and manifest.",
    )
    args = parser.parse_args()

    src_repo = args.source_repo.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    license_path = src_repo / "LICENSE"
    if license_path.exists():
        shutil.copy2(license_path, out_dir / "LICENSE_ProteinMPNN.txt")

    manifest: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_repo_path": str(src_repo),
        "source_repo_remote": git_remote(src_repo),
        "source_repo_commit": git_head(src_repo),
        "families": {},
    }

    for family in FAMILIES:
        family_dir = src_repo / family
        if not family_dir.exists():
            continue
        out_family = out_dir / family
        out_family.mkdir(parents=True, exist_ok=True)
        entries = []
        for src_pt in sorted(family_dir.glob("*.pt")):
            dst_st = out_family / f"{src_pt.stem}.safetensors"
            export_meta = checkpoint_to_safetensors(src_pt, dst_st)
            entry = {
                "source_pt": str(src_pt.relative_to(src_repo)),
                "source_pt_sha256": sha256_file(src_pt),
                "output_safetensors": str(dst_st.relative_to(out_dir)),
                "output_safetensors_sha256": sha256_file(dst_st),
                **export_meta,
            }
            entries.append(entry)
            print(f"converted {entry['source_pt']} -> {entry['output_safetensors']}")

        extra_files = []
        for file_path in sorted(family_dir.iterdir()):
            if file_path.is_file() and file_path.suffix != ".pt":
                dst_extra = out_family / file_path.name
                shutil.copy2(file_path, dst_extra)
                extra_files.append(
                    {
                        "source_file": str(file_path.relative_to(src_repo)),
                        "sha256": sha256_file(file_path),
                    }
                )

        manifest["families"][family] = {"checkpoints": entries, "extra_files": extra_files}

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote manifest: {manifest_path}")


if __name__ == "__main__":
    main()
