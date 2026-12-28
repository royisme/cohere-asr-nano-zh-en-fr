#!/usr/bin/env python3
"""FP32 linear weight blending for matched-trajectory Cohere Transcribe Nano BF16 checkpoints.

Strictly preserves frozen BatchNorm running statistics and original 939-key safetensors layout.
"""
from __future__ import annotations

import argparse
import pathlib
import shutil

import mlx.core as mx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True, help="First BF16 checkpoint directory (e.g. ./run_ce/checkpoints/nano-ft-ce-diag-s0150)")
    ap.add_argument("--ckpt-b", required=True, help="Second BF16 checkpoint directory (e.g. ./run_kd/checkpoints/nano-ft-kd-s0150)")
    ap.add_argument("--alpha", type=float, default=0.5, help="Weight for ckpt-a (ckpt-b gets 1 - alpha)")
    ap.add_argument("--out-dir", required=True, help="Unique output directory name (avoids MLX q8 cache collision)")
    args = ap.parse_args()

    assert 0.0 <= args.alpha <= 1.0
    dir_a, dir_b, out_dir = pathlib.Path(args.ckpt_a), pathlib.Path(args.ckpt_b), pathlib.Path(args.out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    for fn in dir_a.iterdir():
        if fn.name == "model.safetensors":
            continue
        if fn.is_file():
            shutil.copy2(fn, out_dir / fn.name)
        elif fn.is_dir():
            shutil.copytree(fn, out_dir / fn.name, dirs_exist_ok=True)

    wa = mx.load(str(dir_a / "model.safetensors"))
    wb = mx.load(str(dir_b / "model.safetensors"))
    assert set(wa.keys()) == set(wb.keys()), "Checkpoint key mismatch!"

    merged = {}
    for k in sorted(wa.keys()):
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
            assert mx.array_equal(wa[k], wb[k]).item(), f"BatchNorm stats diverged on {k}"
            merged[k] = wa[k]
        else:
            acc = args.alpha * wa[k].astype(mx.float32) + (1.0 - args.alpha) * wb[k].astype(mx.float32)
            merged[k] = acc.astype(wa[k].dtype)

    mx.eval(merged)
    mx.save_safetensors(str(out_dir / "model.safetensors"), merged)
    print(f"Blended {len(merged)} tensors (alpha={args.alpha:.2f}) -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
