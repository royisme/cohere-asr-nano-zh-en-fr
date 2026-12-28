#!/usr/bin/env python3
"""Same-engine Apple Silicon MLX runner for P0 & P1 public benchmarks.

Runs three models sequentially under ninehills/cohere-asr-mlx:
  - stock_nano_q8    : CohereLabs/cohere-transcribe-2.0-nano (q8)
  - ft_nano_q8       : this release (q8); directory set by $FT_MODEL_DIR
  - cohere_2b_q8_q6  : CohereLabs/cohere-transcribe-2.0 (q8-q6)

Suites:
  - modes      : nyralabs_disfluency_test in both verbatim and clean modes (language='en')
  - short_lid  : <4s utterances from fleurs14(zh/en/fr) + ascend(all) + synth_zh_fr(short_lt4s)
                 comparing language=None (auto) vs explicit language
  - ascend     : CAiRE/ASCEND full test (language=None, verbatim)
  - aishell1   : AISHELL-1 full test (20 speakers, 7,176 clips; language=None, verbatim)
  - fleurs14   : FLEURS 14 Cohere languages full test (9,911 clips; language=None, verbatim)
  - synth_zh_fr: controlled synthetic ZH+FR public test (200 clips; language=None, verbatim)

Resumable per (model, suite, task_key) via append-only JSONL output.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import time
from typing import Any

import mlx.core as mx
from cohere_asr_opt import CohereTranscribeEngine

ROOT = pathlib.Path(os.environ.get("NANO_FT_ROOT", pathlib.Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "eval_datasets"
OUT_DIR = ROOT / "eval_results" / "mlx_preds"

MODELS: dict[str, tuple[str, str]] = {
    "stock_nano_q8": (
        os.path.expanduser("~/.cache/cohere-asr/models/CohereLabs--cohere-transcribe-2.0-nano"),
        "q8",
    ),
    "ft_nano_q8": (
        os.path.expanduser(os.environ.get("FT_MODEL_DIR", "./cohere-asr-nano-zh-en-fr")),
        "q8",
    ),
    "cohere_2b_q8_q6": (
        os.path.expanduser("~/.cache/cohere-asr/models/CohereLabs--cohere-transcribe-2.0"),
        "q8-q6",
    ),
}


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def build_jobs(suite: str) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    if suite == "modes":
        recs = load_jsonl(DATA_DIR / "nyralabs_disfluency_test" / "manifest.jsonl")
        for r in recs:
            for mode in ("verbatim", "clean"):
                jobs.append({
                    "key": f"{r['id']}__{mode}",
                    "id": r["id"],
                    "audio_path": r["audio_path"],
                    "duration_s": r["duration_s"],
                    "language": "en",
                    "transcript_mode": mode,
                })
    elif suite == "short_lid":
        # 1) FLEURS zh/en/fr <4.0s (auto vs explicit)
        for code in ("zh", "en", "fr"):
            recs = load_jsonl(DATA_DIR / "fleurs_14_test" / f"manifest_{code}.jsonl")
            short = [r for r in recs if r["duration_s"] < 4.0]
            for r in short:
                for tag, lang_arg in (("auto", None), ("explicit", code)):
                    jobs.append({
                        "key": f"{r['id']}__{tag}",
                        "id": r["id"],
                        "subset": f"fleurs_{code}",
                        "audio_path": r["audio_path"],
                        "duration_s": r["duration_s"],
                        "language": lang_arg,
                        "true_lang": code,
                        "transcript_mode": "verbatim",
                    })
        # 2) ASCEND test <4.0s (mixed: auto only; zh/en: auto vs explicit)
        asc = load_jsonl(DATA_DIR / "ascend_test" / "manifest.jsonl")
        for r in asc:
            if r["duration_s"] >= 4.0:
                continue
            l = r["lang"]
            pairs: list[tuple[str, str | None]] = [("auto", None)]
            if l in ("zh", "en"):
                pairs.append(("explicit", l))
            for tag, lang_arg in pairs:
                jobs.append({
                    "key": f"{r['id']}__{tag}",
                    "id": r["id"],
                    "subset": f"ascend_{l}",
                    "audio_path": r["audio_path"],
                    "duration_s": r["duration_s"],
                    "language": lang_arg,
                    "true_lang": l,
                    "transcript_mode": "verbatim",
                })
        # 3) Word-boundary-aligned <4s FR, native <3.8s AISHELL ZH, and <4s ZH<->FR CS
        sfr = load_jsonl(DATA_DIR / "short_fr_zhfr_test" / "manifest.jsonl")
        for r in sfr:
            sub = r["subset"]
            l = r["lang"]
            pairs_s: list[tuple[str, str | None]] = [("auto", None)]
            if l in ("zh", "fr"):
                pairs_s.append(("explicit", l))
            for tag, lang_arg in pairs_s:
                jobs.append({
                    "key": f"{r['id']}__{tag}",
                    "id": r["id"],
                    "subset": sub,
                    "audio_path": r["audio_path"],
                    "duration_s": r["duration_s"],
                    "language": lang_arg,
                    "true_lang": l,
                    "transcript_mode": "verbatim",
                })
    elif suite == "ascend":
        for r in load_jsonl(DATA_DIR / "ascend_test" / "manifest.jsonl"):
            jobs.append({
                "key": r["id"],
                "id": r["id"],
                "audio_path": r["audio_path"],
                "duration_s": r["duration_s"],
                "language": None,
                "transcript_mode": "verbatim",
            })
    elif suite == "aishell1":
        for r in load_jsonl(DATA_DIR / "aishell1_test" / "manifest.jsonl"):
            jobs.append({
                "key": r["id"],
                "id": r["id"],
                "audio_path": r["audio_path"],
                "duration_s": r["duration_s"],
                "language": None,
                "transcript_mode": "verbatim",
            })
    elif suite == "fleurs14":
        for r in load_jsonl(DATA_DIR / "fleurs_14_test" / "manifest.jsonl"):
            jobs.append({
                "key": r["id"],
                "id": r["id"],
                "audio_path": r["audio_path"],
                "duration_s": r["duration_s"],
                "language": None,
                "transcript_mode": "verbatim",
            })
    elif suite == "synth_zh_fr":
        for r in load_jsonl(DATA_DIR / "synth_zh_fr_public_test" / "manifest.jsonl"):
            jobs.append({
                "key": r["id"],
                "id": r["id"],
                "audio_path": r["audio_path"],
                "duration_s": r["duration_s"],
                "language": None,
                "transcript_mode": "verbatim",
            })
    else:
        raise ValueError(f"Unknown suite: {suite}")
    return jobs


def run_model_suites(model_name: str, suites: list[str]) -> None:
    preset, quant = MODELS[model_name]
    # Check if anything remains to run before loading model
    pending_by_suite: dict[str, tuple[pathlib.Path, list[dict[str, Any]]]] = {}
    for s in suites:
        jobs = build_jobs(s)
        out_path = OUT_DIR / model_name / f"{s}.jsonl"
        done_keys = {r["key"] for r in load_jsonl(out_path)}
        todo = [j for j in jobs if j["key"] not in done_keys]
        if todo:
            pending_by_suite[s] = (out_path, todo)
        else:
            print(f"[{model_name}/{s}] already complete ({len(jobs)} items)", flush=True)

    if not pending_by_suite:
        return

    t0 = time.perf_counter()
    print(f"\n=== Loading {model_name} ({preset}, quant={quant}) ===", flush=True)
    engine = CohereTranscribeEngine(preset=preset, quant_mode=quant)
    print(f"Loaded {model_name} in {time.perf_counter() - t0:.2f}s", flush=True)

    for s, (out_path, todo) in pending_by_suite.items():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        st = time.perf_counter()
        audio_acc = 0.0
        print(f"[{model_name}/{s}] running {len(todo)} jobs...", flush=True)
        with out_path.open("a", encoding="utf-8") as f:
            for idx, job in enumerate(todo, 1):
                jt0 = time.perf_counter()
                res, dur = engine.transcribe_file(
                    job["audio_path"],
                    language=job["language"],
                    transcript_mode=job["transcript_mode"],
                )
                elapsed = time.perf_counter() - jt0
                audio_acc += float(dur)
                rec = {
                    "key": job["key"],
                    "id": job["id"],
                    "language": job["language"],
                    "transcript_mode": job["transcript_mode"],
                    "duration_s": round(float(dur), 4),
                    "elapsed_s": round(elapsed, 4),
                    "text": res.text,
                }
                if "subset" in job:
                    rec["subset"] = job["subset"]
                if "true_lang" in job:
                    rec["true_lang"] = job["true_lang"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if idx % 200 == 0 or idx == len(todo):
                    f.flush()
                    wall = time.perf_counter() - st
                    rtfx = audio_acc / max(wall, 1e-6)
                    print(
                        f"  [{model_name}/{s}] {idx}/{len(todo)} ({100*idx/len(todo):.1f}%) | "
                        f"audio={audio_acc/60:.1f}m wall={wall:.1f}s rtfx={rtfx:.1f}x",
                        flush=True,
                    )

    del engine
    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
    )
    ap.add_argument(
        "--suites",
        nargs="+",
        choices=["modes", "short_lid", "ascend", "aishell1", "fleurs14", "synth_zh_fr"],
        default=["modes", "short_lid", "ascend", "aishell1", "fleurs14", "synth_zh_fr"],
    )
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for m in args.models:
        run_model_suites(m, args.suites)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())