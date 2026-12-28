#!/usr/bin/env python3
"""Colab GPU batched BF16 evaluator for Cohere Transcribe 2.0 Nano (Stock vs FT vs 2B).

Runs under transformers>=5.27.1 on CUDA (L4/A100/G4) with length-bucketed batching.
Supports:
  - fleurs14    : google/fleurs 14 Cohere languages full test (9,911 clips, auto LID, verbatim)
  - aishell1    : shenyunhang/AISHELL-1 full test (20 speakers, 7,176 clips, auto LID, verbatim)
  - ascend      : CAiRE/ASCEND full test (1,315 clips, auto LID, verbatim)
  - short_lid   : <4s utterances from ascend + uploaded short_fr_zhfr_test (auto vs explicit)
  - synth_zh_fr : uploaded controlled synthetic ZH+FR public test (100 clips, auto LID, verbatim)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import pathlib
import tarfile
import time
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

SR = 16000
STOCK_NANO_ID = "CohereLabs/cohere-transcribe-2.0-nano"
STOCK_NANO_REV = "d99838e261282b5198596c33d7a106ca66230ff0"
COHERE_2B_ID = "CohereLabs/cohere-transcribe-2.0"

FLEURS_14 = [
    ("ar", "ar_eg"),
    ("de", "de_de"),
    ("el", "el_gr"),
    ("en", "en_us"),
    ("es", "es_419"),
    ("fr", "fr_fr"),
    ("it", "it_it"),
    ("ja", "ja_jp"),
    ("ko", "ko_kr"),
    ("nl", "nl_nl"),
    ("pl", "pl_pl"),
    ("pt", "pt_br"),
    ("vi", "vi_vn"),
    ("zh", "cmn_hans_cn"),
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def reconstruct_ft_model(work_dir: pathlib.Path, expected_sha256: str) -> pathlib.Path:
    ft_dir = work_dir / "ft_nano_model"
    st_path = ft_dir / "model.safetensors"
    if st_path.exists() and (not expected_sha256 or sha256_file(st_path) == expected_sha256):
        print(f"[ft_model] verified existing {st_path}", flush=True)
        return ft_dir

    print("[ft_model] Downloading stock Nano base snapshot...", flush=True)
    stock_dir = pathlib.Path(
        snapshot_download(
            repo_id=STOCK_NANO_ID,
            revision=STOCK_NANO_REV,
            ignore_patterns=["tests/*", "assets/*", "fp8_scales.safetensors"],
        )
    )
    ft_dir.mkdir(parents=True, exist_ok=True)
    import shutil
    for item in stock_dir.iterdir():
        if item.name == "model.safetensors":
            continue
        dst = ft_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)

    # Reassemble delta chunks
    delta_path = work_dir / "ft_delta.safetensors"
    if not delta_path.exists():
        parts = sorted((work_dir / "delta_parts").glob("part_*"))
        assert parts, "No delta parts found!"
        with delta_path.open("wb") as out_f:
            for p in parts:
                out_f.write(p.read_bytes())

    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(stock_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
    n_over = 0
    with safe_open(str(delta_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)
            n_over += 1
    save_file(tensors, str(st_path), metadata={"format": "pt"})
    # Verify tensor content matches expected tensor-digest or file sha256
    print(f"[ft_model] Reconstructed {len(tensors)} tensors ({n_over} updated) -> {st_path}", flush=True)
    if expected_sha256:
        # Check deterministic tensor hash (save_file key order is sorted, sha256 may match or we check tensor digest)
        h = hashlib.sha256()
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                t = f.get_tensor(k).contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                h.update(k.encode("utf-8"))
                h.update(t)
        got = h.hexdigest()
        assert got == expected_sha256, f"FT tensor digest mismatch! got={got} expected={expected_sha256}"
        print(f"[ft_model] Tensor digest 100% bit-exact verified: {got[:16]}...", flush=True)
    return ft_dir


def decode_audio_entry(audio_obj: dict[str, Any]) -> tuple[np.ndarray, float]:
    raw_bytes = audio_obj.get("bytes")
    path = audio_obj.get("path")
    if raw_bytes is not None:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    elif path and os.path.exists(path):
        wav, sr = sf.read(path, dtype="float32")
    else:
        raise RuntimeError(f"Bad audio entry: {list(audio_obj.keys())}")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    wav = np.asarray(wav, dtype=np.float32)
    return wav, float(len(wav) / SR)


def load_wav_file(path: str) -> tuple[np.ndarray, float]:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    wav = np.asarray(wav, dtype=np.float32)
    return wav, float(len(wav) / SR)


def prepare_all_suites(work_dir: pathlib.Path, suites: list[str]) -> dict[str, list[dict[str, Any]]]:
    data_root = work_dir / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    suite_jobs: dict[str, list[dict[str, Any]]] = {}

    # Unpack uploaded short_fr_zhfr and synth_zh_fr bundles if present
    for bundle in ("short_fr_zhfr_test.tar.gz", "synth_zh_fr_public_test.tar.gz"):
        bp = work_dir / bundle
        if bp.exists():
            with tarfile.open(bp, "r:gz") as tf:
                tf.extractall(data_root)

    ascend_cache: list[dict[str, Any]] = []
    if "ascend" in suites or "short_lid" in suites:
        print("[data] Loading CAiRE/ASCEND test...", flush=True)
        ds = load_dataset("CAiRE/ASCEND", "main", split="test").cast_column("audio", Audio(decode=False))
        asc_dir = data_root / "ascend_audio"
        asc_dir.mkdir(parents=True, exist_ok=True)
        for i, row in enumerate(ds):
            ap = asc_dir / f"{i:05d}.flac"
            if not ap.exists():
                wav, dur = decode_audio_entry(row["audio"])
                sf.write(str(ap), wav, SR, format="FLAC", subtype="PCM_16")
            else:
                dur = float(sf.info(str(ap)).duration)
            ascend_cache.append({
                "id": str(row.get("id") or f"ascend_{i:05d}"),
                "audio_path": str(ap),
                "duration_s": round(dur, 4),
                "lang": str(row.get("language") or "mixed"),
            })
        print(f"  ascend test ready: {len(ascend_cache)} clips", flush=True)

    if "ascend" in suites:
        suite_jobs["ascend"] = [
            {"key": r["id"], "id": r["id"], "audio_path": r["audio_path"], "duration_s": r["duration_s"], "language": None, "transcript_mode": "verbatim"}
            for r in ascend_cache
        ]

    if "fleurs14" in suites:
        print("[data] Downloading google/fleurs 14 languages (test-only parquet)...", flush=True)
        patterns = [f"parquet-data/{cfg}/test-*.parquet" for _, cfg in FLEURS_14]
        pq_root = pathlib.Path(
            snapshot_download(repo_id="google/fleurs", repo_type="dataset", allow_patterns=patterns)
        )
        f_dir = data_root / "fleurs_audio"
        jobs: list[dict[str, Any]] = []
        for code, cfg in FLEURS_14:
            pq_files = sorted((pq_root / "parquet-data" / cfg).glob("test-*.parquet"))
            ds = load_dataset("parquet", data_files=[str(p) for p in pq_files], split="train").cast_column("audio", Audio(decode=False))
            cdir = f_dir / code
            cdir.mkdir(parents=True, exist_ok=True)
            for i, row in enumerate(ds):
                ap = cdir / f"{i:04d}.flac"
                if not ap.exists():
                    wav, dur = decode_audio_entry(row["audio"])
                    sf.write(str(ap), wav, SR, format="FLAC", subtype="PCM_16")
                else:
                    dur = float(sf.info(str(ap)).duration)
                rid = f"fleurs_{code}_{row.get('id', i)}_{i:04d}"
                jobs.append({
                    "key": rid,
                    "id": rid,
                    "audio_path": str(ap),
                    "duration_s": round(dur, 4),
                    "language": None,
                    "true_lang": code,
                    "transcript_mode": "verbatim",
                })
        suite_jobs["fleurs14"] = jobs
        print(f"  fleurs14 ready: {len(jobs)} clips", flush=True)

    if "aishell1" in suites:
        aishell_parts = sorted((work_dir / "aishell_parts").glob("part_*")) if (work_dir / "aishell_parts").exists() else []
        if aishell_parts:
            print(f"[data] Reassembling uploaded AISHELL-1 FLAC tar ({len(aishell_parts)} parts)...", flush=True)
            tar_p = work_dir / "aishell1_test_flac.tar"
            if not tar_p.exists():
                with tar_p.open("wb") as out_f:
                    for p in aishell_parts:
                        out_f.write(p.read_bytes())
            with tarfile.open(tar_p, "r") as tf:
                tf.extractall(data_root)
            m_path = data_root / "aishell1_test_flac" / "manifest.jsonl"
            jobs = []
            for line in m_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ap = data_root / "aishell1_test_flac" / "audio" / f"{r['id']}.flac"
                jobs.append({
                    "key": r["id"],
                    "id": r["id"],
                    "audio_path": str(ap),
                    "duration_s": r["duration_s"],
                    "language": None,
                    "true_lang": "zh",
                    "transcript_mode": "verbatim",
                })
            suite_jobs["aishell1"] = jobs
            print(f"  aishell1 ready (uploaded FLAC): {len(jobs)} clips", flush=True)
        else:
            print("[data] Downloading AISHELL-1 test split (shenyunhang/AISHELL-1)...", flush=True)
            snap = pathlib.Path(
                snapshot_download(
                    repo_id="shenyunhang/AISHELL-1",
                    repo_type="dataset",
                    allow_patterns=["data_aishell/wav/test/*", "data_aishell/transcript/aishell_transcript_v0.8.txt"],
                )
            )
            tr_path = snap / "data_aishell" / "transcript" / "aishell_transcript_v0.8.txt"
            trans = {}
            for line in tr_path.read_text(encoding="utf-8").splitlines():
                p = line.strip().split(maxsplit=1)
                if len(p) == 2:
                    trans[p[0]] = p[1]
            wavs = sorted((snap / "data_aishell" / "wav" / "test").rglob("*.wav"))
            jobs = []
            for wf in wavs:
                uid = wf.stem
                if uid not in trans:
                    continue
                dur = float(sf.info(str(wf)).duration)
                jobs.append({
                    "key": uid,
                    "id": uid,
                    "audio_path": str(wf),
                    "duration_s": round(dur, 4),
                    "language": None,
                    "true_lang": "zh",
                    "transcript_mode": "verbatim",
                })
            suite_jobs["aishell1"] = jobs
            print(f"  aishell1 ready: {len(jobs)} clips", flush=True)

    if "synth_zh_fr" in suites:
        m_path = data_root / "synth_zh_fr_public_test" / "manifest.jsonl"
        jobs = []
        if m_path.exists():
            for line in m_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ap = data_root / "synth_zh_fr_public_test" / "audio" / pathlib.Path(r["audio_path"]).name
                jobs.append({
                    "key": r["id"],
                    "id": r["id"],
                    "audio_path": str(ap),
                    "duration_s": r["duration_s"],
                    "language": None,
                    "transcript_mode": "verbatim",
                })
        suite_jobs["synth_zh_fr"] = jobs
        print(f"  synth_zh_fr ready: {len(jobs)} clips", flush=True)

    if "short_lid" in suites:
        jobs = []
        # 1) ASCEND <4s
        for r in ascend_cache:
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
        # 2) Uploaded short_fr_zhfr_test (short_fr, short_zh_fr_cs, plus aishell short_zh_aishell mapped to local aishell1)
        ai_by_id = {j["id"]: j["audio_path"] for j in suite_jobs.get("aishell1", [])}
        m_path = data_root / "short_fr_zhfr_test" / "manifest.jsonl"
        if m_path.exists():
            for line in m_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                sub = r["subset"]
                l = r["lang"]
                if sub == "short_zh_aishell":
                    ap_str = ai_by_id.get(r["src_id"])
                    if not ap_str:
                        continue
                else:
                    ap_str = str(data_root / "short_fr_zhfr_test" / "audio" / pathlib.Path(r["audio_path"]).name)
                pairs_s: list[tuple[str, str | None]] = [("auto", None)]
                if l in ("zh", "fr"):
                    pairs_s.append(("explicit", l))
                for tag, lang_arg in pairs_s:
                    jobs.append({
                        "key": f"{r['id']}__{tag}",
                        "id": r["id"],
                        "subset": sub,
                        "audio_path": ap_str,
                        "duration_s": r["duration_s"],
                        "language": lang_arg,
                        "true_lang": l,
                        "transcript_mode": "verbatim",
                    })
        suite_jobs["short_lid"] = jobs
        print(f"  short_lid ready: {len(jobs)} jobs", flush=True)

    return suite_jobs


def run_batched_suite(
    model,
    processor,
    jobs: list[dict[str, Any]],
    out_path: pathlib.Path,
    batch_size: int,
    model_name: str,
    suite: str,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_keys.add(json.loads(line)["key"])
    todo = [j for j in jobs if j["key"] not in done_keys]
    if not todo:
        print(f"[{model_name}/{suite}] already complete ({len(jobs)})", flush=True)
        return

    # Sort by (language, transcript_mode, duration_s) for tight length bucketing
    todo.sort(key=lambda j: (str(j["language"]), j["transcript_mode"], float(j["duration_s"])))
    st = time.perf_counter()
    audio_acc = 0.0
    done_now = 0
    print(f"[{model_name}/{suite}] running {len(todo)} jobs (bs={batch_size})...", flush=True)

    with out_path.open("a", encoding="utf-8") as f:
        i = 0
        while i < len(todo):
            # Dynamic batch size for longer clips to avoid OOM
            max_dur = float(todo[i]["duration_s"])
            cur_bs = batch_size if max_dur <= 15.0 else max(4, batch_size // 2)
            # Keep same (language, transcript_mode) inside a batch
            b_jobs = [todo[i]]
            lang0 = todo[i]["language"]
            mode0 = todo[i]["transcript_mode"]
            i += 1
            while i < len(todo) and len(b_jobs) < cur_bs and todo[i]["language"] == lang0 and todo[i]["transcript_mode"] == mode0:
                if float(todo[i]["duration_s"]) > 20.0 and len(b_jobs) >= max(4, batch_size // 2):
                    break
                b_jobs.append(todo[i])
                i += 1

            wavs = []
            durs = []
            for j in b_jobs:
                w, d = load_wav_file(j["audio_path"])
                wavs.append(w)
                durs.append(d)

            t0 = time.perf_counter()
            inputs = processor.apply_transcription_request(
                wavs,
                language=lang0,
                transcript_mode=mode0,
            ).to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                out_ids = model.generate(**inputs, do_sample=False, max_new_tokens=512)
            texts = processor.decode(
                out_ids,
                skip_special_tokens=True,
                audio_chunk_index=inputs["audio_chunk_index"],
            )
            if isinstance(texts, str):
                texts = [texts]
            dt = time.perf_counter() - t0
            per_item_dt = dt / max(len(b_jobs), 1)

            for j, d, txt in zip(b_jobs, durs, texts):
                audio_acc += d
                rec = {
                    "key": j["key"],
                    "id": j["id"],
                    "language": j["language"],
                    "transcript_mode": j["transcript_mode"],
                    "duration_s": round(d, 4),
                    "elapsed_s": round(per_item_dt, 4),
                    "text": txt,
                }
                if "subset" in j:
                    rec["subset"] = j["subset"]
                if "true_lang" in j:
                    rec["true_lang"] = j["true_lang"]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            done_now += len(b_jobs)
            if done_now % (batch_size * 15) < len(b_jobs) or i >= len(todo):
                f.flush()
                wall = time.perf_counter() - st
                rtfx = audio_acc / max(wall, 1e-6)
                print(
                    f"  [{model_name}/{suite}] {done_now}/{len(todo)} ({100*done_now/len(todo):.1f}%) | "
                    f"audio={audio_acc/60:.1f}m wall={wall:.1f}s rtfx={rtfx:.1f}x",
                    flush=True,
                )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/content/cohere_eval")
    ap.add_argument("--expected-ft-digest", default="")
    ap.add_argument("--suites", nargs="+", default=["fleurs14", "aishell1", "ascend", "short_lid", "synth_zh_fr"])
    ap.add_argument("--models", nargs="+", default=["stock_nano_bf16", "ft_nano_bf16", "cohere_2b_bf16"])
    ap.add_argument("--nano-bs", type=int, default=32)
    ap.add_argument("--two-b-bs", type=int, default=16)
    args = ap.parse_args()

    work_dir = pathlib.Path(args.work_dir)
    out_root = work_dir / "preds"
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"CUDA available={torch.cuda.is_available()}, device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)
    ft_dir = reconstruct_ft_model(work_dir, args.expected_ft_digest) if "ft_nano_bf16" in args.models else work_dir / "ft_nano_model"
    suite_jobs = prepare_all_suites(work_dir, args.suites)

    model_specs: dict[str, tuple[str, str | None, int]] = {
        "stock_nano_bf16": (STOCK_NANO_ID, STOCK_NANO_REV, args.nano_bs),
        "ft_nano_bf16": (str(ft_dir), None, args.nano_bs),
        "cohere_2b_bf16": (COHERE_2B_ID, None, args.two_b_bs),
    }

    for mname in args.models:
        mpath, mrev, bs = model_specs[mname]
        print(f"\n=== Loading {mname} ({mpath}) ===", flush=True)
        t0 = time.perf_counter()
        kw: dict[str, Any] = {}
        if mrev is not None:
            kw["revision"] = mrev
        processor = AutoProcessor.from_pretrained(mpath, **kw)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(mpath, dtype=torch.bfloat16, **kw).to("cuda")
        model.eval()
        print(f"Loaded {mname} in {time.perf_counter()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

        for suite in args.suites:
            jobs = suite_jobs.get(suite, [])
            if not jobs:
                continue
            run_batched_suite(model, processor, jobs, out_root / mname / f"{suite}.jsonl", bs, mname, suite)

        (out_root / f"DONE_{mname}.ok").write_text("ok\n")
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    (work_dir / "ALL_DONE.ok").write_text("ok\n")
    print("\nALL_COLAB_EVAL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())