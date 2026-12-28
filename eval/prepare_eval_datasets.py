#!/usr/bin/env python3
"""Prepare public benchmark manifests and 16 kHz mono audio for Cohere Nano P0/P1 evaluation.

Datasets prepared under cohere-nano-ft/eval_datasets/:
1. nyralabs_disfluency_test  (249 clips, speaker + verbatim_transcript + intended_transcript)
2. ascend_test               (1,315 clips, original_speaker_id + language: zh/en/mixed)
3. aishell1_test             (20 speakers, 7,176 clips, ~10.0h, from shenyunhang/AISHELL-1)
4. fleurs_14_test            (14 Cohere languages, 9,911 clips, ~32.7h, google/fleurs)
5. synth_zh_fr_public_test   (200 deterministic ZH+FR spliced clips from AISHELL-1 test + FLEURS fr_fr test;
                              100 regular 6-15s + 100 short <4s for short-LID CS testing)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import random
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download

ROOT = pathlib.Path(os.environ.get("NANO_FT_ROOT", pathlib.Path(__file__).resolve().parent.parent)) / "eval_datasets"
SR = 16000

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


def decode_audio_entry(audio_obj: dict[str, Any]) -> tuple[np.ndarray, float]:
    raw_bytes = audio_obj.get("bytes")
    path = audio_obj.get("path")
    if raw_bytes is not None:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    elif path and os.path.exists(path):
        wav, sr = sf.read(path, dtype="float32")
    else:
        raise RuntimeError(f"Unable to decode audio entry: keys={list(audio_obj.keys())}")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
    wav = np.asarray(wav, dtype=np.float32)
    return wav, float(len(wav) / SR)


def save_flac(wav: np.ndarray, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, SR, format="FLAC", subtype="PCM_16")


def write_jsonl(records: list[dict[str, Any]], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def prep_nyralabs() -> None:
    out_dir = ROOT / "nyralabs_disfluency_test"
    manifest = out_dir / "manifest.jsonl"
    if manifest.exists():
        print(f"[skip] {manifest} exists", flush=True)
        return
    print("Preparing nyralabs/disfluency_speech_english (test)...", flush=True)
    ds = load_dataset("nyralabs/disfluency_speech_english", split="test")
    ds = ds.cast_column("audio", Audio(decode=False))
    records: list[dict[str, Any]] = []
    for i, row in enumerate(ds):
        wav, dur = decode_audio_entry(row["audio"])
        rid = str(row.get("id") or f"nyra_{i:04d}")
        ap = out_dir / "audio" / f"{i:04d}.flac"
        save_flac(wav, ap)
        records.append({
            "id": rid,
            "audio_path": str(ap),
            "duration_s": round(dur, 4),
            "lang": "en",
            "speaker_id": str(row.get("speaker") or ""),
            "verbatim_text": str(row.get("verbatim_transcript") or "").strip(),
            "intended_text": str(row.get("intended_transcript") or "").strip(),
            "text": str(row.get("verbatim_transcript") or "").strip(),
        })
    write_jsonl(records, manifest)
    spks = {r["speaker_id"] for r in records if r["speaker_id"]}
    print(f"  nyralabs_disfluency_test: {len(records)} clips, {len(spks)} speakers, {sum(r['duration_s'] for r in records)/60:.1f} min", flush=True)


def prep_ascend() -> None:
    out_dir = ROOT / "ascend_test"
    manifest = out_dir / "manifest.jsonl"
    if manifest.exists():
        print(f"[skip] {manifest} exists", flush=True)
        return
    print("Preparing CAiRE/ASCEND (test + train speaker overlap check)...", flush=True)
    ds_tr = load_dataset("CAiRE/ASCEND", "main", split="train").cast_column("audio", Audio(decode=False))
    train_spks = {str(x) for x in ds_tr["original_speaker_id"]}
    ds_te = load_dataset("CAiRE/ASCEND", "main", split="test").cast_column("audio", Audio(decode=False))
    records: list[dict[str, Any]] = []
    for i, row in enumerate(ds_te):
        wav, dur = decode_audio_entry(row["audio"])
        rid = str(row.get("id") or f"ascend_{i:05d}")
        ap = out_dir / "audio" / f"{i:05d}.flac"
        save_flac(wav, ap)
        records.append({
            "id": rid,
            "audio_path": str(ap),
            "duration_s": round(dur, 4),
            "lang": str(row.get("language") or "mixed"),
            "speaker_id": str(row.get("original_speaker_id") or ""),
            "text": str(row.get("transcription") or "").strip(),
        })
    write_jsonl(records, manifest)
    test_spks = {r["speaker_id"] for r in records if r["speaker_id"]}
    overlap = train_spks & test_spks
    meta = {
        "total_clips": len(records),
        "test_speakers": len(test_spks),
        "train_test_speaker_overlap": sorted(overlap),
        "lang_counts": {k: sum(1 for r in records if r["lang"] == k) for k in sorted({r["lang"] for r in records})},
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"  ascend_test: {meta}", flush=True)


def prep_fleurs14() -> None:
    out_dir = ROOT / "fleurs_14_test"
    manifest = out_dir / "manifest.jsonl"
    if manifest.exists():
        print(f"[skip] {manifest} exists", flush=True)
        return
    print("Preparing google/fleurs 14 languages (test-only parquet)...", flush=True)
    missing_cfgs = [cfg for code, cfg in FLEURS_14 if not (out_dir / f"manifest_{code}.jsonl").exists()]
    pq_root: pathlib.Path | None = None
    if missing_cfgs:
        patterns = [f"parquet-data/{cfg}/test-*.parquet" for cfg in missing_cfgs]
        pq_root = pathlib.Path(
            snapshot_download(
                repo_id="google/fleurs",
                repo_type="dataset",
                allow_patterns=patterns,
                local_dir=str(out_dir / "raw_parquet"),
            )
        )
    all_records: list[dict[str, Any]] = []
    per_lang_counts: dict[str, dict[str, Any]] = {}
    for code, cfg in FLEURS_14:
        lang_manifest = out_dir / f"manifest_{code}.jsonl"
        if lang_manifest.exists():
            recs = [json.loads(line) for line in lang_manifest.read_text().splitlines() if line.strip()]
            all_records.extend(recs)
            per_lang_counts[code] = {"n": len(recs), "min": round(sum(r["duration_s"] for r in recs) / 60.0, 2)}
            print(f"  [cached] fleurs {code} ({cfg}): {len(recs)} clips", flush=True)
            continue
        assert pq_root is not None
        pq_files = sorted((pq_root / "parquet-data" / cfg).glob("test-*.parquet"))
        assert pq_files, f"No test parquet found for {cfg}"
        print(f"  decoding google/fleurs {cfg} ({code}, {len(pq_files)} parquet)...", flush=True)
        ds = load_dataset("parquet", data_files=[str(p) for p in pq_files], split="train")
        ds = ds.cast_column("audio", Audio(decode=False))
        recs: list[dict[str, Any]] = []
        for i, row in enumerate(ds):
            wav, dur = decode_audio_entry(row["audio"])
            ap = out_dir / "audio" / code / f"{i:04d}.flac"
            save_flac(wav, ap)
            recs.append({
                "id": f"fleurs_{code}_{row.get('id', i)}_{i:04d}",
                "audio_path": str(ap),
                "duration_s": round(dur, 4),
                "lang": code,
                "fleurs_cfg": cfg,
                "speaker_id": "",  # FLEURS has no speaker_id
                "gender": int(row.get("gender", -1)),
                "text": str(row.get("raw_transcription") or row.get("transcription") or "").strip(),
                "norm_text": str(row.get("transcription") or "").strip(),
            })
        write_jsonl(recs, lang_manifest)
        all_records.extend(recs)
        per_lang_counts[code] = {"n": len(recs), "min": round(sum(r["duration_s"] for r in recs) / 60.0, 2)}
        print(f"  done fleurs {code}: {len(recs)} clips, {per_lang_counts[code]['min']} min", flush=True)
    write_jsonl(all_records, manifest)
    (out_dir / "meta.json").write_text(json.dumps({"total": len(all_records), "per_lang": per_lang_counts}, indent=2))
    print(f"  fleurs_14_test total: {len(all_records)} clips", flush=True)


def prep_aishell1() -> None:
    out_dir = ROOT / "aishell1_test"
    manifest = out_dir / "manifest.jsonl"
    if manifest.exists():
        print(f"[skip] {manifest} exists", flush=True)
        return
    print("Downloading AISHELL-1 test split from shenyunhang/AISHELL-1...", flush=True)
    snap_dir = pathlib.Path(
        snapshot_download(
            repo_id="shenyunhang/AISHELL-1",
            repo_type="dataset",
            allow_patterns=["data_aishell/wav/test/*", "data_aishell/transcript/aishell_transcript_v0.8.txt"],
            local_dir=str(out_dir / "raw"),
        )
    )
    tr_path = snap_dir / "data_aishell" / "transcript" / "aishell_transcript_v0.8.txt"
    trans: dict[str, str] = {}
    for line in tr_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            trans[parts[0]] = "".join(parts[1].split())

    wav_root = snap_dir / "data_aishell" / "wav" / "test"
    wav_files = sorted(wav_root.rglob("*.wav"))
    records: list[dict[str, Any]] = []
    missing = 0
    for wf in wav_files:
        utt_id = wf.stem
        txt = trans.get(utt_id)
        if not txt:
            missing += 1
            continue
        spk = wf.parent.name
        info = sf.info(str(wf))
        records.append({
            "id": utt_id,
            "audio_path": str(wf),
            "duration_s": round(float(info.duration), 4),
            "lang": "zh",
            "speaker_id": spk,
            "text": txt,
        })
    write_jsonl(records, manifest)
    spks = sorted({r["speaker_id"] for r in records})
    meta = {
        "total_clips": len(records),
        "missing_transcripts": missing,
        "num_speakers": len(spks),
        "speakers": spks,
        "total_hours": round(sum(r["duration_s"] for r in records) / 3600.0, 3),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"  aishell1_test: {meta}", flush=True)


def prep_synth_zh_fr() -> None:
    out_dir = ROOT / "synth_zh_fr_public_test"
    manifest = out_dir / "manifest.jsonl"
    if manifest.exists():
        print(f"[skip] {manifest} exists", flush=True)
        return
    ai_m = ROOT / "aishell1_test" / "manifest.jsonl"
    fr_m = ROOT / "fleurs_14_test" / "manifest_fr.jsonl"
    if not ai_m.exists() or not fr_m.exists():
        print("[warn] Need aishell1_test and fleurs_14_test/manifest_fr.jsonl first", flush=True)
        return
    print("Building deterministic controlled synthetic ZH+FR test set (seed=42)...", flush=True)
    ai_recs = [json.loads(l) for l in ai_m.read_text().splitlines() if l.strip()]
    fr_recs = [json.loads(l) for l in fr_m.read_text().splitlines() if l.strip()]
    rng = random.Random(42)

    def load_rms_norm(path: str, target_rms: float = 0.06) -> np.ndarray:
        w, sr = sf.read(path, dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != SR:
            w = librosa.resample(w, orig_sr=sr, target_sr=SR)
        rms = float(np.sqrt(np.mean(w * w) + 1e-12))
        if rms > 1e-4:
            w = np.clip(w * (target_rms / rms), -0.95, 0.95)
        return w.astype(np.float32)

    records: list[dict[str, Any]] = []
    # Part 1: 100 regular ZH+FR splices (6-16s), half ZH->FR, half FR->ZH
    ai_reg = [r for r in ai_recs if 2.5 <= r["duration_s"] <= 7.0]
    fr_reg = [r for r in fr_recs if 2.5 <= r["duration_s"] <= 8.0]
    rng.shuffle(ai_reg)
    rng.shuffle(fr_reg)
    for i in range(100):
        ra = ai_reg[i % len(ai_reg)]
        rf = fr_reg[i % len(fr_reg)]
        wa, wf = load_rms_norm(ra["audio_path"]), load_rms_norm(rf["audio_path"])
        gap = np.zeros(int(0.25 * SR), dtype=np.float32)
        if i % 2 == 0:
            wav = np.concatenate([wa, gap, wf])
            txt = f"{ra['text']} {rf['text']}"
            order = "zh_fr"
        else:
            wav = np.concatenate([wf, gap, wa])
            txt = f"{rf['text']} {ra['text']}"
            order = "fr_zh"
        ap = out_dir / "audio" / f"reg_{i:03d}.flac"
        save_flac(wav, ap)
        records.append({
            "id": f"synth_reg_{i:03d}",
            "subset": "regular",
            "order": order,
            "audio_path": str(ap),
            "duration_s": round(float(len(wav) / SR), 4),
            "lang": "mixed_zh_fr",
            "speaker_id": ra["speaker_id"],
            "src_zh_id": ra["id"],
            "src_fr_id": rf["id"],
            "text": txt,
        })

    # Part 2: 100 short (<4.0s) ZH+FR splices for short-audio auto-LID stress test
    ai_short = [r for r in ai_recs if 0.8 <= r["duration_s"] <= 2.3]
    fr_short = [r for r in fr_recs if 0.8 <= r["duration_s"] <= 2.5]
    rng.shuffle(ai_short)
    rng.shuffle(fr_short)
    s_idx = 0
    for ra in ai_short:
        if s_idx >= 100:
            break
        for rf in fr_short:
            if ra["duration_s"] + rf["duration_s"] + 0.15 <= 3.9:
                wa, wf = load_rms_norm(ra["audio_path"]), load_rms_norm(rf["audio_path"])
                gap = np.zeros(int(0.15 * SR), dtype=np.float32)
                if s_idx % 2 == 0:
                    wav = np.concatenate([wa, gap, wf])
                    txt = f"{ra['text']} {rf['text']}"
                    order = "zh_fr"
                else:
                    wav = np.concatenate([wf, gap, wa])
                    txt = f"{rf['text']} {ra['text']}"
                    order = "fr_zh"
                ap = out_dir / "audio" / f"short_{s_idx:03d}.flac"
                save_flac(wav, ap)
                records.append({
                    "id": f"synth_short_{s_idx:03d}",
                    "subset": "short_lt4s",
                    "order": order,
                    "audio_path": str(ap),
                    "duration_s": round(float(len(wav) / SR), 4),
                    "lang": "mixed_zh_fr",
                    "speaker_id": ra["speaker_id"],
                    "src_zh_id": ra["id"],
                    "src_fr_id": rf["id"],
                    "text": txt,
                })
                fr_short.remove(rf)
                s_idx += 1
                break
    write_jsonl(records, manifest)
    print(f"  synth_zh_fr_public_test: {len(records)} clips (short_lt4s={s_idx})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        nargs="+",
        choices=["nyralabs", "ascend", "fleurs14", "aishell1", "synth_zh_fr"],
        default=["nyralabs", "ascend", "fleurs14", "aishell1", "synth_zh_fr"],
    )
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    fns = {
        "nyralabs": prep_nyralabs,
        "ascend": prep_ascend,
        "fleurs14": prep_fleurs14,
        "aishell1": prep_aishell1,
        "synth_zh_fr": prep_synth_zh_fr,
    }
    for name in args.only:
        fns[name]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())