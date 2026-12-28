#!/usr/bin/env python3
"""Commercial-safe Cohere 2B -> Nano online KL + CE fine-tuning (zh / en / fr + code-switching).

Training sources are limited to permissive licenses:
- THCHS-30 train (Apache-2.0, OpenSLR SLR18; human labels protected with use_kl=False on 2B disagreement)
- Emilia-YODAS ZH/EN/FR (CC-BY-4.0; never the original Emilia, AISHELL-1, ASCEND, or french-asr-quebec-eu)
- Common Voice 22.0 zh-CN/fr train (CC0-1.0, streamed mp3 -> 16 kHz mono FLAC, simplified Mandarin filtered)
- Synthetic ZH<->FR and ZH<->EN real-speaker code-switching (same-language controls included)
- Out-of-train stock Nano high-confidence replay (use_kl=False) + silence/weak-voice edge samples
- Validation only: google/fleurs validation zh/en/fr (CC-BY-4.0), speaker-disjoint synth_zh_fr_dev, silence_dev, weak_pos_dev

Invariants:
1. Exact `tt.render_training_text` template + startup voiced/silence batch, asymmetric KL mask, N_kl=0 guard,
   and 2-microbatch gradient equivalence tests.
2. Matched-data ablation: immutable fingerprint/SHA-checked manifest, per-source RNGs, fixed step count,
   locked snapshot-path loading, post-load & post-eval full RNG reset, per-step cumulative pairing_hash + pre_step_lr
   logged into eval_log.jsonl for cross-run pairing verification.
3. Strict 3-way speaker & audio-path disjointness (train / dev / out-of-train replay) and source allow-list audit.
4. Bucketed token stream measurement from actual `labels.ne(-100).sum(1)`; pure cross-lingual CS dev.
5. `labels = batch_gpu.pop("labels")`, separate window CE/KL token denominators, finite loss + nonfinite clip guard.
6. Step-0 reference score, anti-forgetting gates (`zh <= +0.3pp`, `en/fr <= +0.5pp`, `sil == 0`, `weak` intact),
   zero-step epoch guard, non-overwriting unique checkpoint directories, frozen encoder 0..18 + aux_ctc + embeddings.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import pathlib
import random
import re
import shutil
import sys
import tarfile
import time
from typing import Any

import librosa
import numpy as np
import requests
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import train_trilingual as tt  # noqa: E402

SR = tt.SR
MAX_SAMPLES = tt.MAX_SAMPLES
MODEL_ID = tt.MODEL_ID
TEACHER_ID = tt.TEACHER_ID
EOS_ID = tt.EOS_ID
RECIPE_VERSION = "1.0-apache-safe"

THCHS_URL = "https://www.openslr.org/resources/18/data_thchs30.tgz"
CV22_BASE = "https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/main"
CV22_TAR_COUNTS = {"zh": 1, "fr": 3}
CV22_LOCALE = {"zh": "zh-CN", "fr": "fr"}
CV22_PREFIX = {"zh": "cvzh_", "fr": "cvfr_"}

CANTONESE_CHARS = "嘅唔係咗啲喺佢冇嚟咁諗嘢"
TRADITIONAL_ONLY_CHARS = (
    "體國會學時這個說經對關點裡後發與為無當動實樣從現讓應覺還機開問長間頭話電車東馬魚鳥風龍"
    "專業產濟運達選邊醫書畫號樂氣聽見親記語認識請讀變賣買質資賽轉輕辦過進遠連適錯錄錢鍾門閃閉難"
    "雲題類飛飯養館驗黨"
)
TRAD_OR_CANTONESE_RE = re.compile(f"[{CANTONESE_CHARS}{TRADITIONAL_ONLY_CHARS}]")

FORBIDDEN_SOURCE_TOKENS = ("aishell", "ascend", "quebec", "emilia_zh", "emilia_en", "emilia_fr")
ALLOWED_SOURCE_EXACT = {
    "thchs30_train",
    "emilia_yodas_zh",
    "emilia_yodas_en",
    "emilia_yodas_fr",
    "cv22_zh_train",
    "cv22_fr_train",
}
ALLOWED_SOURCE_PREFIXES = (
    "synth_cs_",
    "silence_",
    "weak_pos_",
    "replay_",
    "fleurs_validation_",
)

TOKEN_SHARES = {
    "ZH_STD": 0.40,
    "CS_ZHFR": 0.13,
    "CS_ZHEN": 0.05,
    "CS_CTRL": 0.02,
    "EN": 0.125,
    "FR": 0.125,
    "REPLAY": 0.125,
    "EDGE": 0.025,
}


def has_trad_or_cantonese(text: str) -> bool:
    return bool(TRAD_OR_CANTONESE_RE.search(text))


def is_simplified_mandarin(text: str) -> bool:
    return bool(text.strip()) and not has_trad_or_cantonese(text)


_ZH_DIGIT_MAP = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_NUM_MEASURE = r"[个道把张人杯位次遍天年月时分秒元块万亿家条句段名题项]"


def _zh_tens_to_arabic(s: str) -> str:
    if s == "十":
        return "10"
    if "十" in s:
        parts = s.split("十")
        if len(parts) != 2:
            return s
        p0, p1 = parts
        if (p0 and p0 not in _ZH_DIGIT_MAP) or (p1 and p1 not in _ZH_DIGIT_MAP):
            return s
        tens = _ZH_DIGIT_MAP[p0] if p0 else 1
        ones = _ZH_DIGIT_MAP[p1] if p1 else 0
        return str(tens * 10 + ones)
    if len(s) == 1 and s in _ZH_DIGIT_MAP:
        return str(_ZH_DIGIT_MAP[s])
    return s


def normalize_digits_equiv(text: str) -> str:
    """Narrow, safe digit-equivalence normalizer for explicit numeric contexts (never raises KeyError)."""
    t = re.sub(r"[零〇一二两三四五六七八九]{2,4}(?=年)", lambda m: "".join(str(_ZH_DIGIT_MAP[c]) for c in m.group(0)), text)
    t = re.sub(rf"[一二两三四五六七八九]十[一二三四五六七八九]?(?={_ZH_NUM_MEASURE}|[，。！？,\.\s]|$)", lambda m: _zh_tens_to_arabic(m.group(0)), t)
    t = re.sub(rf"(?<!第)十[一二三四五六七八九](?={_ZH_NUM_MEASURE}|[，。！？,\.\s]|$)", lambda m: _zh_tens_to_arabic(m.group(0)), t)
    t = re.sub(
        rf"(?<=第)(?:[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九])(?={_ZH_NUM_MEASURE}|[，。！？,\.\s]|$)",
        lambda m: _zh_tens_to_arabic(m.group(0)),
        t,
    )
    t = re.sub(rf"(?<![一二两三四五六七八九十])[一二两三四五六七八九](?={_ZH_NUM_MEASURE})", lambda m: str(_ZH_DIGIT_MAP[m.group(0)]), t)
    return t


def compute_cer_dignorm(refs: list[str], hyps: list[str]) -> float:
    return tt.compute_cer([normalize_digits_equiv(r) for r in refs], [normalize_digits_equiv(h) for h in hyps])


def parse_thchs_trn(trn_text: str) -> str:
    for line in trn_text.splitlines():
        line = line.strip()
        if line:
            return line.replace(" ", "")
    return ""


def parse_thchs_speaker(filename: str) -> str:
    stem = pathlib.Path(filename).stem
    return f"thchs_{stem.split('_')[0]}"


def parse_cv22_tsv(tsv_text: str) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t")
    for row in reader:
        path = str(row.get("path") or "").strip()
        sentence = str(row.get("sentence") or "").strip()
        client_id = str(row.get("client_id") or "").strip()
        if not path or not sentence or not client_id:
            continue
        base = pathlib.PurePosixPath(path).name
        rows[base] = {"path": path, "sentence": sentence, "client_id": client_id}
    return rows


def _download_file(url: str, dst: pathlib.Path, timeout: int = 300) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with requests.get(url, headers={"User-Agent": "cohere-nano-ft/1.0"}, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length") or 0)
        done = 0
        last_report = time.perf_counter()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                done += len(chunk)
                if time.perf_counter() - last_report > 30.0:
                    pct = f"{done/total*100:.1f}%" if total else f"{done/1e6:.0f}MB"
                    print(f"  downloading {dst.name}: {pct}", flush=True)
                    last_report = time.perf_counter()
    tmp.replace(dst)


def load_thchs30_train(out_dir: pathlib.Path, target_hours: float, seed: int) -> list[dict[str, Any]]:
    """THCHS-30 (Apache-2.0) official train split streamed from HF parquet mirror urarik/thchs30 (human ground truth protected)."""
    from datasets import load_dataset

    audio_dir = out_dir / "audio" / "thchs30_train"
    audio_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest = audio_dir / "raw_manifest.jsonl"

    records: list[dict[str, Any]] = []
    total_sec = 0.0
    target_sec = target_hours * 3600.0
    print(f"Streaming THCHS-30 (Apache-2.0) official train from HF urarik/thchs30 (target={target_hours:.2f}h)...", flush=True)
    ds = load_dataset("urarik/thchs30", split="train", streaming=True).shuffle(seed=seed, buffer_size=512)
    for idx, row in enumerate(ds):
        if total_sec >= target_sec:
            break
        text = re.sub(r"\s+", "", str(row.get("sentence") or "").strip())
        if len(text) < 2 or not is_simplified_mandarin(text):
            continue
        aud = row.get("audio") or {}
        arr = aud.get("array")
        sr = int(aud.get("sampling_rate") or SR)
        if arr is None or len(arr) == 0:
            continue
        wav = np.asarray(arr, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if sr != SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        dur = len(wav) / SR
        if dur < 0.8 or dur > 25.0 or len(wav) > MAX_SAMPLES:
            continue
        orig_name = pathlib.PurePosixPath(str(aud.get("path") or f"thchs_{idx:05d}.wav")).name
        spk = parse_thchs_speaker(orig_name)
        stem = pathlib.PurePosixPath(orig_name).stem
        fpath = audio_dir / f"{stem}_{idx:05d}.flac"
        sf.write(str(fpath), wav, SR, format="FLAC", subtype="PCM_16")
        records.append({
            "audio_path": str(fpath),
            "text": text,
            "language": "zh",
            "source": "thchs30_train",
            "thchs_split": "train",
            "speaker": spk,
            "speaker_trusted": True,
            "duration": round(dur, 3),
            "kind": "monolingual",
            "human_trusted": True,
            "use_kl": True,
        })
        total_sec += dur
    assert total_sec / 3600.0 >= target_hours * 0.6, f"THCHS-30 collected too little: {total_sec/3600:.2f}h < {target_hours*0.6:.2f}h"
    cache_manifest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8")
    print(f"  THCHS-30 train collected: {len(records)} clips, {total_sec/3600:.2f}h, {len({r['speaker'] for r in records})} speakers", flush=True)
    return records


def load_cv22_lang(out_dir: pathlib.Path, lang: str, target_hours: float, seed: int, hf_token: str = "") -> list[dict[str, Any]]:
    """Stream Common Voice 22.0 train TSV + tar shards (CC0-1.0), keeping only TSV-listed train samples."""
    rng = random.Random(seed)
    locale = CV22_LOCALE[lang]
    prefix = CV22_PREFIX[lang]
    audio_dir = out_dir / "audio" / f"cv22_{lang}_train"
    audio_dir.mkdir(parents=True, exist_ok=True)
    cache_manifest = audio_dir / "raw_manifest.jsonl"
    headers = {"User-Agent": "cohere-nano-ft/1.0"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    print(f"Streaming Common Voice 22.0 {locale} train transcript ...", flush=True)
    tr_resp = requests.get(f"{CV22_BASE}/transcript/{locale}/train.tsv", headers=headers, timeout=60)
    tr_resp.raise_for_status()
    tsv_rows = parse_cv22_tsv(tr_resp.text)
    if lang == "zh":
        tsv_rows = {k: v for k, v in tsv_rows.items() if is_simplified_mandarin(v["sentence"])}
    print(f"  CV22 {locale}: {len(tsv_rows)} allowed train transcripts", flush=True)

    tar_names = [f"{locale}_train_{i}.tar" for i in range(CV22_TAR_COUNTS[lang])]
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    total_sec = 0.0
    target_sec = target_hours * 3600.0
    for tar_name in tar_names:
        if total_sec >= target_sec:
            break
        url = f"{CV22_BASE}/audio/{locale}/train/{tar_name}"
        print(f"  Streaming CV22 {locale}/{tar_name} (collected {total_sec/3600:.2f}/{target_hours:.2f}h)...", flush=True)
        try:
            resp = requests.get(url, headers=headers, stream=True, timeout=120)
            resp.raise_for_status()
            with tarfile.open(fileobj=resp.raw, mode="r|*") as tf:
                for member in tf:
                    if total_sec >= target_sec:
                        break
                    if not member.isfile():
                        continue
                    base = pathlib.PurePosixPath(member.name).name
                    if base in seen:
                        continue
                    row = tsv_rows.get(base)
                    if row is None:
                        continue
                    ext = pathlib.Path(base).suffix.lower()
                    if ext not in (".mp3", ".wav", ".flac", ".ogg"):
                        continue
                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    wav = tt.decode_audio_bytes(fobj.read())
                    if wav is None:
                        continue
                    dur = len(wav) / SR
                    if dur < 0.8 or dur > 25.0 or len(wav) > MAX_SAMPLES:
                        continue
                    text = row["sentence"]
                    if lang == "zh" and not is_simplified_mandarin(text):
                        continue
                    spk = f"{prefix}{row['client_id']}"
                    fpath = audio_dir / f"{lang}_{len(records):06d}.flac"
                    sf.write(str(fpath), wav, SR, format="FLAC", subtype="PCM_16")
                    records.append({
                        "audio_path": str(fpath),
                        "text": text,
                        "language": lang,
                        "source": f"cv22_{lang}_train",
                        "cv_split": "train",
                        "speaker": spk,
                        "speaker_trusted": True,
                        "duration": round(dur, 3),
                        "kind": "monolingual",
                        "human_trusted": False,
                        "use_kl": True,
                    })
                    seen.add(base)
                    total_sec += dur
        except Exception as e:
            print(f"  WARN CV22 {tar_name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
    assert total_sec / 3600.0 >= target_hours * 0.6, f"CV22 {locale} collected too little: {total_sec/3600:.2f}h < {target_hours*0.6:.2f}h"
    cache_manifest.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in records) + "\n", encoding="utf-8")
    print(f"  CV22 {locale} train collected: {len(records)} clips, {total_sec/3600:.2f}h", flush=True)
    return records


def build_synthetic_cs(
    zh_pool: list[dict[str, Any]],
    fr_pool: list[dict[str, Any]],
    out_dir: pathlib.Path,
    tag: str,
    target_hours: float,
    rng: random.Random,
    include_same_lang_ctrl: bool = True,
    pair_label: str = "zh_fr",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build controlled ZH<->other code-switching and separate same-language controls; inherit parent `use_kl`."""
    audio_dir = out_dir / "audio" / f"synth_cs_{tag}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    short_fr = [r for r in fr_pool if 0.8 <= r["duration"] <= 6.0]
    short_zh = [r for r in zh_pool if 0.8 <= r["duration"] <= 8.0]
    if not short_fr or not short_zh:
        return [], []

    cs_records: list[dict[str, Any]] = []
    ctrl_records: list[dict[str, Any]] = []
    total_sec = 0.0
    target_sec = target_hours * 3600.0
    pause_buckets = [(0.0, 0.08), (0.08, 0.15), (0.15, 0.45)]

    idx = 0
    while total_sec < target_sec and idx < 20_000:
        idx += 1
        roll = rng.random()
        if (not include_same_lang_ctrl) or roll < 0.78:
            if rng.random() < 0.58:
                pair = [rng.choice(short_zh), rng.choice(short_fr)]
                if rng.random() < 0.45:
                    pair.reverse()
                mode_kind = f"cs_{pair_label}_inter"
            else:
                pair = [rng.choice(short_zh), rng.choice(short_fr), rng.choice(short_zh)]
                mode_kind = f"cs_{pair_label}_intra"
        else:
            pool = short_zh if rng.random() < 0.5 else short_fr
            pair = [rng.choice(pool), rng.choice(pool)]
            mode_kind = "cs_same_lang_ctrl"

        if sum(p["duration"] for p in pair) > 26.5:
            continue

        target_dbfs = rng.uniform(-26.0, -20.0)
        pieces: list[np.ndarray] = []
        texts: list[str] = []
        for i, item in enumerate(pair):
            wav, _ = sf.read(item["audio_path"], dtype="float32")
            wav = tt.apply_fade(tt.rms_normalize(tt.trim_silence(wav), target_dbfs=target_dbfs), fade_ms=10.0)
            pieces.append(wav)
            t = item["text"].strip()
            if mode_kind == f"cs_{pair_label}_intra" and i < len(pair) - 1:
                t = re.sub(r"[。！？.!?]+$", "", t).strip()
            texts.append(t)
            if i < len(pair) - 1:
                lo, hi = rng.choice(pause_buckets)
                gap_n = int(SR * rng.uniform(lo, hi))
                if gap_n > 0:
                    pieces.append(np.zeros(gap_n, dtype=np.float32))

        merged = np.concatenate(pieces)
        if len(merged) > MAX_SAMPLES:
            continue
        noise_amp = 10.0 ** (rng.uniform(-58.0, -48.0) / 20.0)
        merged = np.clip(merged + np.random.default_rng(idx + 9000).normal(0.0, noise_amp, len(merged)).astype(np.float32), -0.98, 0.98)

        fpath = audio_dir / f"cs_{tag}_{idx:06d}.flac"
        sf.write(str(fpath), merged, SR, format="FLAC", subtype="PCM_16")
        dur = len(merged) / SR
        rec = {
            "audio_path": str(fpath),
            "text": " ".join(texts),
            "language": None,
            "source": f"synth_{mode_kind}_{tag}",
            "speaker": f"synth_{tag}_{idx}",
            "parent_speakers": [p["speaker"] for p in pair],
            "parent_audio_paths": [p["audio_path"] for p in pair],
            "duration": round(dur, 3),
            "kind": mode_kind,
            # Propagate human-trusted protection: only enable KL if ALL parent segments permit KL
            "use_kl": all(bool(p.get("use_kl", True)) for p in pair),
        }
        if mode_kind == "cs_same_lang_ctrl":
            ctrl_records.append(rec)
        else:
            cs_records.append(rec)
        total_sec += dur

    print(
        f"  Built synthetic ({tag}): cross_lingual={len(cs_records)} ({sum(r['duration'] for r in cs_records)/3600:.2f}h), "
        f"same_lang_ctrl={len(ctrl_records)} ({sum(r['duration'] for r in ctrl_records)/3600:.2f}h)",
        flush=True,
    )
    return cs_records, ctrl_records


def build_silence_and_weak_voice(
    voiced_pool: list[dict[str, Any]],
    out_dir: pathlib.Path,
    tag: str,
    n_silence: int,
    n_weak_pos: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build pure silence negatives (use_kl=False) and weak-voice positives inheriting parent `use_kl`."""
    audio_dir = out_dir / "audio" / f"edge_{tag}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    sil_records: list[dict[str, Any]] = []
    weak_records: list[dict[str, Any]] = []

    for i in range(n_silence):
        dur = rng.uniform(1.5, 6.0)
        n = int(SR * dur)
        if i % 3 == 0:
            wav = np.zeros(n, dtype=np.float32)
        else:
            amp = 10.0 ** (rng.uniform(-60.0, -40.0) / 20.0)
            wav = np.random.default_rng(10000 + i).normal(0.0, amp, n).astype(np.float32)
        fpath = audio_dir / f"sil_{tag}_{i:04d}.flac"
        sf.write(str(fpath), wav, SR, format="FLAC", subtype="PCM_16")
        sil_records.append({
            "audio_path": str(fpath),
            "text": "",
            "language": None,
            "source": f"silence_{tag}",
            "speaker": "silence",
            "duration": round(dur, 3),
            "kind": "silence_neg",
            "bucket": "SILENCE",
            "use_kl": False,
        })

    short_voiced = [r for r in voiced_pool if 1.0 <= r["duration"] <= 10.0 and r["text"].strip()]
    for i in range(min(n_weak_pos, len(short_voiced))):
        base = rng.choice(short_voiced)
        wav, _ = sf.read(base["audio_path"], dtype="float32")
        lead = np.zeros(int(SR * rng.uniform(0.5, 2.5)), dtype=np.float32)
        trail = np.zeros(int(SR * rng.uniform(0.3, 1.0)), dtype=np.float32)
        quiet = tt.rms_normalize(wav, target_dbfs=rng.uniform(-35.0, -28.0))
        merged = np.concatenate([lead, quiet, trail])[:MAX_SAMPLES]
        noise_amp = 10.0 ** (rng.uniform(-55.0, -44.0) / 20.0)
        merged = np.clip(merged + np.random.default_rng(20000 + i).normal(0.0, noise_amp, len(merged)).astype(np.float32), -0.98, 0.98)
        fpath = audio_dir / f"weak_{tag}_{i:04d}.flac"
        sf.write(str(fpath), merged, SR, format="FLAC", subtype="PCM_16")
        weak_records.append({
            "audio_path": str(fpath),
            "text": base["text"],
            "language": None,
            "source": f"weak_pos_{tag}",
            "speaker": base["speaker"],
            "parent_audio_path": base["audio_path"],
            "duration": round(len(merged) / SR, 3),
            "kind": "weak_voice_pos",
            "bucket": "WEAK",
            "use_kl": bool(base.get("use_kl", True)),
        })

    print(f"  Built edge ({tag}): {len(sil_records)} pure silence negs, {len(weak_records)} weak-voice positives", flush=True)
    return sil_records, weak_records


@torch.no_grad()
def teacher_filter(
    records: list[dict[str, Any]],
    device: torch.device,
    t_model: torch.nn.Module,
    t_proc: Any,
    batch_size: int = 24,
    zh_max_cer: float = 0.09,
    latin_max_wer: float = 0.15,
    mixed_max_mer: float = 0.16,
) -> list[dict[str, Any]]:
    """Cohere 2B filter with digit-equiv ZH matching, simplified-Mandarin guard, THCHS-30 human protection."""
    if not records:
        return []
    print(f"=== Running Cohere 2B filter on {len(records)} clips ===", flush=True)
    t0 = time.perf_counter()
    ordered = sorted(records, key=lambda r: float(r.get("duration", 0.0)))
    kept: list[dict[str, Any]] = []
    stats = {"total": len(ordered), "kept": 0, "kept_human_no_kl": 0, "drop_trad": 0, "drop_mismatch": 0, "drop_empty_or_trunc": 0}

    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start : start + batch_size]
        audios, prompts = [], []
        for r in chunk:
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            audios.append(wav[:MAX_SAMPLES])
            lang = r["language"] if r["kind"] == "monolingual" else None
            prompts.append(tt.render_prompt_only(t_proc, language=lang, mode="verbatim"))

        inputs = t_proc(audio=audios, text=prompts, sampling_rate=SR, padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            gen_ids = t_model.generate(**inputs, max_new_tokens=256, do_sample=False, num_beams=1)
        prompt_len = inputs["decoder_input_ids"].shape[1]
        hyps = t_proc.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)

        for r, hyp_raw, seq in zip(chunk, hyps, gen_ids[:, prompt_len:]):
            hyp = hyp_raw.strip()
            has_eos = EOS_ID in seq.tolist()
            if not hyp or not has_eos or hyp.endswith((",", "，", "、")):
                stats["drop_empty_or_trunc"] += 1
                continue
            src_text = r["text"].strip()
            lang = r.get("language")
            use_kl = True
            final_text = hyp

            if has_trad_or_cantonese(src_text) or has_trad_or_cantonese(hyp):
                stats["drop_trad"] += 1
                continue
            if lang == "zh":
                if not is_simplified_mandarin(src_text) or not is_simplified_mandarin(hyp):
                    stats["drop_trad"] += 1
                    continue
                err = compute_cer_dignorm([src_text], [hyp])
                if err > zh_max_cer:
                    stats["drop_mismatch"] += 1
                    continue
                # Human-trusted THCHS-30: preserve human ground truth and disable KL on 2B disagreement.
                if r.get("human_trusted") and err > 0.0:
                    final_text = src_text if src_text.endswith(("。", "！", "？", ".", "!", "?")) else (src_text + "。")
                    use_kl = False
                    stats["kept_human_no_kl"] += 1
            elif lang in ("en", "fr"):
                err = tt.compute_wer([src_text], [hyp])
                if err > latin_max_wer:
                    stats["drop_mismatch"] += 1
                    continue
            else:
                err = tt.compute_mixed_mer([src_text], [hyp])
                if err > mixed_max_mer:
                    stats["drop_mismatch"] += 1
                    continue

            nr = dict(r)
            nr["orig_text"] = src_text
            nr["text"] = final_text
            nr["teacher_err"] = round(err, 4)
            nr["use_kl"] = use_kl
            kept.append(nr)
            stats["kept"] += 1

        done = min(start + batch_size, len(ordered))
        if (start // batch_size + 1) % 25 == 0 or done >= len(ordered):
            print(f"  2B-filter {done}/{len(ordered)} kept={stats['kept']} ({stats['kept']/max(1,done)*100:.1f}%) elapsed={time.perf_counter()-t0:.0f}s", flush=True)

    print(f"2B filter done in {time.perf_counter()-t0:.1f}s: {stats}", flush=True)
    return kept


@torch.no_grad()
def build_stock_nano_replay(
    candidates: list[dict[str, Any]],
    device: torch.device,
    s_model: torch.nn.Module,
    s_proc: Any,
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Build out-of-train stock Nano high-confidence replay with use_kl=False for matched CE anchor."""
    if not candidates:
        return []
    print(f"=== Generating stock Nano high-confidence replay on {len(candidates)} held-out clips ===", flush=True)
    ordered = sorted(candidates, key=lambda r: float(r.get("duration", 0.0)))
    kept: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start : start + batch_size]
        audios, prompts = [], []
        for r in chunk:
            wav, _ = sf.read(r["audio_path"], dtype="float32")
            audios.append(wav[:MAX_SAMPLES])
            prompts.append(tt.render_prompt_only(s_proc, language=None, mode="verbatim"))

        inputs = s_proc(audio=audios, text=prompts, sampling_rate=SR, padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            gen_ids = s_model.generate(**inputs, max_new_tokens=256, do_sample=False, num_beams=1)
        prompt_len = inputs["decoder_input_ids"].shape[1]
        hyps = s_proc.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)

        for r, hyp_raw, seq in zip(chunk, hyps, gen_ids[:, prompt_len:]):
            hyp = hyp_raw.strip()
            if not hyp or (EOS_ID not in seq.tolist()):
                continue
            ref_2b = r["text"].strip()
            lang = r.get("language")
            if lang == "zh":
                if compute_cer_dignorm([ref_2b], [hyp]) > 0.03:
                    continue
            else:
                if tt.compute_wer([ref_2b], [hyp]) > 0.05:
                    continue
            nr = dict(r)
            nr["text"] = hyp
            nr["kind"] = "stock_replay"
            nr["bucket"] = "REPLAY"
            nr["source"] = f"replay_{r.get('source', 'unknown')}"
            nr["use_kl"] = False
            kept.append(nr)

    print(f"  Stock Nano replay built in {time.perf_counter()-t0:.1f}s: {len(kept)}/{len(ordered)} clips", flush=True)
    return kept


def estimate_tokens(records: list[dict[str, Any]], tokenizer: Any) -> int:
    return sum(len(tokenizer.encode(r["text"], add_special_tokens=False)) + 1 for r in records)


def sample_to_token_budget(
    records: list[dict[str, Any]],
    target_tokens: int,
    tokenizer: Any,
    rng: random.Random,
    max_repeat: float = 1.5,
) -> list[dict[str, Any]]:
    """Sample strictly bounded by `min(target_tokens, int(pool_total * max_repeat))` without overshoot."""
    if not records or target_tokens <= 0:
        return []
    pool = list(records)
    tok_counts = [len(tokenizer.encode(r["text"], add_special_tokens=False)) + 1 for r in pool]
    pool_total = sum(tok_counts)
    if pool_total == 0:
        return []
    capped_target = min(target_tokens, int(pool_total * max_repeat))
    out: list[dict[str, Any]] = []
    acc = 0
    full_rounds = int(max_repeat)
    frac_cap = max_repeat - full_rounds

    for _ in range(max(1, full_rounds)):
        order = list(range(len(pool)))
        rng.shuffle(order)
        for idx in order:
            t_len = tok_counts[idx]
            if acc + t_len > capped_target:
                continue
            out.append(pool[idx])
            acc += t_len
            if acc >= capped_target:
                return out

    if acc < capped_target and frac_cap > 0:
        order = list(range(len(pool)))
        rng.shuffle(order)
        max_extra = max(1, int(len(pool) * frac_cap))
        for idx in order[:max_extra]:
            t_len = tok_counts[idx]
            if acc + t_len > capped_target:
                continue
            out.append(pool[idx])
            acc += t_len
            if acc >= capped_target:
                break
    return out


def verify_byte_identical_tokenizers(student_dir: pathlib.Path, teacher_dir: pathlib.Path) -> None:
    for fn in ("tokenizer.json", "processor_config.json"):
        s_hash = hashlib.sha256((student_dir / fn).read_bytes()).hexdigest()
        t_hash = hashlib.sha256((teacher_dir / fn).read_bytes()).hexdigest()
        assert s_hash == t_hash, f"Tokenizer/processor mismatch on {fn}: student={s_hash[:12]} teacher={t_hash[:12]}"
    print("Verified byte-identical tokenizer.json and processor_config.json between Cohere 2B and Nano.", flush=True)


def configure_trainable_params(
    model: torch.nn.Module,
    enc_unfreeze_from: int = 19,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    for p in model.parameters():
        p.requires_grad = False

    tied_ptrs = set()
    for name, p in model.named_parameters():
        if "embed_tokens" in name or "proj_out" in name:
            tied_ptrs.add(p.data_ptr())

    enc_top_params: list[torch.nn.Parameter] = []
    dec_bridge_params: list[torch.nn.Parameter] = []
    trainable_names: list[str] = []

    for name, p in model.named_parameters():
        if p.data_ptr() in tied_ptrs:
            continue
        if "alignment_head" in name or "timestamp" in name or "boundary" in name or "subsampler" in name:
            continue
        if "multi_modal_projector" in name or "model.decoder." in name:
            p.requires_grad = True
            dec_bridge_params.append(p)
            trainable_names.append(name)
        elif "model.encoder.layers." in name:
            m = re.search(r"model\.encoder\.layers\.(\d+)\.", name)
            if m and enc_unfreeze_from <= int(m.group(1)) <= 23:
                p.requires_grad = True
                enc_top_params.append(p)
                trainable_names.append(name)

    assert not any("embed_tokens" in n or "proj_out" in n for n in trainable_names)
    assert any("multi_modal_projector" in n for n in trainable_names)
    print(
        f"Trainable (enc {enc_unfreeze_from}..23): dec/bridge={sum(p.numel() for p in dec_bridge_params):,}, "
        f"enc_top={sum(p.numel() for p in enc_top_params):,}",
        flush=True,
    )
    return enc_top_params, dec_bridge_params


def self_test_batch_and_kl(processor: Any) -> None:
    """Startup unit test: non-zero voiced + silence batch, asymmetric KL mask (N_kl < N_ce), N_kl=0, and 2-mb grad."""
    t_axis = np.arange(SR * 2, dtype=np.float32) / SR
    wav_voiced = (0.15 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32)
    wav_sil = np.zeros(SR * 1, dtype=np.float32)
    t_voiced = tt.render_training_text(processor, transcript="你好世界。", language="zh", mode="verbatim")
    t_sil = tt.render_training_text(processor, transcript="", language=None, mode="verbatim")
    batch_pt = processor(
        audio=[wav_voiced, wav_sil],
        text=[t_voiced, t_sil],
        sampling_rate=SR,
        padding=True,
        output_labels=True,
        return_tensors="pt",
    )
    labels = batch_pt["labels"]
    assert (labels[:, :5] == -100).all(), f"Expected labels[:, :5] == -100, got {labels[:, :6]}"
    assert int(labels[0, 5]) != -100 and int(labels[0, 5]) != EOS_ID, f"Bad voiced labels[5]: {labels[0, :10]}"
    assert EOS_ID in labels[0].tolist(), "Missing EOS in voiced labels"
    assert int(labels[1, 5]) == EOS_ID, f"Expected silence labels[5]==EOS({EOS_ID}), got {labels[1, :10]}"
    assert (labels[1, 6:] == -100).all(), f"Non -100 after silence EOS: {labels[1, 5:]}"

    valid_mask = labels != -100
    kl_sample_mask = torch.tensor([True, False], dtype=torch.bool).unsqueeze(1)
    kl_tok_mask = valid_mask & kl_sample_mask
    assert int(kl_tok_mask[1].sum()) == 0 and int(kl_tok_mask[0].sum()) == int(valid_mask[0].sum())

    # Asymmetric mask (N_ce=10, N_kl=6) 2-microbatch equivalence
    g = torch.Generator().manual_seed(0)
    t_logits = torch.randn(10, 32, generator=g)
    s_logits = torch.randn(10, 32, generator=g, requires_grad=True)
    targets = torch.randint(0, 32, (10,), generator=g)
    kl_sel = torch.tensor([True, True, False, True, False, True, False, True, False, True])
    n_ce, n_kl = 10, int(kl_sel.sum().item())
    T, lam = 2.0, 0.25

    log_pt = F.log_softmax(t_logits[kl_sel] / T, dim=-1)
    log_ps = F.log_softmax(s_logits[kl_sel] / T, dim=-1)
    kl_full = F.kl_div(log_ps, log_pt, log_target=True, reduction="sum")
    kl_ref = (log_pt.exp() * (log_pt - log_ps)).sum()
    assert abs(float(kl_full) - float(kl_ref)) < 1e-4
    assert abs(float(F.kl_div(log_pt, log_pt, log_target=True, reduction="sum"))) < 1e-5

    loss_joint = F.cross_entropy(s_logits, targets, reduction="sum") / n_ce + (lam * T * T) * (kl_full / n_kl)
    loss_joint.backward()
    grad_joint = s_logits.grad.detach().clone()

    s_acc = s_logits.detach().clone().requires_grad_(True)
    for sl in (slice(0, 4), slice(4, 10)):
        l_ce = F.cross_entropy(s_acc[sl], targets[sl], reduction="sum") / n_ce
        sub_mask = kl_sel[sl]
        l_tot = l_ce
        if bool(sub_mask.any().item()):
            l_kl = F.kl_div(
                F.log_softmax(s_acc[sl][sub_mask] / T, dim=-1),
                F.log_softmax(t_logits[sl][sub_mask] / T, dim=-1),
                log_target=True,
                reduction="sum",
            ) / n_kl
            l_tot = l_tot + (lam * T * T) * l_kl
        l_tot.backward()
    assert torch.allclose(grad_joint, s_acc.grad, atol=1e-5), "Asymmetric 2-mb grad mismatch!"

    # N_kl == 0 edge case (pure silence/no-KL window): must produce finite CE-only gradient
    s_nokl = s_logits.detach().clone().requires_grad_(True)
    l_nokl = F.cross_entropy(s_nokl, targets, reduction="sum") / n_ce
    assert torch.isfinite(l_nokl)
    l_nokl.backward()
    assert torch.isfinite(s_nokl.grad).all()
    print("Startup mixed-batch + asymmetric KL + N_kl=0 + 2-mb grad equivalence unit tests PASSED.", flush=True)


def evaluate(
    model: torch.nn.Module,
    processor: Any,
    device: torch.device,
    eval_sets: dict[str, list[dict[str, Any]]],
    batch_size: int = 8,
) -> dict[str, Any]:
    """Free-generation evaluation reporting raw & digit-normalized ZH CER and pure cross-lingual CS."""
    model.eval()
    tt.set_all_bn_eval(model)
    metrics: dict[str, Any] = {}
    for set_name, items in eval_sets.items():
        if not items:
            continue
        refs, hyps = [], []
        explicit_lang = set_name.endswith("_explicit")
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            audios, prompts = [], []
            for r in chunk:
                wav, _ = sf.read(r["audio_path"], dtype="float32")
                audios.append(wav[:MAX_SAMPLES])
                lang = r["language"] if explicit_lang else None
                prompts.append(tt.render_prompt_only(processor, language=lang, mode="verbatim"))
            inputs = processor(audio=audios, text=prompts, sampling_rate=SR, padding=True, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                gen_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False, num_beams=1)
            prompt_len = inputs["decoder_input_ids"].shape[1]
            decoded = processor.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)
            for r, h in zip(chunk, decoded):
                refs.append(r["text"].strip())
                hyps.append(h.strip())

        if set_name.startswith("silence"):
            non_empty = sum(1 for h in hyps if len(h) > 0)
            metrics[set_name] = {"hallucination_rate": round(non_empty / len(hyps), 4), "non_empty": non_empty, "n": len(hyps)}
        elif set_name.startswith("weak"):
            empty_cnt = sum(1 for h in hyps if len(h) == 0)
            metrics[set_name] = {
                "false_empty_rate": round(empty_cnt / len(hyps), 4),
                "mer": round(tt.compute_mixed_mer(refs, hyps), 4),
                "n": len(hyps),
            }
        elif "zh_fr" in set_name:
            metrics[set_name] = {
                "mer": round(tt.compute_mixed_mer(refs, hyps), 4),
                "n": len(hyps),
                "sample_ref": refs[0][:90],
                "sample_hyp": hyps[0][:90],
            }
        elif "_zh" in set_name:
            metrics[set_name] = {
                "cer": round(tt.compute_cer(refs, hyps), 4),
                "cer_dignorm": round(compute_cer_dignorm(refs, hyps), 4),
                "n": len(hyps),
            }
        else:
            metrics[set_name] = {"wer": round(tt.compute_wer(refs, hyps), 4), "n": len(hyps)}
    return metrics


def build_batch_tensors_deterministic(
    batch: list[dict[str, Any]],
    processor: Any,
    rng: random.Random,
) -> tuple[dict[str, Any], torch.Tensor, int, int, str, dict[str, int]]:
    """Build processor inputs + exact per-row bucket token counts + full prompt/labels pairing fingerprint."""
    audios, texts, kl_flags, buckets = [], [], [], []
    fp_parts = []
    for r in batch:
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        audios.append(wav[:MAX_SAMPLES])
        if r["kind"] == "monolingual" and rng.random() < 0.30:
            lang = r["language"]
        else:
            lang = None
        rendered = tt.render_training_text(processor, transcript=r["text"], language=lang, mode="verbatim")
        texts.append(rendered)
        use_kl = bool(r.get("use_kl", True)) and r.get("kind") != "silence_neg"
        kl_flags.append(use_kl)
        buckets.append(str(r.get("bucket", r.get("kind", "OTHER"))))
        fp_parts.append(f"{pathlib.Path(r['audio_path']).name}|{lang}|{int(use_kl)}")

    batch_pt = processor(
        audio=audios,
        text=texts,
        sampling_rate=SR,
        padding=True,
        output_labels=True,
        return_tensors="pt",
    )
    labels = batch_pt["labels"]
    valid_mask = labels != -100
    per_row_toks = valid_mask.sum(dim=1).tolist()
    bucket_toks: dict[str, int] = {}
    for bname, cnt in zip(buckets, per_row_toks):
        bucket_toks[bname] = bucket_toks.get(bname, 0) + int(cnt)

    n_ce_tok = int(valid_mask.sum().item())
    kl_sample_mask = torch.tensor(kl_flags, dtype=torch.bool).unsqueeze(1)
    kl_token_mask = valid_mask & kl_sample_mask
    n_kl_tok = int(kl_token_mask.sum().item())

    # Include actual decoder_input_ids + labels bytes in fingerprint so pairing proves identical tensors
    h = hashlib.sha256()
    h.update("\n".join(fp_parts).encode("utf-8"))
    h.update(batch_pt["decoder_input_ids"].numpy().tobytes())
    h.update(labels.numpy().tobytes())
    return batch_pt, kl_token_mask, n_ce_tok, n_kl_tok, h.hexdigest()[:16], bucket_toks


def make_recipe_fingerprint(args: argparse.Namespace) -> str:
    cfg = {
        "version": RECIPE_VERSION,
        "seed": args.seed,
        "thchs_hours": args.thchs_hours,
        "zh_yodas_hours": args.zh_yodas_hours,
        "zh_cv_hours": args.zh_cv_hours,
        "en_hours": args.en_hours,
        "fr_yodas_hours": args.fr_yodas_hours,
        "fr_cv_hours": args.fr_cv_hours,
        "cs_zhfr_hours": args.cs_zhfr_hours,
        "cs_zhen_hours": args.cs_zhen_hours,
    }
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _validate_source_safety(records: list[dict[str, Any]], label: str) -> None:
    for r in records:
        source = str(r.get("source", "")).lower()
        assert not any(tok in source for tok in FORBIDDEN_SOURCE_TOKENS), f"Forbidden source in {label}: {source}"
        assert source in ALLOWED_SOURCE_EXACT or source.startswith(ALLOWED_SOURCE_PREFIXES), (
            f"Unlisted source in {label}: {source}"
        )
        if source.startswith("fleurs_"):
            assert source.startswith("fleurs_validation_"), f"Non-validation FLEURS source: {source}"


def assert_three_way_isolation(
    train_records: list[dict[str, Any]],
    dev_records: list[dict[str, Any]],
    replay_records: list[dict[str, Any]],
) -> tuple[set[str], set[str], set[str]]:
    tr_spks = {str(r["speaker"]) for r in train_records}
    dev_spks = {str(r["speaker"]) for r in dev_records}
    rep_spks = {str(r["speaker"]) for r in replay_records}
    assert tr_spks.isdisjoint(dev_spks) and tr_spks.isdisjoint(rep_spks) and dev_spks.isdisjoint(rep_spks), (
        "Speaker leak across train/dev/replay splits!"
    )
    tr_paths = {str(r["audio_path"]) for r in train_records}
    dev_paths = {str(r["audio_path"]) for r in dev_records}
    rep_paths = {str(r["audio_path"]) for r in replay_records}
    assert tr_paths.isdisjoint(dev_paths) and tr_paths.isdisjoint(rep_paths) and dev_paths.isdisjoint(rep_paths), (
        "Audio path leak across train/dev/replay splits!"
    )
    return tr_spks, dev_spks, rep_spks


def validate_manifest_integrity(bundle: dict[str, Any], expected_fp: str) -> None:
    assert bundle.get("recipe_fingerprint") == expected_fp, (
        f"Manifest recipe fingerprint mismatch: got {bundle.get('recipe_fingerprint')} != expected {expected_fp}."
    )
    tr = bundle["train"]
    ev = bundle["eval_sets"]
    assert len(tr) >= 1000, f"Manifest train set unexpectedly small: {len(tr)}"
    for k in ("fleurs_zh_auto", "fleurs_en_auto", "fleurs_fr_auto", "synth_zh_fr_dev", "silence_dev", "weak_pos_dev"):
        assert ev.get(k), f"Missing/empty eval set: {k}"
    _validate_source_safety(tr, "train")
    for k, arr in ev.items():
        _validate_source_safety(arr, f"eval:{k}")
    missing = [r["audio_path"] for r in tr if not pathlib.Path(r["audio_path"]).exists()]
    assert not missing, f"Missing {len(missing)} train audio files, first={missing[0]}"
    for k, arr in ev.items():
        ev_missing = [r["audio_path"] for r in arr if not pathlib.Path(r["audio_path"]).exists()]
        assert not ev_missing, f"Missing {len(ev_missing)} eval audio files in {k}, first={ev_missing[0]}"


def _is_real_emilia_speaker(spk: str) -> bool:
    return bool(spk) and not spk.startswith("emilia_") and not spk.startswith("unknown")


def prepare_dataset(
    data_dir: pathlib.Path,
    hf_token: str,
    device: torch.device,
    orig_dir: pathlib.Path,
    teacher_dir: pathlib.Path,
    processor: Any,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], str, pathlib.Path, pathlib.Path]:
    expected_fp = make_recipe_fingerprint(args)
    manifest_path = data_dir / "dataset_split.json"
    if manifest_path.exists():
        print(f"Reusing existing immutable dataset split: {manifest_path}", flush=True)
        bundle = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_manifest_integrity(bundle, expected_fp)
        manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]
        if args.expected_manifest_sha:
            assert manifest_sha == args.expected_manifest_sha, (
                f"Manifest SHA mismatch: got {manifest_sha} != expected {args.expected_manifest_sha}"
            )
        locked_s = pathlib.Path(bundle["student_snapshot_dir"])
        locked_t = pathlib.Path(bundle["teacher_snapshot_dir"])
        assert locked_s.exists() and locked_t.exists(), "Locked snapshot dirs from manifest not found!"
        print(f"Manifest verified OK: recipe_fp={expected_fp} file_sha={manifest_sha} clips={len(bundle['train'])}", flush=True)
        return bundle["train"], bundle["eval_sets"], manifest_sha, locked_s, locked_t

    if data_dir.exists() and any(data_dir.iterdir()):
        raise RuntimeError(f"Refusing to build manifest in dirty data_dir without dataset_split.json: {data_dir}")
    data_dir.mkdir(parents=True, exist_ok=True)

    print("=== Preparing commercial-safe dataset (Apache-2.0/CC0-1.0/CC-BY-4.0, strict 3-way isolation) ===", flush=True)

    thchs_raw = load_thchs30_train(data_dir, args.thchs_hours * 1.25, seed=args.seed + 101)
    zh_yodas_raw = tt.stream_emilia_lang(
        "ZH", args.zh_yodas_hours * 1.45, data_dir, hf_token, max_tars=9, subdir="Emilia-YODAS", rng=random.Random(args.seed + 102)
    )
    for r in zh_yodas_raw:
        r["source"] = "emilia_yodas_zh"
        r["speaker_trusted"] = _is_real_emilia_speaker(str(r.get("speaker", "")))
    zh_yodas_raw = [r for r in zh_yodas_raw if r["duration"] >= 2.0 and is_simplified_mandarin(r["text"])]
    zh_cv_raw = load_cv22_lang(data_dir, "zh", args.zh_cv_hours * 1.45, seed=args.seed + 105, hf_token=hf_token)
    en_raw = tt.stream_emilia_lang(
        "EN", args.en_hours * 1.55, data_dir, hf_token, max_tars=60, subdir="Emilia-YODAS", rng=random.Random(args.seed + 103)
    )
    for r in en_raw:
        r["source"] = "emilia_yodas_en"
        r["speaker_trusted"] = _is_real_emilia_speaker(str(r.get("speaker", "")))
    fr_yodas_raw = tt.stream_emilia_lang(
        "FR", args.fr_yodas_hours * 1.55, data_dir, hf_token, max_tars=40, subdir="Emilia-YODAS", rng=random.Random(args.seed + 104)
    )
    for r in fr_yodas_raw:
        r["source"] = "emilia_yodas_fr"
        r["speaker_trusted"] = _is_real_emilia_speaker(str(r.get("speaker", "")))
    fr_cv_raw = load_cv22_lang(data_dir, "fr", args.fr_cv_hours * 1.35, seed=args.seed + 106, hf_token=hf_token)

    assert (
        len(thchs_raw) >= 300
        and len(zh_yodas_raw) >= 400
        and len(zh_cv_raw) >= 300
        and len(en_raw) >= 400
        and len(fr_yodas_raw) >= 300
        and len(fr_cv_raw) >= 200
    ), "Raw commercial-safe source download incomplete!"

    t_proc = AutoProcessor.from_pretrained(str(teacher_dir))
    t_model = AutoModelForSpeechSeq2Seq.from_pretrained(str(teacher_dir), dtype=torch.bfloat16).to(device)
    t_model.eval()
    thchs_f = teacher_filter(thchs_raw, device, t_model, t_proc, batch_size=args.teacher_bs)
    zh_yodas_f = teacher_filter(zh_yodas_raw, device, t_model, t_proc, batch_size=args.teacher_bs)
    zh_cv_f = teacher_filter(zh_cv_raw, device, t_model, t_proc, batch_size=args.teacher_bs)
    en_f = teacher_filter(en_raw, device, t_model, t_proc, batch_size=args.teacher_bs)
    fr_yodas_f = teacher_filter(fr_yodas_raw, device, t_model, t_proc, batch_size=args.teacher_bs)
    fr_cv_f = teacher_filter(fr_cv_raw, device, t_model, t_proc, batch_size=args.teacher_bs)
    del t_model, t_proc
    torch.cuda.empty_cache()

    assert (
        len(thchs_f) >= 200
        and len(zh_yodas_f) >= 300
        and len(zh_cv_f) >= 200
        and len(en_f) >= 300
        and len(fr_yodas_f) >= 200
        and len(fr_cv_f) >= 150
    ), "Filtered commercial-safe pool too small!"

    def split_3way_trusted(records: list[dict[str, Any]], replay_ratio: float, dev_ratio: float, seed: int):
        trusted = [r for r in records if r.get("speaker_trusted") or _is_real_emilia_speaker(str(r.get("speaker", "")))]
        trusted_ids = {id(r) for r in trusted}
        untrusted = [r for r in records if id(r) not in trusted_ids]
        main_t, replay_t = tt.split_by_speaker(trusted, dev_ratio=replay_ratio, seed=seed)
        tr_t, dev_t = tt.split_by_speaker(main_t, dev_ratio=dev_ratio, seed=seed + 1)
        return tr_t + untrusted, dev_t, replay_t

    thchs_tr, thchs_dev = tt.split_by_speaker(thchs_f, dev_ratio=0.05, seed=args.seed + 201)
    zh_y_tr, zh_y_dev, zh_y_rep = split_3way_trusted(zh_yodas_f, replay_ratio=0.18, dev_ratio=0.06, seed=args.seed + 202)
    zh_cv_tr, zh_cv_dev, zh_cv_rep = split_3way_trusted(zh_cv_f, replay_ratio=0.18, dev_ratio=0.06, seed=args.seed + 205)
    en_tr, en_dev, en_rep = split_3way_trusted(en_f, replay_ratio=0.22, dev_ratio=0.06, seed=args.seed + 203)
    fr_y_tr, fr_y_dev, fr_y_rep = split_3way_trusted(fr_yodas_f, replay_ratio=0.22, dev_ratio=0.06, seed=args.seed + 204)
    fr_cv_tr, fr_cv_dev, fr_cv_rep = split_3way_trusted(fr_cv_f, replay_ratio=0.22, dev_ratio=0.06, seed=args.seed + 206)

    zh_tr_all = thchs_tr + zh_y_tr + zh_cv_tr
    zh_dev_all = thchs_dev + zh_y_dev + zh_cv_dev
    fr_tr_all = fr_y_tr + fr_cv_tr
    fr_dev_all = fr_y_dev + fr_cv_dev
    replay_cands = zh_y_rep + zh_cv_rep + en_rep + fr_y_rep + fr_cv_rep

    for r in zh_tr_all:
        r["bucket"] = "ZH_STD"
    for r in en_tr:
        r["bucket"] = "EN"
    for r in fr_tr_all:
        r["bucket"] = "FR"

    tr_base = zh_tr_all + en_tr + fr_tr_all
    dev_base = zh_dev_all + en_dev + fr_dev_all
    tr_spks, dev_spks, rep_spks = assert_three_way_isolation(tr_base, dev_base, replay_cands)
    print(f"Verified strict 3-way speaker & audio disjointness: train_spks={len(tr_spks)} dev_spks={len(dev_spks)} replay_spks={len(rep_spks)}", flush=True)

    s_model = AutoModelForSpeechSeq2Seq.from_pretrained(str(orig_dir), dtype=torch.bfloat16).to(device)
    s_model.eval()
    replay_all = build_stock_nano_replay(replay_cands, device, s_model, processor, batch_size=32)
    del s_model
    torch.cuda.empty_cache()
    assert len(replay_all) >= 200, f"Replay pool too small: {len(replay_all)}"

    cs_zhfr_cross, cs_zhfr_ctrl = build_synthetic_cs(
        zh_tr_all, fr_tr_all, data_dir, "train_zhfr", target_hours=args.cs_zhfr_hours,
        rng=random.Random(args.seed + 301), include_same_lang_ctrl=True, pair_label="zh_fr",
    )
    cs_zhen_cross, cs_zhen_ctrl = build_synthetic_cs(
        zh_tr_all, en_tr, data_dir, "train_zhen", target_hours=args.cs_zhen_hours,
        rng=random.Random(args.seed + 303), include_same_lang_ctrl=True, pair_label="zh_en",
    )
    cs_tr_ctrl = cs_zhfr_ctrl + cs_zhen_ctrl
    for r in cs_zhfr_cross:
        r["bucket"] = "CS_ZHFR"
    for r in cs_zhen_cross:
        r["bucket"] = "CS_ZHEN"
    for r in cs_tr_ctrl:
        r["bucket"] = "CS_CTRL"
    cs_dev_cross, _ = build_synthetic_cs(
        zh_dev_all, fr_dev_all, data_dir, "dev", target_hours=0.35,
        rng=random.Random(args.seed + 302), include_same_lang_ctrl=False, pair_label="zh_fr",
    )

    tok = processor.tokenizer
    bal_rng = random.Random(args.seed + 401)
    zh_tok_avail = estimate_tokens(zh_tr_all, tok)
    total_tok_budget = int(zh_tok_avail / TOKEN_SHARES["ZH_STD"])

    zh_bal = sample_to_token_budget(zh_tr_all, int(total_tok_budget * TOKEN_SHARES["ZH_STD"]), tok, bal_rng, max_repeat=1.0)
    cs_zhfr_bal = sample_to_token_budget(cs_zhfr_cross, int(total_tok_budget * TOKEN_SHARES["CS_ZHFR"]), tok, bal_rng, max_repeat=1.5)
    cs_zhen_bal = sample_to_token_budget(cs_zhen_cross, int(total_tok_budget * TOKEN_SHARES["CS_ZHEN"]), tok, bal_rng, max_repeat=1.5)
    cs_ctrl_bal = sample_to_token_budget(cs_tr_ctrl, int(total_tok_budget * TOKEN_SHARES["CS_CTRL"]), tok, bal_rng, max_repeat=1.5)
    en_bal = sample_to_token_budget(en_tr, int(total_tok_budget * TOKEN_SHARES["EN"]), tok, bal_rng, max_repeat=1.5)
    fr_bal = sample_to_token_budget(fr_tr_all, int(total_tok_budget * TOKEN_SHARES["FR"]), tok, bal_rng, max_repeat=1.5)
    replay_bal = sample_to_token_budget(replay_all, int(total_tok_budget * TOKEN_SHARES["REPLAY"]), tok, bal_rng, max_repeat=1.5)

    base_tr = zh_bal + cs_zhfr_bal + cs_zhen_bal + cs_ctrl_bal + en_bal + fr_bal + replay_bal
    n_sil_tr = max(25, int(len(base_tr) * 0.005))
    n_weak_tr = max(40, int(len(base_tr) * 0.015))
    sil_tr, weak_tr = build_silence_and_weak_voice(
        zh_bal + fr_bal + en_bal, data_dir, "train", n_sil_tr, n_weak_tr, random.Random(args.seed + 501)
    )
    edge_bal = sample_to_token_budget(
        sil_tr + weak_tr, int(total_tok_budget * TOKEN_SHARES["EDGE"]), tok, bal_rng, max_repeat=2.0
    )
    sil_dev, weak_dev = build_silence_and_weak_voice(
        zh_dev_all + fr_dev_all + en_dev, data_dir, "dev", 30, 30, random.Random(args.seed + 502)
    )

    fleurs_val = tt.load_fleurs_split(data_dir, split="validation", max_per_lang=100)

    train_records = base_tr + edge_bal
    eval_sets = {
        "fleurs_zh_auto": fleurs_val["zh"],
        "fleurs_zh_explicit": fleurs_val["zh"],
        "fleurs_en_auto": fleurs_val["en"],
        "fleurs_fr_auto": fleurs_val["fr"],
        "synth_zh_fr_dev": cs_dev_cross[:80],
        "silence_dev": sil_dev,
        "weak_pos_dev": weak_dev,
    }

    buckets = [
        ("ZH_STD", zh_bal),
        ("CS_ZHFR", cs_zhfr_bal),
        ("CS_ZHEN", cs_zhen_bal),
        ("CS_CTRL", cs_ctrl_bal),
        ("EN", en_bal),
        ("FR", fr_bal),
        ("REPLAY", replay_bal),
        ("EDGE", edge_bal),
    ]
    tot_toks = sum(estimate_tokens(b, tok) for _, b in buckets)
    print(f"=== Dataset Ready: {len(train_records)} clips ({sum(r['duration'] for r in train_records)/3600:.2f}h), {tot_toks:,} est tokens ===", flush=True)
    for name, b in buckets:
        bt = estimate_tokens(b, tok)
        bh = sum(r["duration"] for r in b) / 3600.0
        uniq = len({r["audio_path"] for r in b})
        kl_pct = sum(1 for r in b if r.get("use_kl", False)) / max(1, len(b)) * 100.0
        print(
            f"  [{name:<8}] clips={len(b):5d} uniq={uniq:5d} rep={len(b)/max(1,uniq):.2f}x "
            f"h={bh:5.2f} tok={bt:7,d} ({bt/max(1,tot_toks)*100:5.1f}%) kl_on={kl_pct:5.1f}%",
            flush=True,
        )

    bundle = {
        "recipe_fingerprint": expected_fp,
        "student_snapshot_dir": str(orig_dir),
        "teacher_snapshot_dir": str(teacher_dir),
        "student_revision": orig_dir.name,
        "teacher_revision": teacher_dir.name,
        "license_audit": {
            "thchs30_train": "Apache-2.0",
            "emilia_yodas": "CC-BY-4.0",
            "cv22": "CC0-1.0",
            "fleurs_validation": "CC-BY-4.0",
        },
        "train": train_records,
        "eval_sets": eval_sets,
    }
    validate_manifest_integrity(bundle, expected_fp)
    manifest_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()[:16]
    (data_dir / "MANIFEST_SHA.txt").write_text(f"{manifest_sha}\n", encoding="utf-8")
    print(f"Saved immutable manifest: recipe_fp={expected_fp} file_sha={manifest_sha}", flush=True)
    return train_records, eval_sets, manifest_sha, orig_dir, teacher_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Shared immutable data cache directory")
    ap.add_argument("--run-dir", required=True, help="Unique output directory for this run")
    ap.add_argument("--run-tag", required=True, help="Unique checkpoint prefix tag")
    ap.add_argument("--expected-manifest-sha", default="", help="Assert exact manifest SHA from prep stage")
    ap.add_argument("--kl-weight", type=float, default=0.25, help="Forward KL weight (0.0 = matched CE baseline)")
    ap.add_argument("--kl-temp", type=float, default=2.0, help="Distillation temperature T (>0)")
    ap.add_argument("--enc-unfreeze-from", type=int, default=19, help="First encoder layer to unfreeze (default 19..23)")
    ap.add_argument("--thchs-hours", type=float, default=7.5)
    ap.add_argument("--zh-yodas-hours", type=float, default=4.0)
    ap.add_argument("--zh-cv-hours", type=float, default=3.5)
    ap.add_argument("--en-hours", type=float, default=4.5)
    ap.add_argument("--fr-yodas-hours", type=float, default=3.5)
    ap.add_argument("--fr-cv-hours", type=float, default=1.5)
    ap.add_argument("--cs-zhfr-hours", type=float, default=5.0)
    ap.add_argument("--cs-zhen-hours", type=float, default=2.0)
    ap.add_argument("--teacher-bs", type=int, default=24)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--smoke-steps", type=int, default=0, help="If >0, run N steps + 1 eval to profile VRAM/speed and exit")
    ap.add_argument("--lr-dec", type=float, default=5e-6)
    ap.add_argument("--lr-enc", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-early-stop", action="store_true")
    ap.add_argument("--manifest-only", action="store_true")
    args = ap.parse_args()

    assert math.isfinite(args.kl_temp) and args.kl_temp > 0.0, f"Invalid kl_temp={args.kl_temp}"
    assert math.isfinite(args.kl_weight) and args.kl_weight >= 0.0, f"Invalid kl_weight={args.kl_weight}"
    assert args.micro_bs > 0 and args.grad_accum > 0 and args.max_steps > 0 and args.eval_every > 0
    assert 0 <= args.enc_unfreeze_from <= 24

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    assert hf_token, "HF_TOKEN environment variable is required!"
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")

    data_dir = pathlib.Path(args.data_dir)
    run_dir = pathlib.Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    if not args.manifest_only and ckpt_dir.exists() and any(ckpt_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty checkpoints dir: {ckpt_dir}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    orig_dir = pathlib.Path(snapshot_download(MODEL_ID))
    teacher_dir = pathlib.Path(snapshot_download(TEACHER_ID))
    verify_byte_identical_tokenizers(orig_dir, teacher_dir)

    processor = AutoProcessor.from_pretrained(str(orig_dir))
    self_test_batch_and_kl(processor)

    train_records, eval_sets, manifest_sha, locked_s, locked_t = prepare_dataset(
        data_dir, hf_token, device, orig_dir, teacher_dir, processor, args
    )
    if args.manifest_only:
        print(f"Manifest preparation complete (--manifest-only, sha={manifest_sha}). Exiting.", flush=True)
        return 0

    # Reload strictly from manifest-locked snapshots so CE and KD share byte-identical revisions
    processor = AutoProcessor.from_pretrained(str(locked_s))
    student_rev, teacher_rev = locked_s.name, locked_t.name
    print(f"Locked model revisions: student={student_rev} teacher={teacher_rev}", flush=True)

    orig_keys: dict[str, list[int]] = {}
    with safe_open(str(locked_s / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            orig_keys[k] = list(f.get_slice(k).get_shape())

    student = AutoModelForSpeechSeq2Seq.from_pretrained(str(locked_s), dtype=torch.float32).to(device)
    enc_params, dec_params = configure_trainable_params(student, enc_unfreeze_from=args.enc_unfreeze_from)
    bn_init = tt.snapshot_bn_stats(student)

    teacher = None
    if args.kl_weight > 0.0:
        print(f"Loading online teacher from {locked_t} (BF16, eval/no_grad) for KL weight={args.kl_weight} T={args.kl_temp}...", flush=True)
        teacher = AutoModelForSpeechSeq2Seq.from_pretrained(str(locked_t), dtype=torch.bfloat16).to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    log_path = run_dir / "eval_log.jsonl"
    print("=== Step 0 baseline free-generation evaluation ===", flush=True)
    m0 = evaluate(student, processor, device, eval_sets, batch_size=8)
    print("STEP 0 METRICS:", json.dumps(m0, ensure_ascii=False), flush=True)
    log_path.write_text(
        json.dumps(
            {
                "step": 0,
                "manifest_sha": manifest_sha,
                "student_rev": student_rev,
                "teacher_rev": teacher_rev,
                "pairing_hash": "step0",
                "last_pre_step_lr": 0.0,
                "metrics": m0,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    base_zh = m0["fleurs_zh_auto"]["cer"]
    base_en = m0["fleurs_en_auto"]["wer"]
    base_fr = m0["fleurs_fr_auto"]["wer"]
    base_weak = m0["weak_pos_dev"]["mer"]
    base_score = 0.55 * base_zh + 0.45 * m0["synth_zh_fr_dev"]["mer"]
    print(f"Step 0 reference score={base_score:.4f} (zh={base_zh:.4f}, en={base_en:.4f}, fr={base_fr:.4f}, weak={base_weak:.4f})", flush=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    def split_decay(params: list[torch.nn.Parameter]) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
        return [p for p in params if p.ndim >= 2], [p for p in params if p.ndim < 2]

    dec_d, dec_nd = split_decay(dec_params)
    enc_d, enc_nd = split_decay(enc_params)
    param_groups = [
        {"params": dec_d, "lr": args.lr_dec, "weight_decay": 0.01},
        {"params": dec_nd, "lr": args.lr_dec, "weight_decay": 0.0},
    ]
    if enc_params:
        param_groups += [
            {"params": enc_d, "lr": args.lr_enc, "weight_decay": 0.01},
            {"params": enc_nd, "lr": args.lr_enc, "weight_decay": 0.0},
        ]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    total_steps = args.smoke_steps if args.smoke_steps > 0 else args.max_steps
    warmup_steps = max(10, int(total_steps * 0.10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(
        f"Training plan [{args.run_tag}]: manifest={manifest_sha} total_steps={total_steps} kl_weight={args.kl_weight} T={args.kl_temp} "
        f"micro_bs={args.micro_bs} grad_accum={args.grad_accum} (eff_bs={args.micro_bs * args.grad_accum}) "
        f"lr_dec={args.lr_dec:.1e} lr_enc={args.lr_enc:.1e} allow_early_stop={args.allow_early_stop}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats(device)
    global_step = 0
    best_score = base_score
    best_name: str | None = None
    no_improve = 0
    stop_early = False
    t_start = time.perf_counter()
    epoch = 0
    stream_tok_by_bucket: dict[str, int] = {}
    pairing_hasher = hashlib.sha256(manifest_sha.encode("utf-8"))
    last_pre_step_lr = 0.0

    while global_step < total_steps and not stop_early:
        epoch += 1
        batches = tt.make_length_grouped_batches(train_records, args.micro_bs, seed=args.seed + epoch)
        prompt_rng = random.Random(args.seed * 1009 + epoch)
        steps_in_epoch = 0

        idx = 0
        while idx < len(batches) and global_step < total_steps and not stop_early:
            window = batches[idx : idx + args.grad_accum]
            idx += args.grad_accum
            if len(window) < max(1, args.grad_accum // 2):
                continue

            prepared = []
            window_ce_tokens = 0
            window_kl_tokens = 0
            win_fps = []
            for mb in window:
                batch_pt, kl_tok_mask, n_ce, n_kl, fp, b_toks = build_batch_tensors_deterministic(mb, processor, prompt_rng)
                if n_ce <= 0:
                    continue
                window_ce_tokens += n_ce
                window_kl_tokens += n_kl
                win_fps.append(fp)
                prepared.append((batch_pt, kl_tok_mask))
                for bk, cnt in b_toks.items():
                    stream_tok_by_bucket[bk] = stream_tok_by_bucket.get(bk, 0) + cnt

            if not prepared or window_ce_tokens == 0:
                continue

            student.train()
            tt.set_all_bn_eval(student)
            optimizer.zero_grad(set_to_none=True)
            pre_step_lr = scheduler.get_last_lr()[0]
            last_pre_step_lr = float(pre_step_lr)
            step_fp = hashlib.sha256(",".join(win_fps).encode("utf-8")).hexdigest()[:12]
            pairing_hasher.update(f"{global_step + 1}:{step_fp}:{pre_step_lr:.10e}\n".encode("utf-8"))
            win_ce_sum = 0.0
            win_kl_sum = 0.0

            T = args.kl_temp
            kl_scale = args.kl_weight * (T * T)

            for batch_pt, kl_tok_mask_cpu in prepared:
                batch_gpu = {k: v.to(device) for k, v in batch_pt.items() if isinstance(v, torch.Tensor)}
                labels = batch_gpu.pop("labels")
                valid_mask = labels != -100
                kl_mask = kl_tok_mask_cpu.to(device)
                has_kl = (teacher is not None) and (window_kl_tokens > 0) and bool(kl_mask.any().item())

                t_logits_kl = None
                if has_kl:
                    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        t_out = teacher(**batch_gpu, use_cache=False)
                        t_logits_kl = t_out.logits[kl_mask].float()
                    del t_out

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    s_out = student(**batch_gpu, use_cache=False)
                    s_logits_ce = s_out.logits[valid_mask].float()
                    ce_sum = F.cross_entropy(s_logits_ce, labels[valid_mask], reduction="sum")
                    loss_mb = ce_sum / float(window_ce_tokens)

                    if t_logits_kl is not None:
                        s_logits_kl = s_out.logits[kl_mask].float()
                        log_pt = F.log_softmax(t_logits_kl / T, dim=-1)
                        log_ps = F.log_softmax(s_logits_kl / T, dim=-1)
                        kl_sum = F.kl_div(log_ps, log_pt, log_target=True, reduction="sum")
                        loss_mb = loss_mb + kl_scale * (kl_sum / float(window_kl_tokens))
                        win_kl_sum += float(kl_sum.item())
                        del s_logits_kl, log_pt, log_ps, t_logits_kl

                if not torch.isfinite(loss_mb):
                    raise RuntimeError(f"Non-finite loss at step {global_step + 1}: {loss_mb}")
                loss_mb.backward()
                win_ce_sum += float(ce_sum.item())
                del s_out, s_logits_ce, batch_gpu

            torch.nn.utils.clip_grad_norm_(
                [p for p in student.parameters() if p.requires_grad],
                1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            steps_in_epoch += 1

            if global_step % 5 == 0 or global_step == 1 or global_step == total_steps:
                elapsed = time.perf_counter() - t_start
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                avg_ce = win_ce_sum / float(window_ce_tokens)
                avg_kl = win_kl_sum / max(1, window_kl_tokens)
                kl_cov = window_kl_tokens / float(window_ce_tokens)
                print(
                    f"step={global_step:4d}/{total_steps} ep={epoch} ce={avg_ce:.4f} kl={avg_kl:.4f} kl_cov={kl_cov:.2f} "
                    f"lr={pre_step_lr:.2e} tok={window_ce_tokens} fp={step_fp} vram_pk={peak_gb:.2f}GB "
                    f"sec/step={elapsed/global_step:.2f}s elapsed={elapsed:.0f}s",
                    flush=True,
                )

            if args.smoke_steps == 0 and (global_step % args.eval_every == 0 or global_step == total_steps):
                assert bn_init == tt.snapshot_bn_stats(student), "BatchNorm running stats drifted!"
                m = evaluate(student, processor, device, eval_sets, batch_size=8)
                cur_pair_hash = pairing_hasher.hexdigest()[:16]
                print(f"STEP {global_step} METRICS: {json.dumps(m, ensure_ascii=False)}", flush=True)
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "step": global_step,
                                "manifest_sha": manifest_sha,
                                "student_rev": student_rev,
                                "teacher_rev": teacher_rev,
                                "pairing_hash": cur_pair_hash,
                                "last_pre_step_lr": last_pre_step_lr,
                                "metrics": m,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                zh_ok = m["fleurs_zh_auto"]["cer"] <= base_zh + 0.003
                en_ok = m["fleurs_en_auto"]["wer"] <= base_en + 0.005
                fr_ok = m["fleurs_fr_auto"]["wer"] <= base_fr + 0.005
                sil_ok = m["silence_dev"]["non_empty"] == 0
                weak_ok = (m["weak_pos_dev"]["false_empty_rate"] == 0.0) and (m["weak_pos_dev"]["mer"] <= base_weak + 0.01)

                score = 0.55 * m["fleurs_zh_auto"]["cer"] + 0.45 * m["synth_zh_fr_dev"]["mer"]
                all_gates = zh_ok and en_ok and fr_ok and sil_ok and weak_ok
                print(
                    f"  score={score:.4f} (best={best_score:.4f}, base={base_score:.4f}) "
                    f"gates: zh={zh_ok}({m['fleurs_zh_auto']['cer']:.4f}<={base_zh+0.003:.4f}) "
                    f"en={en_ok} fr={fr_ok} sil={sil_ok} weak={weak_ok} pair={cur_pair_hash}",
                    flush=True,
                )
                if all_gates and score < best_score - 1e-4:
                    best_score = score
                    no_improve = 0
                    name = f"nano-ft-{args.run_tag}-s{global_step:04d}"
                    out_ckpt = ckpt_dir / name
                    assert not out_ckpt.exists(), f"Refusing to overwrite checkpoint {out_ckpt}"
                    tt.export_verified_checkpoint(student, locked_s, out_ckpt, orig_keys)
                    (ckpt_dir / "BEST_DIR.txt").write_text(f"{name}\n", encoding="utf-8")
                    best_name = name
                else:
                    no_improve += 1
                    if args.allow_early_stop and no_improve >= 3 and global_step >= 75:
                        print(f"Early stopping at step {global_step} (3 evals without guarded improvement).", flush=True)
                        stop_early = True
                        break

        if steps_in_epoch == 0:
            raise RuntimeError(f"Zero optimizer steps completed in epoch {epoch} (train_records={len(train_records)})!")

    total_elapsed = time.perf_counter() - t_start
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    tot_stream = sum(stream_tok_by_bucket.values())
    print(
        "Streamed exact token share by bucket:",
        {k: f"{v/max(1,tot_stream)*100:.1f}%" for k, v in sorted(stream_tok_by_bucket.items())},
        flush=True,
    )

    if args.smoke_steps > 0:
        m_smoke = evaluate(student, processor, device, eval_sets, batch_size=8)
        peak_after_eval_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        est_150_min = (total_elapsed / max(1, global_step)) * 150.0 / 60.0
        est_cu = (est_150_min / 60.0) * 2.73
        print(
            f"SMOKE_DONE steps={global_step} train_vram_pk={peak_gb:.2f}GB eval_vram_pk={peak_after_eval_gb:.2f}GB "
            f"sec/step={total_elapsed/max(1,global_step):.2f}s est_150steps={est_150_min:.1f}min (~{est_cu:.2f} CU on L4) "
            f"zh={m_smoke['fleurs_zh_auto']['cer']:.4f}",
            flush=True,
        )
        return 0

    diag_name = f"nano-ft-{args.run_tag}-diag-s{global_step:04d}"
    tt.export_verified_checkpoint(student, locked_s, ckpt_dir / diag_name, orig_keys)
    if best_name is None:
        (ckpt_dir / "BEST_DIR.txt").write_text("NONE\n", encoding="utf-8")
        print(f"NO_GUARDED_BEST_FALLBACK_TO_STOCK [{args.run_tag}] final_step={global_step} diag={diag_name}", flush=True)
    else:
        print(f"DONE [{args.run_tag}] final_step={global_step} elapsed={total_elapsed:.1f}s peak_vram={peak_gb:.2f}GB best={best_name} ({best_score:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
