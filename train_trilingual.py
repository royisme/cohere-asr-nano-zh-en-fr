#!/usr/bin/env python3
"""Shared helpers for the Cohere Transcribe 2.0 Nano (456M) zh / en / fr fine-tuning recipe in `train.py`.

Contains the prompt template, text normalisation and CER / WER / MER scoring, audio utilities, Emilia-YODAS
streaming, FLEURS loading, speaker-level splitting, length-grouped batching, BatchNorm freezing helpers, and the
verified checkpoint export wrapper (`export_utils.py`).
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import random
import re
import tarfile
import urllib.request
from typing import Any

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from datasets import load_dataset

from export_utils import export_original_checkpoint

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
TEACHER_ID = "CohereLabs/cohere-transcribe-2.0"
SR = 16_000
MAX_SAMPLES = 480_000  # 30.0s hard cap (35 - 5s chunking threshold)
EOS_ID = 3


# ---------------------------------------------------------------------------
# Text & audio helpers
# ---------------------------------------------------------------------------

def render_training_text(processor: Any, transcript: str, language: str | None, mode: str = "verbatim") -> str:
    text_block: dict[str, Any] = {"type": "text", "transcript_mode": mode}
    if language is not None:
        text_block["language"] = language
    messages = [
        {"role": "user", "content": [{"type": "audio"}, text_block]},
        {"role": "assistant", "content": transcript},
    ]
    return processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)


def render_prompt_only(processor: Any, language: str | None, mode: str = "verbatim") -> str:
    text_block: dict[str, Any] = {"type": "text", "transcript_mode": mode}
    if language is not None:
        text_block["language"] = language
    messages = [{"role": "user", "content": [{"type": "audio"}, text_block]}]
    return processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)


def normalize_for_cer(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"[^\w\u4e00-\u9fff\u00c0-\u024f]+", "", t)
    return t


def normalize_for_wer(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"[^\w\u00c0-\u024f'\s]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_cer(refs: list[str], hyps: list[str]) -> float:
    pairs = [(normalize_for_cer(r), normalize_for_cer(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        return 0.0
    return float(jiwer.cer([p[0] for p in pairs], [p[1] for p in pairs]))


def compute_wer(refs: list[str], hyps: list[str]) -> float:
    pairs = [(normalize_for_wer(r), normalize_for_wer(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        return 0.0
    return float(jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs]))


def compute_mixed_mer(refs: list[str], hyps: list[str]) -> float:
    """Mixed Error Rate: CJK characters as single tokens + Latin words as word tokens."""
    def tokenize(s: str) -> str:
        s = s.lower()
        toks = re.findall(r"[\u4e00-\u9fff]|[a-z\u00c0-\u024f0-9']+", s)
        return " ".join(toks)
    pairs = [(tokenize(r), tokenize(h)) for r, h in zip(refs, hyps)]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        return 0.0
    return float(jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs]))


def trim_silence(wav: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    if len(wav) < 800:
        return wav
    trimmed, _ = librosa.effects.trim(wav, top_db=top_db, frame_length=512, hop_length=128)
    return trimmed if len(trimmed) >= 800 else wav


def rms_normalize(wav: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = wav * (target_rms / max(rms, 1e-6))
    peak = float(np.max(np.abs(scaled)) + 1e-9)
    if peak > 0.95:
        scaled = scaled * (0.95 / peak)
    return scaled.astype(np.float32)


def apply_fade(wav: np.ndarray, fade_ms: float = 10.0) -> np.ndarray:
    n = min(int(SR * fade_ms / 1000.0), len(wav) // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def decode_audio_bytes(raw_bytes: bytes) -> np.ndarray | None:
    try:
        wav, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception:
        try:
            wav, orig_sr = librosa.load(io.BytesIO(raw_bytes), sr=SR, mono=True)
            return wav.astype(np.float32)
        except Exception:
            return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if orig_sr != SR:
        wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=SR)
    return wav.astype(np.float32)


# ---------------------------------------------------------------------------
# Data preparation (streaming tar/HF -> local NVMe FLAC + manifest.jsonl)
# ---------------------------------------------------------------------------

def stream_emilia_lang(
    lang: str,
    target_hours: float,
    out_dir: pathlib.Path,
    hf_token: str,
    max_tars: int = 12,
    subdir: str = "Emilia-YODAS",
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Stream Amphion/Emilia-Dataset {subdir}/{LANG}/{LANG}-B0000XX.tar directly with HF token."""
    rng = rng or random.Random(42)
    audio_dir = out_dir / "audio" / f"emilia_{lang.lower()}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {hf_token}", "User-Agent": "cohere-nano-ft/1.0"}

    # Spread across multiple tar shards rather than only taking tar 0.
    shard_indices = list(range(max_tars))
    rng.shuffle(shard_indices)
    records: list[dict[str, Any]] = []
    total_sec = 0.0
    target_sec = target_hours * 3600.0
    per_tar_cap_sec = max(target_sec / max(1, min(len(shard_indices), 12)) * 1.4, 900.0)

    for shard_idx in shard_indices:
        if total_sec >= target_sec:
            break
        tar_name = f"{lang}-B{shard_idx:06d}.tar"
        url = f"https://huggingface.co/datasets/amphion/Emilia-Dataset/resolve/main/{subdir}/{lang}/{tar_name}"
        print(f"  Streaming {subdir}/{lang}/{tar_name} (collected {total_sec/3600:.2f}/{target_hours:.2f}h)...", flush=True)
        tar_sec = 0.0
        pending_audio: dict[str, bytes] = {}
        pending_meta: dict[str, dict[str, Any]] = {}
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                with tarfile.open(fileobj=resp, mode="r|*") as tf:
                    for member in tf:
                        if not member.isfile():
                            continue
                        name = member.name
                        stem, ext = os.path.splitext(name)
                        ext = ext.lower()
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw = fobj.read()
                        if ext in (".mp3", ".wav", ".flac", ".ogg"):
                            pending_audio[stem] = raw
                        elif ext == ".json":
                            try:
                                pending_meta[stem] = json.loads(raw.decode("utf-8"))
                            except Exception:
                                continue
                        else:
                            continue

                        if stem in pending_audio and stem in pending_meta:
                            ab = pending_audio.pop(stem)
                            meta = pending_meta.pop(stem)
                            text = str(meta.get("text") or "").strip()
                            dur = float(meta.get("duration") or 0.0)
                            dnsmos = float(meta.get("dnsmos") or 3.5)
                            spk = str(meta.get("speaker") or f"emilia_{lang}_{shard_idx}_{len(records)}")
                            if not text or dur < 0.8 or dur > 27.5 or dnsmos < 2.8:
                                continue
                            # Basic sanity on char rate
                            if lang == "ZH" and (len(text) / max(dur, 0.5) < 1.0 or len(text) / max(dur, 0.5) > 10.0):
                                continue
                            if lang in ("EN", "FR") and (len(text.split()) / max(dur, 0.5) < 0.6 or len(text.split()) / max(dur, 0.5) > 6.5):
                                continue

                            wav = decode_audio_bytes(ab)
                            if wav is None or len(wav) < int(0.8 * SR) or len(wav) > MAX_SAMPLES:
                                continue
                            actual_dur = len(wav) / SR
                            fname = f"{lang.lower()}_s{shard_idx:03d}_{len(records):06d}.flac"
                            fpath = audio_dir / fname
                            sf.write(str(fpath), wav, SR, format="FLAC", subtype="PCM_16")
                            records.append({
                                "audio_path": str(fpath),
                                "text": text,
                                "language": lang.lower(),
                                "source": f"emilia_{lang.lower()}",
                                "speaker": spk,
                                "duration": round(actual_dur, 3),
                                "kind": "monolingual",
                            })
                            total_sec += actual_dur
                            tar_sec += actual_dur
                            if total_sec >= target_sec or tar_sec >= per_tar_cap_sec:
                                break
        except Exception as e:
            print(f"  WARN Emilia {tar_name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue

    print(f"  Done Emilia {lang}: {len(records)} clips, {total_sec/3600:.2f}h", flush=True)
    return records


def load_fleurs_split(out_dir: pathlib.Path, split: str = "validation", max_per_lang: int = 80) -> dict[str, list[dict[str, Any]]]:
    """Load FLEURS zh/en/fr validation/test sets for fixed dev/test evaluation."""
    lang_map = {"zh": "cmn_hans_cn", "en": "en_us", "fr": "fr_fr"}
    result: dict[str, list[dict[str, Any]]] = {}
    for code, cfg in lang_map.items():
        audio_dir = out_dir / "audio" / f"fleurs_{split}_{code}"
        audio_dir.mkdir(parents=True, exist_ok=True)
        ds = load_dataset("google/fleurs", cfg, split=split)
        items: list[dict[str, Any]] = []
        for idx, row in enumerate(ds):
            if len(items) >= max_per_lang:
                break
            text = str(row.get("raw_transcription") or row.get("transcription") or "").strip()
            if not text:
                continue
            aud = row["audio"]
            wav = np.asarray(aud["array"], dtype=np.float32)
            orig_sr = int(aud["sampling_rate"])
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            if orig_sr != SR:
                wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=SR)
            if len(wav) < int(0.5 * SR) or len(wav) > MAX_SAMPLES:
                continue
            fpath = audio_dir / f"fleurs_{code}_{idx:04d}.flac"
            sf.write(str(fpath), wav, SR, format="FLAC", subtype="PCM_16")
            items.append({
                "audio_path": str(fpath),
                "text": text,
                "language": code,
                "source": f"fleurs_{split}_{code}",
                "duration": round(len(wav) / SR, 3),
                "kind": "eval_mono",
            })
        result[code] = items
        print(f"  Loaded FLEURS {split} {code}: {len(items)} clips", flush=True)
    return result


def split_by_speaker(records: list[dict[str, Any]], dev_ratio: float = 0.05, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_spk.setdefault(str(r.get("speaker", "unknown")), []).append(r)
    spks = sorted(by_spk.keys())
    rng = random.Random(seed)
    rng.shuffle(spks)
    n_dev_spk = max(1, int(len(spks) * dev_ratio))
    dev_spks = set(spks[:n_dev_spk])
    train_out, dev_out = [], []
    for spk, items in by_spk.items():
        (dev_out if spk in dev_spks else train_out).extend(items)
    return train_out, dev_out


# ---------------------------------------------------------------------------
# Teacher (Cohere 2B) quality filter & punctuation distillation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Model setup, training, free-generation eval & export
# ---------------------------------------------------------------------------


def set_all_bn_eval(model: torch.nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            m.eval()


def snapshot_bn_stats(model: torch.nn.Module) -> dict[str, bytes]:
    return {
        n: b.detach().cpu().numpy().tobytes()
        for n, b in model.named_buffers()
        if "running_mean" in n or "running_var" in n
    }


def export_verified_checkpoint(
    model: torch.nn.Module,
    orig_dir: pathlib.Path,
    out_dir: pathlib.Path,
    orig_keys: dict[str, list[int]],
) -> None:
    exported = export_original_checkpoint(model, orig_dir, out_dir)
    assert len(exported) == len(orig_keys), f"Exported count {len(exported)} != {len(orig_keys)}"
    print(f"  Exported & verified checkpoint -> {out_dir} ({len(exported)} tensors OK)", flush=True)


def make_length_grouped_batches(records: list[dict[str, Any]], micro_bs: int, seed: int) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    # Mild jitter around duration for length bucketing while keeping randomness
    ordered = sorted(records, key=lambda r: r["duration"] + rng.uniform(-1.5, 1.5))
    batches = [ordered[i : i + micro_bs] for i in range(0, len(ordered), micro_bs)]
    rng.shuffle(batches)
    return batches


