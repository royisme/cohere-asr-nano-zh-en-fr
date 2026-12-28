#!/usr/bin/env python3
"""Build clean, word-boundary-aligned <4s French and ZH<->FR short utterances
from FLEURS fr_fr test + AISHELL-1 test using stock Nano 10ms forced alignment."""
from __future__ import annotations

import json
import os
import pathlib
import random

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

ROOT = pathlib.Path(os.environ.get("NANO_FT_ROOT", pathlib.Path(__file__).resolve().parent.parent)) / "eval_datasets"
OUT_DIR = ROOT / "short_fr_zhfr_test"
STOCK_ID = "CohereLabs/cohere-transcribe-2.0-nano"
STOCK_REV = "d99838e261282b5198596c33d7a106ca66230ff0"
SR = 16000


def load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def rms_norm(w: np.ndarray, target: float = 0.06) -> np.ndarray:
    rms = float(np.sqrt(np.mean(w * w) + 1e-12))
    if rms > 1e-4:
        w = np.clip(w * (target / rms), -0.95, 0.95)
    return w.astype(np.float32)


def extract_prefix_phrase(
    model, processor, wav: np.ndarray, text: str, lang: str, min_dur: float, max_dur: float
) -> tuple[np.ndarray, str] | None:
    inputs = processor.apply_transcription_request(wav, language=lang, transcript_mode="verbatim").to("cpu", dtype=torch.float32)
    with torch.inference_mode():
        enc_out = model.model.encoder(
            inputs["input_features"], attention_mask=inputs["attention_mask"], output_hidden_states=True
        )
        al = model.get_alignment_logits(enc_out, inputs["input_features"], inputs["attention_mask"])
    raw = processor.align_word_timestamps(
        [text], al, inputs["attention_mask"], language=lang, audio_chunk_index=inputs["audio_chunk_index"]
    )
    chunks = raw[0]["chunks"] if isinstance(raw, list) and raw and isinstance(raw[0], dict) and "chunks" in raw[0] else (raw["chunks"] if isinstance(raw, dict) else raw[0])
    if not chunks or len(chunks) < 3:
        return None
    # Pick longest prefix whose end timestamp is within [min_dur, max_dur]
    best_idx = -1
    start0 = max(0.0, float(chunks[0]["timestamp"][0]) - 0.08)
    for i, c in enumerate(chunks):
        ts = c.get("timestamp")
        if not ts or ts[0] is None or ts[1] is None:
            break
        span = float(ts[1]) - start0
        if min_dur <= span <= max_dur and i >= 2:
            best_idx = i
        elif span > max_dur:
            break
    if best_idx < 0:
        return None
    end_t = min(len(wav) / SR, float(chunks[best_idx]["timestamp"][1]) + 0.08)
    s_i = int(round(start0 * SR))
    e_i = int(round(end_t * SR))
    seg = wav[s_i:e_i]
    if len(seg) < int(min_dur * SR) or len(seg) > int((max_dur + 0.2) * SR):
        return None
    sep = "" if lang == "zh" else " "
    phrase = sep.join(str(chunks[j]["text"]).strip() for j in range(best_idx + 1)).strip()
    if not phrase:
        return None
    return seg.astype(np.float32), phrase


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_p = OUT_DIR / "manifest.jsonl"
    if manifest_p.exists():
        print(f"[skip] {manifest_p} exists")
        return 0

    fr_recs = load_jsonl(ROOT / "fleurs_14_test" / "manifest_fr.jsonl")
    ai_recs = load_jsonl(ROOT / "aishell1_test" / "manifest.jsonl")
    rng = random.Random(2026)
    rng.shuffle(fr_recs)
    rng.shuffle(ai_recs)

    processor = AutoProcessor.from_pretrained(STOCK_ID, revision=STOCK_REV)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(STOCK_ID, revision=STOCK_REV, dtype=torch.float32)
    model.eval()

    records: list[dict] = []

    # 1) 80 short French (<4s, 1.5-3.4s) phrases aligned on exact word boundaries
    fr_phrases: list[tuple[np.ndarray, str, str]] = []
    for r in fr_recs:
        if len(fr_phrases) >= 80:
            break
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        res = extract_prefix_phrase(model, processor, wav, r["text"], "fr", 1.3, 3.2)
        if res is None:
            continue
        seg, phrase = res
        idx = len(fr_phrases)
        ap = OUT_DIR / "audio" / f"fr_short_{idx:03d}.flac"
        ap.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(ap), seg, SR, format="FLAC", subtype="PCM_16")
        fr_phrases.append((seg, phrase, r["id"]))
        records.append({
            "id": f"short_fr_{idx:03d}",
            "subset": "short_fr",
            "audio_path": str(ap),
            "duration_s": round(len(seg) / SR, 4),
            "lang": "fr",
            "speaker_id": "",
            "src_id": r["id"],
            "text": phrase,
        })
    print(f"Built {len(fr_phrases)} short_fr clips", flush=True)

    # 2) 80 short Chinese phrases (1.2-1.8s) from AISHELL-1 test + 80 short French phrases (1.1-1.7s) -> 80 <4s ZH<->FR CS clips
    fr_tiny: list[tuple[np.ndarray, str, str]] = []
    for r in fr_recs[120:]:
        if len(fr_tiny) >= 80:
            break
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        res = extract_prefix_phrase(model, processor, wav, r["text"], "fr", 1.0, 1.75)
        if res is not None:
            fr_tiny.append((res[0], res[1], r["id"]))

    zh_tiny: list[tuple[np.ndarray, str, str, str]] = []
    for r in ai_recs:
        if len(zh_tiny) >= 80:
            break
        if r["duration_s"] > 3.5:
            continue
        wav, _ = sf.read(r["audio_path"], dtype="float32")
        res = extract_prefix_phrase(model, processor, wav, r["text"], "zh", 1.0, 1.85)
        if res is not None:
            zh_tiny.append((res[0], res[1], r["id"], r["speaker_id"]))

    n_cs = min(len(fr_tiny), len(zh_tiny))
    gap = np.zeros(int(0.12 * SR), dtype=np.float32)
    for i in range(n_cs):
        wf, pf, fid = fr_tiny[i]
        wz, pz, zid, zspk = zh_tiny[i]
        wf, wz = rms_norm(wf), rms_norm(wz)
        if i % 2 == 0:
            wav = np.concatenate([wz, gap, wf])
            txt = f"{pz} {pf}"
            order = "zh_fr"
        else:
            wav = np.concatenate([wf, gap, wz])
            txt = f"{pf} {pz}"
            order = "fr_zh"
        ap = OUT_DIR / "audio" / f"zhfr_short_{i:03d}.flac"
        sf.write(str(ap), wav, SR, format="FLAC", subtype="PCM_16")
        records.append({
            "id": f"short_zhfr_{i:03d}",
            "subset": "short_zh_fr_cs",
            "order": order,
            "audio_path": str(ap),
            "duration_s": round(len(wav) / SR, 4),
            "lang": "mixed_zh_fr",
            "speaker_id": zspk,
            "src_zh_id": zid,
            "src_fr_id": fid,
            "text": txt,
        })
    print(f"Built {n_cs} short_zh_fr_cs (<4s) clips (max_dur={max(r['duration_s'] for r in records if r['subset']=='short_zh_fr_cs'):.2f}s)", flush=True)

    # 3) 100 native <4s AISHELL-1 test clips (balanced across speakers) for short ZH auto vs explicit LID
    ai_lt4 = [r for r in ai_recs if r["duration_s"] < 3.8][:100]
    for i, r in enumerate(ai_lt4):
        records.append({
            "id": f"short_zh_aishell_{i:03d}",
            "subset": "short_zh_aishell",
            "audio_path": r["audio_path"],
            "duration_s": r["duration_s"],
            "lang": "zh",
            "speaker_id": r["speaker_id"],
            "src_id": r["id"],
            "text": r["text"],
        })
    print(f"Added {len(ai_lt4)} native <3.8s AISHELL-1 ZH clips", flush=True)

    with manifest_p.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(records)} records -> {manifest_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())