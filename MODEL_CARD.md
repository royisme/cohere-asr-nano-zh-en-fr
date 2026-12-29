---
language:
- zh
- en
- fr
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0-nano
base_model_relation: finetune
library_name: transformers
pipeline_tag: automatic-speech-recognition
tags:
- automatic-speech-recognition
- speech-to-text
- code-switching
- word-timestamps
- cohere_asr_v2
- mlx
- apple-silicon
datasets:
- urarik/thchs30
- amphion/Emilia-Dataset
- fsicoli/common_voice_22_0
---

# `cohere-asr-nano-zh-en-fr` (v1)

Community fine-tune of **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (456M) for **Mandarin, English and French**, aimed at Chinese–French and Chinese–English code-switching. Weights and code are **Apache-2.0**: every training source is Apache-2.0, CC-BY-4.0 or CC0-1.0 (see [License & Data Provenance](#license--data-provenance)).

What it does well, against the stock Nano on the same harness:

- **Public synthetic zh↔fr splices**: MER 21.81% → **7.26%** (Cohere 2.0 2B: 10.90%).
- **Short (<4 s) zh↔fr clips**: MER 52.38% → **34.03%**; clips that lose one of the two languages 87.5% → **35.0%** (2B: 93.8%).
- **Long zh–fr recording (11 min)**: French WER 10.65% → **1.75%** (2B: 1.92%); two unreleased TTS-generated zh–fr podcast episodes (multi-speaker synthesis), see the long-form section below.
- **Memory and speed match stock Nano** (MLX `q8`, warm single runs): steady/peak RSS 699 / 702 MB vs 695 / 698 MB, RTFx 290× / 274× vs 258× / 271×.
- **Word timestamps unchanged**: forced-alignment error vs stock is **0.0 ms** on both the 10 ms and 80 ms alignment heads.

What it does worse (details in [Known Limitations](#known-limitations)):

- **Short Mandarin with automatic language detection is worse than stock**: ASCEND zh CER 32.41% → 36.59% (+4.18 pp [2.42, 6.22], significant). It all comes from clips shorter than 4 s. For Mandarin clips under about 4 s, pass `language="zh"`.
- FLEURS zh and fr are slightly worse than stock (zh +0.64 pp [0.41, 0.88], fr +0.25 pp [0.08, 0.44]).

> **Scope.** Fine-tuned for Mandarin (`zh`), English (`en`), French (`fr`), and `zh↔fr` / `zh↔en` code-switching. French–English code-switching was not trained or evaluated. The other 11 upstream languages are only a regression check (one line below); we make no claim about them.

---

## Method Summary

The release is a 50/50 FP32 linear weight merge of two matched 150-step runs, both initialised from `CohereLabs/cohere-transcribe-2.0-nano` (revision `d99838e26128`) and fed the identical data stream:

- **Arm A (CE)**: cross-entropy only.
- **Arm B (online 2B KL + CE)**: adds online full-vocabulary forward KL distillation from `CohereLabs/cohere-transcribe-2.0` (revision `e7a14c47621a`; `T=2.0`, weight `0.25`). KL is masked off on silence, on replay clips, and on clips where the teacher disagrees with a human label.
- **Optimisation**: 150 steps, micro-batch 4 × gradient accumulation 16, learning rate `5e-6` (decoder) / `1e-6` (encoder).
- **Frozen**: `encoder.pre_encode`, `encoder.layers[0..18]`, `aux_ctc.*` (the 80 ms CTC head at layer 8 and the 10 ms word-boundary head at layer 18), tied embeddings, and BatchNorm statistics during training. Only `encoder.layers[19..23]` and the 4-layer decoder are updated.
- **Training set**: 13,750 clips, 33.07 h. Speaker-isolated pools: 476 train / 27 dev / 118 replay speakers.
- **Token mix (measured over the 150 steps; identical in both arms, `pairing_hash` identical at all 7 checkpoints)**: Mandarin 41.4% · EN 13.3% · zh↔fr 12.9% · FR 12.4% · stock-Nano replay 10.8% · zh↔en 4.9% · same-language splice controls 2.1% · weak speech 2.1% · silence 0.0%. Targets in `TOKEN_SHARES` in `train.py`: Mandarin 40%, EN 12.5%, zh↔fr 13%, FR 12.5%, replay 12.5%, zh↔en 5%, controls 2%, silence and weak speech 2.5% together. The splices join clips of different speakers from the training pools above.
- **Compute**: one A100-SXM4-40GB on Colab; 72 minutes end to end (data collection, 2B filtering, a 20-step smoke run, and both 150-step arms), about 11.5 Colab compute units. Peak GPU memory of the KL arm: 8.59 GB (CE arm: not logged).
- **Model selection**: FLEURS validation (zh/en/fr), a speaker-disjoint synthetic zh↔fr dev set, a silence set and a weak-speech set gate each evaluation step; no test set was used for selection. No step of the CE arm passed the FLEURS zh gate, so the CE arm's step-150 checkpoint was used. The KL arm's step-150 checkpoint was used as well.
- **Format**: checked against the stock checkpoint: 939 of 939 safetensors keys, identical shapes and dtypes; 774 tensors byte-identical to stock; 165 tensors changed (`encoder.layers[19..23]` and the decoder). The checkpoint loads in `transformers>=5.27.0` and `ninehills/cohere-asr-mlx`.

---

## Public Benchmarks (`transformers 5.27.1`, BF16, 10,000-resample paired bootstrap 95% CI)

All models run through the same harness with `language=None` (automatic language ID) and `transcript_mode="verbatim"`. Exact Levenshtein scoring: CER for zh, WER for other languages, MER for mixed text. "Result" says whether the 95% CI of v1 − Stock excludes zero; for error rates, negative is better.

### 1. Core benchmarks

| Benchmark | N · CI unit | Stock Nano | **v1** | Cohere 2.0 2B | v1 − Stock (95% CI) | Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **AISHELL-1 test** (zh CER, eval only) | 7,176 · 20 spk · speaker-cluster | 6.93% `[6.36, 7.51]` | **6.66%** `[6.13, 7.19]` | 4.24% `[3.89, 4.59]` | -0.27 pp `[-0.46, -0.12]` | better |
| **FLEURS zh** (CER) | 945 · utterance | 8.84% `[8.05, 9.68]` | **9.48%** `[8.66, 10.35]` | 6.87% `[6.08, 7.72]` | +0.64 pp `[0.41, 0.88]` | worse |
| **FLEURS fr** (WER) | 676 · utterance | 4.99% `[4.52, 5.49]` | **5.24%** `[4.74, 5.76]` | 3.34% `[2.95, 3.75]` | +0.25 pp `[0.08, 0.44]` | worse |
| **FLEURS en** (WER) | 647 · utterance | 4.70% `[4.23, 5.19]` | **4.80%** `[4.32, 5.31]` | 3.70% `[3.28, 4.13]` | +0.10 pp `[-0.01, 0.23]` | no significant change |
| **FLEURS 14-language macro avg** | 9,911 | 5.48% | **5.63%** | 3.88% | +0.15 pp | — |
| ↳ the 11 other languages (regression check) | 7,643 | 5.28% | **5.38%** | 3.68% | +0.10 pp | — |
| **ASCEND test [zh]** (CER) | 685 · utterance | 32.41% `[28.39, 36.78]` | **36.59%** `[31.85, 41.70]` | 25.55% `[22.33, 29.01]` | +4.18 pp `[2.42, 6.22]` | worse |
| **ASCEND test [mixed]** (MER) | 373 · utterance | 17.74% `[15.91, 19.68]` | **17.92%** `[16.06, 19.87]` | 12.89% `[11.29, 14.64]` | +0.18 pp `[-0.32, 0.71]` | no significant change |
| ↳ [mixed] Chinese part (CER) | 373 · utterance | 16.22% `[14.22, 18.38]` | **16.62%** `[14.58, 18.80]` | 11.83% `[10.12, 13.75]` | +0.40 pp `[-0.13, 0.97]` | no significant change |
| ↳ [mixed] Latin part (WER) | 373 · utterance | 50.10% `[44.07, 56.85]` | **52.39%** `[45.77, 59.76]` | 34.30% `[29.55, 39.55]` | +2.29 pp `[-0.93, 6.10]` | no significant change |
| **ASCEND test [en]** (WER) | 257 · utterance | 18.82% `[15.97, 21.89]` | **18.98%** `[16.14, 22.05]` | 17.63% `[14.95, 20.43]` | +0.16 pp `[-0.31, 0.68]` | no significant change |
| **Public synthetic zh↔fr** (MER) | 100 · 20 spk · speaker-cluster | 21.81% `[17.02, 28.06]` | **7.26%** `[5.93, 8.81]` | 10.90% `[7.41, 15.57]` | -14.55 pp `[-20.47, -9.85]` | better |
| ↳ Chinese part (CER) | 100 · 20 spk · speaker-cluster | 32.77% `[25.51, 41.45]` | **7.58%** `[5.62, 10.04]` | 12.15% `[7.90, 17.52]` | -25.18 pp `[-33.33, -18.26]` | better |
| ↳ French part (WER) | 100 · 20 spk · speaker-cluster | 15.17% `[8.30, 25.26]` | **6.61%** `[5.32, 7.99]` | 10.57% `[5.80, 16.90]` | -8.56 pp `[-18.48, -1.84]` | better |

*The public synthetic zh↔fr set splices unseen AISHELL-1 test and FLEURS fr_fr test clips (fixed seed 42, speakers disjoint from the fit data). It is synthetic: it is not natural code-switching. There is no public real zh↔fr benchmark in this suite.*

### 2. Full FLEURS 14-language test (N = 9,911, utterance bootstrap)

| Lang | N | Stock Nano | **v1** | Cohere 2.0 2B | v1 − Stock (95% CI) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `en` | 647 | 4.70% `[4.23, 5.19]` | **4.80%** `[4.32, 5.31]` | 3.70% `[3.28, 4.13]` | +0.10 pp `[-0.01, 0.23]` |
| `es` | 908 | 2.93% `[2.62, 3.26]` | **2.96%** `[2.65, 3.29]` | 2.25% `[1.99, 2.52]` | +0.03 pp `[-0.03, 0.10]` |
| `fr` | 676 | 4.99% `[4.52, 5.49]` | **5.24%** `[4.74, 5.76]` | 3.34% `[2.95, 3.75]` | +0.25 pp `[0.08, 0.44]` |
| `de` | 862 | 4.05% `[3.66, 4.46]` | **4.04%** `[3.64, 4.44]` | 2.62% `[2.30, 2.94]` | -0.02 pp `[-0.10, 0.07]` |
| `it` | 865 | 2.08% `[1.83, 2.35]` | **2.11%** `[1.85, 2.38]` | 1.52% `[1.31, 1.74]` | +0.02 pp `[-0.06, 0.12]` |
| `pt` | 919 | 3.79% `[3.35, 4.26]` | **3.94%** `[3.49, 4.42]` | 2.91% `[2.53, 3.32]` | +0.14 pp `[0.03, 0.27]` |
| `nl` | 364 | 5.47% `[4.85, 6.12]` | **5.42%** `[4.79, 6.09]` | 3.98% `[3.46, 4.53]` | -0.05 pp `[-0.18, 0.08]` |
| `pl` | 758 | 5.80% `[5.30, 6.33]` | **5.97%** `[5.45, 6.52]` | 2.89% `[2.46, 3.37]` | +0.17 pp `[0.00, 0.35]` |
| `el` | 650 | 7.76% `[7.18, 8.36]` | **7.89%** `[7.30, 8.49]` | 4.35% `[3.90, 4.82]` | +0.13 pp `[-0.02, 0.27]` |
| `ar` | 428 | 11.14% `[9.88, 12.49]` | **11.37%** `[10.09, 12.73]` | 9.90% `[8.67, 11.23]` | +0.24 pp `[0.02, 0.50]` |
| `ja` | 650 | 4.17% `[3.74, 4.62]` | **4.17%** `[3.74, 4.62]` | 2.29% `[1.94, 2.64]` | -0.01 pp `[-0.08, 0.07]` |
| `ko` | 382 | 4.79% `[3.83, 5.81]` | **5.14%** `[4.12, 6.22]` | 4.11% `[3.18, 5.14]` | +0.35 pp `[0.09, 0.77]` |
| `vi` | 857 | 6.15% `[5.56, 6.76]` | **6.22%** `[5.63, 6.85]` | 3.64% `[3.29, 4.00]` | +0.07 pp `[-0.14, 0.27]` |
| `zh` | 945 | 8.84% `[8.05, 9.68]` | **9.48%** `[8.66, 10.35]` | 6.87% `[6.08, 7.72]` | +0.64 pp `[0.41, 0.88]` |
| **14-lang macro avg** | **9,911** | **5.48%** | **5.63%** | **3.88%** | +0.15 pp |

The 11 languages other than zh/en/fr moved by +0.10 pp on macro average (5.28% → 5.38%). They were not fine-tuned and are only a regression check.

### 3. Short audio (<4 s)

"Wrong/missing-script clips" counts outputs that fail a script check: for zh clips, less than half Chinese characters; for fr clips, less than 70% Latin letters; for zh↔fr clips, output missing either all Chinese characters or all Latin letters (or empty).

| Subset · setting | N | Stock Nano | **v1** | Cohere 2.0 2B | v1 − Stock (95% CI) | Result | Wrong/missing-script clips (Stock / v1 / 2B) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| zh↔fr synthetic, <4 s, auto language (MER) | 80 | 52.38% `[48.44, 56.73]` | **34.03%** `[29.28, 39.71]` | 52.78% `[49.46, 56.19]` | -18.35 pp `[-22.74, -14.04]` | better | 87.5% / **35.0%** / 93.8% |
| ASCEND zh, <4 s, auto language (CER) | 629 | 41.51% `[36.58, 47.11]` | **47.18%** `[41.23, 53.87]` | 32.92% `[28.91, 37.41]` | +5.67 pp `[3.20, 8.49]` | worse | 26.1% / **31.2%** / 20.4% |
| ASCEND zh, <4 s, language="zh" (CER) | 629 | 17.03% `[14.93, 19.20]` | **17.80%** `[15.65, 20.06]` | 13.10% `[11.30, 15.04]` | +0.77 pp `[0.18, 1.40]` | worse | 1.1% / **0.9%** / 0.9% |
| ASCEND zh, ≥4 s, auto language (CER) | 56 | 7.72% `[5.64, 10.05]` | **7.88%** `[5.72, 10.26]` | 5.56% `[3.57, 7.85]` | +0.15 pp `[-0.38, 0.68]` | no significant change | — |
| French, <4 s, auto language (WER) | 80 | 13.29% `[10.58, 16.31]` | **13.41%** `[10.69, 16.46]` | 11.46% `[9.06, 14.23]` | +0.12 pp `[-0.38, 0.62]` | no significant change | 0.0% / **0.0%** / 0.0% |
| AISHELL-1 zh, <4 s, auto language (CER) | 100 | 4.98% `[3.34, 6.79]` | **5.08%** `[3.46, 6.86]` | 3.61% `[2.00, 5.40]` | +0.10 pp `[-0.68, 0.74]` | no significant change | 0.0% / **0.0%** / 0.0% |

---

## Feature & Edge-Case Regression Checks

### 1. Word-level timestamps and forced alignment (`transformers 5.27.1`, CPU FP32)

11 clips: 8 official multi-language samples (en/fr/zh/de/ja) and 3 unreleased TTS-generated zh↔fr / zh↔en clips.

- **10 ms forced alignment (`get_alignment_logits`)**: max absolute error **0.0 ms** vs stock Nano; alignment-logit max tensor difference `0`.
- **80 ms CTC forced alignment (`get_word_timestamp_logits`)**: max absolute error **0.0 ms** vs stock Nano.
- **Self-transcribed 10 ms timestamps**: 0 unaligned words; non-monotonic spans: none; out-of-bounds spans: none.

### 2. `verbatim` vs `clean` mode (`nyralabs/disfluency_speech_english` test, N = 249, 1 speaker, MLX `q8`)

Fine-tuning used `verbatim` transcripts only; `clean` mode behaves like stock.

| Metric (MLX q8, N=249) | Stock Nano | **v1** | Cohere 2.0 2B |
| :--- | :--- | :--- | :--- |
| verbatim WER vs verbatim reference | 4.11% `[3.46, 4.78]` | **4.11%** `[3.46, 4.78]` | 3.69% `[3.11, 4.30]` |
| clean WER vs intended reference | 15.01% `[13.42, 16.74]` | **14.92%** `[13.32, 16.66]` | 14.51% `[12.97, 16.17]` |
| fillers removed in clean mode | 134→4 (−97.0%) | **134→4 (−97.0%)** | 136→4 (−97.1%) |
| repeated words, verbatim→clean | 74→29 | **74→29** | 73→29 |

### 3. Long-form bilingual Chinese–French podcast episodes (TTS-generated, Apple M2 Max 32 GB · `ninehills/cohere-asr-mlx` `q8`)

`w01d1s4` (11 min) and `day01` (10 min) are two unreleased TTS-generated zh–fr podcast episodes (multi-speaker synthesis, with narration prompts). Each is a single run, and there is no confidence interval: treat them as anecdotal. MER = mixed error rate; French WER is the Latin-script part only.

| Model (MLX) | w01d1s4 (11 min): MER · French WER | day01 (10 min): MER · French WER | 5 s silence (chars) | RSS steady / peak (MB) | RTFx (w01d1s4 / day01) |
| :--- | :--- | :--- | ---: | :--- | :--- |
| Stock Nano (q8) | 20.18% · 10.65% | 24.53% · 34.43% | 0 | 695 / 698 | 258× / 271× |
| **v1** (q8) | **15.79%** · **1.75%** | **22.06%** · **17.21%** | 0 | 699 / 702 | 290× / 274× |
| Cohere 2.0 2B (q8-q6) | 16.06% · 1.92% | 20.45% · 24.18% | 0 | 2343 / 2345 | 78× / 72× |

*Memory and speed: same-session single runs after a warm-up load; earlier v1 numbers were taken on a cold first load during another MLX job. The 2B row is an earlier single run. Not a controlled benchmark.*

---

## Known Limitations

- **Short Mandarin with automatic language ID regressed.** ASCEND zh: 32.41% → 36.59% (+4.18 pp [2.42, 6.22], significant). The whole regression is in clips shorter than 4 s with automatic language ID: 41.51% → 47.18% (+5.67 pp [3.20, 8.49]); clips whose output is not mostly Chinese went from 26.1% to 31.2%. Clips of 4 s or longer are unchanged (+0.15 pp [-0.38, 0.68], N = 56), and with `language="zh"` the short-clip gap is 17.03% → 17.80% (+0.77 pp [0.18, 1.40]). Cause: v1 saw only commercially safe data and no in-the-wild spoken Mandarin (no ASCEND, no original Emilia). **Recommendation: pass `language="zh"` for Mandarin clips shorter than about 4 s.**
- **FLEURS zh and fr are slightly worse than stock**: zh +0.64 pp [0.41, 0.88], fr +0.25 pp [0.08, 0.44]; en +0.10 pp [-0.01, 0.23] (not significant).
- **Pure Mandarin and mixed speech remain behind the 2B model.** AISHELL-1 improved over stock (6.93% → 6.66%, -0.27 pp [-0.46, -0.12]) but is still behind 2B (4.24%; v1 − 2B +2.42 pp [2.10, 2.76]). On ASCEND mixed, v1 is not significantly different from stock (+0.18 pp [-0.32, 0.71]) and trails 2B (12.89%; v1 − 2B +5.04 pp [3.97, 6.18]); its Latin-script part is not better than stock either (+2.29 pp [-0.93, 6.10], not significant). The 4-layer decoder has less capacity than the 8-layer 2B decoder.
- **Short zh↔fr clips still lose a language often**: 35.0% of <4 s clips (stock 87.5%, 2B 93.8%).
- **Evidence for code-switching is synthetic splices plus two unreleased TTS-generated podcasts; no real human zh↔fr speech was evaluated.** The zh↔en result uses real ASCEND mixed speech (no significant change vs stock).
- **Chinese punctuation**: upstream SentencePiece NFKC normalisation maps full-width `，` to ASCII `,`, identically to stock Cohere Transcribe 2.0 / Nano.

---

## Usage

### Hugging Face `transformers` (BF16, including 10 ms word timestamps)

```python
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_id = "roydev2023/cohere-asr-nano-zh-en-fr"
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda")

wav, sr = sf.read("bilingual_audio.wav", dtype="float32")
# language=None: automatic language ID. For Mandarin clips shorter than ~4 s, use language="zh".
inputs = processor.apply_transcription_request(wav, language=None, transcript_mode="verbatim").to(model.device, dtype=model.dtype)

with torch.inference_mode():
    outputs = model.generate(**inputs, return_alignment_logits=True)

text = processor.decode(outputs.sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
timestamps = processor.align_word_timestamps(
    [text], outputs.alignment_logits, inputs["attention_mask"],
    language="fr", audio_chunk_index=inputs["audio_chunk_index"],
)
print(text)
```

### Apple Silicon MLX (`ninehills/cohere-asr-mlx`)

```python
from cohere_asr_opt import CohereTranscribeEngine

engine = CohereTranscribeEngine(
    preset="/path/to/cohere-asr-nano-zh-en-fr",
    quant_mode="q8",
)
result, duration_s = engine.transcribe_file(
    "bilingual_audio.mp3",
    language=None,          # or "zh" for short Mandarin clips
    transcript_mode="verbatim",
)
print(result.text)
```

> Note: `cohere-asr-mlx` keys its local `q8` quantization cache by leaf directory name. Use a distinct directory name when switching checkpoints.

---

## License & Data Provenance

Weights are released under **Apache-2.0**. Code and evaluation scripts in [`royisme/cohere-asr-nano-zh-en-fr`](https://github.com/royisme/cohere-asr-nano-zh-en-fr) are also **Apache-2.0**. License labels below are as declared by each dataset's publisher; we did not audit them independently. CC-BY-4.0 sources require attribution: Emilia-YODAS (Amphion) and the FLEURS validation split (Google).

**Fit data (what the weights were trained on):**

| Component | Source | License |
| :--- | :--- | :--- |
| Base weights | `CohereLabs/cohere-transcribe-2.0-nano` (`d99838e26128`) | Apache-2.0 |
| Distillation teacher | `CohereLabs/cohere-transcribe-2.0` (`e7a14c47621a`) | Apache-2.0 |
| Standard Mandarin | THCHS-30 train (OpenSLR SLR18, via `urarik/thchs30`) | Apache-2.0 |
| Mandarin / English / French speech | `amphion/Emilia-Dataset`, `Emilia-YODAS` subset only (zh, en, fr) | CC-BY-4.0 |
| Mandarin / French speech | Common Voice 22.0 `zh-CN` and `fr`, train split (via `fsicoli/common_voice_22_0`) | CC0-1.0 |
| Code-switching, silence, weak speech | built from the clips above (speaker-disjoint splices, same-language controls) | inherits the sources above |
| Replay | stock Nano high-confidence transcripts of held-out clips from the sources above | Apache-2.0 base model output |
| Validation (checkpoint gating, never fitted) | `google/fleurs` validation split, zh/en/fr | CC-BY-4.0 |

The recipe refuses sources outside this allow-list (`ALLOWED_SOURCE_EXACT` / `FORBIDDEN_SOURCE_TOKENS` in `train.py`).

**Evaluation only (never used to fit weights):**

| Set | License |
| :--- | :--- |
| AISHELL-1 test | Apache-2.0 |
| CAiRE/ASCEND test | CC-BY-SA-4.0 |
| FLEURS test (14 languages) | CC-BY-4.0 |
| `nyralabs/disfluency_speech_english` test | Apache-2.0 |
