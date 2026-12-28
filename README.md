<div align="center">

# `cohere-asr-nano-zh-en-fr` (v1)

**Commercial-safe fine-tune of `CohereLabs/cohere-transcribe-2.0-nano` (456M) for Mandarin, English and French, with Chinese–French and Chinese–English code-switching: online 2B→Nano KL distillation, 1:1 safetensors export, and a public benchmark suite**

[English](README.md) · [简体中文](README.zh-CN.md) · [Model Card](MODEL_CARD.md)

[![Code License: Apache 2.0](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![Weights License: Apache 2.0](https://img.shields.io/badge/Weights-Apache%202.0-blue.svg)](MODEL_CARD.md#license--data-provenance)
[![Base Model: Cohere Nano 456M](https://img.shields.io/badge/Base-Cohere%20Transcribe%202.0%20Nano-000000.svg)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
[![Apple Silicon MLX](https://img.shields.io/badge/Runtime-Apple%20Silicon%20MLX-000000.svg)](https://github.com/ml-explore/mlx)

</div>

---

Reproducible fine-tuning, 1:1 original-format safetensors export, and a public evaluation suite for adapting **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)** (456M, 24×768 encoder + 4×1024 decoder) to reduce dropped words on Chinese–French and Chinese–English code-switching audio, while leaving the 10 ms / 80 ms word-alignment heads bit-identical (`0.0 ms` forced-alignment error vs stock).

- **Weights**: [`roydev2023/cohere-asr-nano-zh-en-fr`](https://huggingface.co/roydev2023/cohere-asr-nano-zh-en-fr) (`Apache-2.0`; every training source is Apache-2.0, CC-BY-4.0 or CC0-1.0)
- **Code**: [`royisme/cohere-asr-nano-zh-en-fr`](https://github.com/royisme/cohere-asr-nano-zh-en-fr) (`Apache-2.0`)

> **Scope.** Mandarin, English, French and `zh↔fr` / `zh↔en` code-switching. French–English code-switching is untested. The other 11 upstream languages are a regression check only (FLEURS test macro avg 5.28% → 5.38%). **Known regression:** short (<4 s) Mandarin with automatic language detection is worse than stock (ASCEND zh <4 s CER 41.51% → 47.18%); pass `language="zh"` for such clips. See [Known Limitations](MODEL_CARD.md#known-limitations).

## Recipe Highlights

1. **Exact 1:1 upstream export ([`export_utils.py`](export_utils.py))**: reverses `CohereAsrV2` naming back to all **939/939** original safetensors keys and keeps `alignment_tokenizer/`, tied embeddings and BatchNorm statistics, for drop-in loading in `transformers>=5.27.0` and `ninehills/cohere-asr-mlx`. Against stock: 774 tensors byte-identical, 165 changed (`encoder.layers[19..23]` and the decoder).
2. **Bit-exact alignment heads**: `encoder.pre_encode`, `encoder.layers[0..18]` and `aux_ctc.*` are frozen, so the 80 ms CTC head (layer 8) and the 10 ms word-boundary head (layer 18) are untouched.
3. **Token-balanced anti-forgetting mix with permissive data only ([`train.py`](train.py))**: THCHS-30 (Apache-2.0), Emilia-YODAS zh/en/fr (CC-BY-4.0), Common Voice 22.0 zh-CN/fr (CC0-1.0), speaker-disjoint zh↔fr / zh↔en splices with same-language controls, stock-Nano replay, silence and weak speech. Measured token shares over the 150 steps (identical in both arms): Mandarin 41.4% · EN 13.3% · zh↔fr 12.9% · FR 12.4% · replay 10.8% · zh↔en 4.9% · controls 2.1% · weak speech 2.1% · silence 0.0% (targets in `train.py`: 40 / 12.5 / 13 / 12.5 / 12.5 / 5 / 2 / 2.5% for silence and weak speech together). Training set: 13,750 clips, 33.07 h; speaker-isolated 476 train / 27 dev / 118 replay.
4. **Matched CE and online 2B KL arms, 50/50 FP32 merge ([`blend_checkpoints.py`](blend_checkpoints.py))**: two 150-step runs on a byte-identical data stream (`pairing_hash`-verified): CE-only, and CE + forward KL from `CohereLabs/cohere-transcribe-2.0` (`T=2.0`, weight `0.25`). The two are merged 50/50 in FP32.

## Public Benchmarks (`transformers 5.27.1`, BF16, 10k paired bootstrap 95% CI)

| Benchmark | N · CI unit | Stock Nano | **v1** | Cohere 2.0 2B | v1 − Stock (95% CI) | Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **AISHELL-1 test** (zh CER, eval only) | 7,176 · 20 spk · speaker-cluster | 6.93% `[6.36, 7.51]` | **6.66%** `[6.13, 7.19]` | 4.24% `[3.89, 4.59]` | -0.27 pp `[-0.46, -0.12]` | better |
| **FLEURS zh** (CER) | 945 · utterance | 8.84% `[8.05, 9.68]` | **9.48%** `[8.66, 10.35]` | 6.87% `[6.08, 7.72]` | +0.64 pp `[0.41, 0.88]` | worse |
| **FLEURS fr** (WER) | 676 · utterance | 4.99% `[4.52, 5.49]` | **5.24%** `[4.74, 5.76]` | 3.34% `[2.95, 3.75]` | +0.25 pp `[0.08, 0.44]` | worse |
| **FLEURS en** (WER) | 647 · utterance | 4.70% `[4.23, 5.19]` | **4.80%** `[4.32, 5.31]` | 3.70% `[3.28, 4.13]` | +0.10 pp `[-0.01, 0.23]` | no significant change |
| **FLEURS 14-language macro avg** | 9,911 | 5.48% | **5.63%** | 3.88% | +0.15 pp | — |
| **ASCEND test [zh]** (CER) | 685 · utterance | 32.41% `[28.39, 36.78]` | **36.59%** `[31.85, 41.70]` | 25.55% `[22.33, 29.01]` | +4.18 pp `[2.42, 6.22]` | worse |
| **ASCEND test [mixed]** (MER) | 373 · utterance | 17.74% `[15.91, 19.68]` | **17.92%** `[16.06, 19.87]` | 12.89% `[11.29, 14.64]` | +0.18 pp `[-0.32, 0.71]` | no significant change |
| **Public synthetic zh↔fr** (MER) | 100 · 20 spk · speaker-cluster | 21.81% `[17.02, 28.06]` | **7.26%** `[5.93, 8.81]` | 10.90% `[7.41, 15.57]` | -14.55 pp `[-20.47, -9.85]` | better |
| ↳ French part (WER) | 100 · 20 spk · speaker-cluster | 15.17% `[8.30, 25.26]` | **6.61%** `[5.32, 7.99]` | 10.57% `[5.80, 16.90]` | -8.56 pp `[-18.48, -1.84]` | better |

Short audio (<4 s), same harness:

| Subset · setting | N | Stock Nano | **v1** | Cohere 2.0 2B | v1 − Stock (95% CI) | Result | Wrong/missing-script clips (Stock / v1 / 2B) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| zh↔fr synthetic, <4 s, auto language (MER) | 80 | 52.38% `[48.44, 56.73]` | **34.03%** `[29.28, 39.71]` | 52.78% `[49.46, 56.19]` | -18.35 pp `[-22.74, -14.04]` | better | 87.5% / **35.0%** / 93.8% |
| ASCEND zh, <4 s, auto language (CER) | 629 | 41.51% `[36.58, 47.11]` | **47.18%** `[41.23, 53.87]` | 32.92% `[28.91, 37.41]` | +5.67 pp `[3.20, 8.49]` | worse | 26.1% / **31.2%** / 20.4% |
| ASCEND zh, <4 s, language="zh" (CER) | 629 | 17.03% `[14.93, 19.20]` | **17.80%** `[15.65, 20.06]` | 13.10% `[11.30, 15.04]` | +0.77 pp `[0.18, 1.40]` | worse | 1.1% / **0.9%** / 0.9% |

- **Timestamps (`transformers 5.27.1`, CPU FP32)**: `0.0 ms` max error on both 10 ms boundary and 80 ms CTC forced alignment across 11 clips (0 unaligned self-transcribed words).
- **`verbatim` vs `clean` (`nyralabs/disfluency_speech_english` test, N=249)**: filler removal 97.0% (134→4) vs stock 97.0% (134→4) and 2B 97.1% (136→4); `verbatim` WER 4.11% vs stock 4.11%.
- **Long-form bilingual MLX (`q8`, M2 Max 32 GB; two unreleased TTS-generated zh–fr podcast episodes, single run)**: `w01d1s4` 11 min French WER 10.65% → 1.75% (2B 1.92%); `day01` 10 min French WER 34.43% → 17.21% (2B 24.18%); v1 `q8` memory and speed match stock Nano (steady/peak RSS 699 / 702 MB vs 695 / 698 MB; RTFx 290× / 274× vs 258× / 271×; MLX active/peak 490.6/995.7 MB vs 490.6/995.7 MB; warm single runs; 2B 2343 / 2345 MB).

See [MODEL_CARD.md](MODEL_CARD.md) for the full 14-language FLEURS table, Known Limitations and data provenance.

## Repository Contents

- `train.py`: dataset manifest builder (3-way speaker isolation, source allow-list), online 2B→Nano forward KL + CE trainer, and anti-forgetting gates.
- `train_trilingual.py`: shared helpers (prompt template, scoring, audio utilities, Emilia-YODAS streaming, FLEURS loading, checkpoint export wrapper) imported by `train.py`.
- `export_utils.py`: exact 939-key BF16 safetensors + `alignment_tokenizer/` exporter compatible with `transformers>=5.27.0` and `ninehills/cohere-asr-mlx`.
- `blend_checkpoints.py`: FP32 weight blending (MLX, Apple Silicon) that keeps frozen BatchNorm statistics and resource subdirectories.
- `eval/`: evaluation-set builders, the BF16 CUDA worker, the MLX runner and the bootstrap scorer behind the tables above.
- `MODEL_CARD.md`: Hugging Face model card (`Apache-2.0` weights).

## Reproducing Training (single CUDA GPU)

```bash
pip install "transformers>=5.27.0" jiwer soundfile librosa "datasets<4.0" safetensors huggingface_hub requests numpy torch
export HF_TOKEN="<your_hf_token_with_emilia_access>"   # Emilia-Dataset is gated

# 1. Build the immutable dataset manifest and lock model revisions
python3 train.py --data-dir ./data --run-dir ./run_prep --run-tag prep --manifest-only
MSHA=$(cat ./data/MANIFEST_SHA.txt)

# 2. CE-only arm (150 steps)
python3 train.py --data-dir ./data --run-dir ./run_ce --run-tag ce \
  --expected-manifest-sha "$MSHA" --kl-weight 0.0 --micro-bs 4 --grad-accum 16 --max-steps 150 --eval-every 25 --lr-dec 5e-6 --lr-enc 1e-6

# 3. Online 2B forward KL + CE arm (150 steps)
python3 train.py --data-dir ./data --run-dir ./run_kd --run-tag kd \
  --expected-manifest-sha "$MSHA" --kl-weight 0.25 --kl-temp 2.0 --micro-bs 4 --grad-accum 16 --max-steps 150 --eval-every 25 --lr-dec 5e-6 --lr-enc 1e-6

# 4. 50/50 FP32 weight blend (needs mlx, Apple Silicon)
python3 blend_checkpoints.py --ckpt-a ./run_ce/checkpoints/nano-ft-ce-diag-s0150 --ckpt-b ./run_kd/checkpoints/nano-ft-kd-s0150 --alpha 0.5 --out-dir ./cohere-asr-nano-zh-en-fr
```

Each run writes `<run-dir>/checkpoints/nano-ft-<tag>-diag-s0150` (final step) and, when the anti-forgetting gates pass at an evaluation step, `nano-ft-<tag>-sNNNN` (guarded best; its name is in `BEST_DIR.txt`). The released weights are the 50/50 FP32 blend of the CE arm's step-150 checkpoint and the KL arm's step-150 checkpoint (the CE arm passed no FLEURS zh gate at any evaluation step, so its final step was used). Add `--smoke-steps 20` to profile VRAM and speed before a full run.

**Our run:** one A100-SXM4-40GB on Colab, 72 minutes end to end (data collection, 2B filtering, a 20-step smoke run, both 150-step arms), about 11.5 Colab compute units. KL-arm peak GPU memory 8.59 GB (CE arm: not logged).

## License

Code in this repository and the released model weights are licensed under **Apache-2.0** ([LICENSE](LICENSE)). Training data licenses and attribution are listed in [MODEL_CARD.md](MODEL_CARD.md#license--data-provenance).
