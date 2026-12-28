<div align="center">

# `cohere-asr-nano-zh-en-fr` (v1)

**面向 `CohereLabs/cohere-transcribe-2.0-nano`（456M）的中文、英文、法语商用安全微调，覆盖中法/中英混读：同家族 2B→Nano 在线 KL 蒸馏、1:1 safetensors 导出与公开基准评测套件**

[English](README.md) · [简体中文](README.zh-CN.md) · [Model Card](MODEL_CARD.md)

[![代码许可: Apache 2.0](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![权重许可: Apache 2.0](https://img.shields.io/badge/Weights-Apache%202.0-blue.svg)](MODEL_CARD.md#license--data-provenance)
[![基座模型: Cohere Nano 456M](https://img.shields.io/badge/Base-Cohere%20Transcribe%202.0%20Nano-000000.svg)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
[![Apple Silicon MLX](https://img.shields.io/badge/Runtime-Apple%20Silicon%20MLX-000000.svg)](https://github.com/ml-explore/mlx)

</div>

---

本仓库提供 **[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)**（456M：24×768 编码器 + 4×1024 解码器）的微调、1:1 原生格式权重导出与公开基准复现代码，目标是降低中法、中英混读音频上的漏词率，同时让 10 ms / 80 ms 词级对齐头保持比特级不变（相对原版强制对齐误差 `0.0 ms`）。

- **模型权重**：[`roydev2023/cohere-asr-nano-zh-en-fr`](https://huggingface.co/roydev2023/cohere-asr-nano-zh-en-fr)（**`Apache-2.0`**；所有训练数据均为 Apache-2.0、CC-BY-4.0 或 CC0-1.0）
- **代码仓库**：[`royisme/cohere-asr-nano-zh-en-fr`](https://github.com/royisme/cohere-asr-nano-zh-en-fr)（**`Apache-2.0`**）

> **适用范围。** 中文、英文、法语，以及 `zh↔fr` / `zh↔en` 混读。法英混读未测试。其余 11 种上游语言只做回归检查（FLEURS 测试集宏平均 5.28% → 5.38%）。**已知退步：** 短于 4 s 的中文在自动语言识别下比原版更差（ASCEND zh <4 s CER 41.51% → 47.18%）；这类片段请指定 `language="zh"`。详见 [Known Limitations](MODEL_CARD.md#known-limitations)。

## 核心技术设计

1. **939/939 原生格式导出（[`export_utils.py`](export_utils.py)）**：逆向还原 `CohereAsrV2` 键名，完整保留 `alignment_tokenizer/`、共享词表与 BatchNorm 统计量，可直接用于 `transformers>=5.27.0` 与 `ninehills/cohere-asr-mlx`。对照原版：774 个张量字节一致，165 个张量有变化（`encoder.layers[19..23]` 与解码器）。
2. **对齐头比特级冻结**：冻结 `encoder.pre_encode`、`encoder.layers[0..18]` 与 `aux_ctc.*`，第 8 层的 80 ms CTC 头和第 18 层的 10 ms 词边界头不变。
3. **只用宽松许可数据的按有效 Token 配平防遗忘配方（[`train.py`](train.py)）**：THCHS-30（Apache-2.0）、Emilia-YODAS zh/en/fr（CC-BY-4.0）、Common Voice 22.0 zh-CN/fr（CC0-1.0）、说话人隔离的 zh↔fr / zh↔en 拼接与同语对照、原版 Nano 自回放、静音与弱语音。150 步内实测 Token 占比（两臂一致）：中文 41.4% · 英文 13.3% · zh↔fr 12.9% · 法语 12.4% · 回放 10.8% · zh↔en 4.9% · 对照 2.1% · 弱语音 2.1% · 静音 0.0%（`train.py` 中的目标值：40 / 12.5 / 13 / 12.5 / 12.5 / 5 / 2 / 静音与弱语音合计 2.5%）。训练集：13,750 条、33.07 小时；说话人隔离 train 476 / dev 27 / replay 118。
4. **同数据流的 CE 与在线 2B KL 两臂 + 50/50 FP32 融合（[`blend_checkpoints.py`](blend_checkpoints.py)）**：两次 150 步训练使用字节一致的数据流（`pairing_hash` 校验）：只用 CE，以及 CE + 来自 `CohereLabs/cohere-transcribe-2.0` 的前向 KL（`T=2.0`，权重 `0.25`）；两者在 FP32 下 50/50 融合。

## 公开基准对照（`transformers 5.27.1` BF16 · 10,000 次 Paired Bootstrap 95% CI）

| 基准 | N · CI 口径 | Stock Nano | **v1** | Cohere 2.0 2B | v1 − Stock (95% CI) | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **AISHELL-1 test**（中文 CER，仅评测） | 7,176 · 20 人 · 按说话人聚类 | 6.93% `[6.36, 7.51]` | **6.66%** `[6.13, 7.19]` | 4.24% `[3.89, 4.59]` | -0.27 pp `[-0.46, -0.12]` | 更好 |
| **FLEURS zh**（CER） | 945 · 按句 | 8.84% `[8.05, 9.68]` | **9.48%** `[8.66, 10.35]` | 6.87% `[6.08, 7.72]` | +0.64 pp `[0.41, 0.88]` | 更差 |
| **FLEURS fr**（WER） | 676 · 按句 | 4.99% `[4.52, 5.49]` | **5.24%** `[4.74, 5.76]` | 3.34% `[2.95, 3.75]` | +0.25 pp `[0.08, 0.44]` | 更差 |
| **FLEURS en**（WER） | 647 · 按句 | 4.70% `[4.23, 5.19]` | **4.80%** `[4.32, 5.31]` | 3.70% `[3.28, 4.13]` | +0.10 pp `[-0.01, 0.23]` | 无显著变化 |
| **FLEURS 14 语宏平均** | 9,911 | 5.48% | **5.63%** | 3.88% | +0.15 pp | — |
| **ASCEND test [zh]**（CER） | 685 · 按句 | 32.41% `[28.39, 36.78]` | **36.59%** `[31.85, 41.70]` | 25.55% `[22.33, 29.01]` | +4.18 pp `[2.42, 6.22]` | 更差 |
| **ASCEND test [mixed]**（MER） | 373 · 按句 | 17.74% `[15.91, 19.68]` | **17.92%** `[16.06, 19.87]` | 12.89% `[11.29, 14.64]` | +0.18 pp `[-0.32, 0.71]` | 无显著变化 |
| **公开合成中法拼接**（MER） | 100 · 20 人 · 按说话人聚类 | 21.81% `[17.02, 28.06]` | **7.26%** `[5.93, 8.81]` | 10.90% `[7.41, 15.57]` | -14.55 pp `[-20.47, -9.85]` | 更好 |
| ↳ 法语部分（WER） | 100 · 20 人 · 按说话人聚类 | 15.17% `[8.30, 25.26]` | **6.61%** `[5.32, 7.99]` | 10.57% `[5.80, 16.90]` | -8.56 pp `[-18.48, -1.84]` | 更好 |

短音频（<4 s），同一套评测：

| 子集 · 设置 | N | Stock Nano | **v1** | Cohere 2.0 2B | v1 − Stock (95% CI) | 结论 | 文字系统错误/缺失的片段占比 (Stock / v1 / 2B) |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 中法合成混读，<4 s，自动语言 (MER) | 80 | 52.38% `[48.44, 56.73]` | **34.03%** `[29.28, 39.71]` | 52.78% `[49.46, 56.19]` | -18.35 pp `[-22.74, -14.04]` | 更好 | 87.5% / **35.0%** / 93.8% |
| ASCEND zh，<4 s，自动语言 (CER) | 629 | 41.51% `[36.58, 47.11]` | **47.18%** `[41.23, 53.87]` | 32.92% `[28.91, 37.41]` | +5.67 pp `[3.20, 8.49]` | 更差 | 26.1% / **31.2%** / 20.4% |
| ASCEND zh，<4 s，指定 language="zh" (CER) | 629 | 17.03% `[14.93, 19.20]` | **17.80%** `[15.65, 20.06]` | 13.10% `[11.30, 15.04]` | +0.77 pp `[0.18, 1.40]` | 更差 | 1.1% / **0.9%** / 0.9% |

- **词级时间戳**（`transformers 5.27.1`，CPU FP32）：11 条片段上，10 ms 词边界头与 80 ms CTC 强制对齐相对原版最大误差 `0.0 ms`，自转写词 0 个未对齐。
- **`verbatim` vs `clean`**（`nyralabs/disfluency_speech_english` test，N=249）：填充词去除 97.0% (134→4)，原版 97.0% (134→4)，2B 97.1% (136→4)；`verbatim` WER 4.11%，原版 4.11%。
- **长录音实测**（M2 Max 32 GB · `q8`；两期未公开的 TTS 合成中法播客（多说话人合成），各跑一次）：`w01d1s4` 11 分钟法语 WER 10.65% → 1.75%（2B 1.92%）；`day01` 10 分钟法语 WER 34.43% → 17.21%（2B 24.18%）；v1 `q8` 内存与速度与原版持平（稳态/峰值 RSS 699 / 702 MB 对 695 / 698 MB；RTFx 290× / 274× 对 258× / 271×；MLX active/peak 490.6/995.7 MB 对 490.6/995.7 MB；预热后单次运行；2B 2343 / 2345 MB）。

14 语种逐语明细、已知限制与数据许可溯源见 [MODEL_CARD.md](MODEL_CARD.md)。

## 仓库内容

- `train.py`：数据清单构建（三方说话人隔离、数据源白名单）、在线 2B→Nano 前向 KL + CE 训练器与防遗忘门控。
- `train_trilingual.py`：`train.py` 导入的公共工具（提示模板、评分、音频处理、Emilia-YODAS 流式读取、FLEURS 加载、检查点导出封装）。
- `export_utils.py`：939 键 BF16 safetensors + `alignment_tokenizer/` 精确导出，兼容 `transformers>=5.27.0` 与 `ninehills/cohere-asr-mlx`。
- `blend_checkpoints.py`：FP32 权重融合（MLX，Apple Silicon），保留冻结的 BatchNorm 统计量与资源子目录。
- `eval/`：评测集构建、BF16 CUDA 评测 worker、MLX 运行器与上表使用的 bootstrap 评分脚本。
- `MODEL_CARD.md`：Hugging Face 模型卡（`Apache-2.0` 权重）。

## 复现训练（单张 CUDA GPU）

```bash
pip install "transformers>=5.27.0" jiwer soundfile librosa "datasets<4.0" safetensors huggingface_hub requests numpy torch
export HF_TOKEN="<有 Emilia-Dataset 访问权限的 HF token>"   # Emilia-Dataset 为受限数据集

# 1. 构建不可变数据清单并锁定模型版本
python3 train.py --data-dir ./data --run-dir ./run_prep --run-tag prep --manifest-only
MSHA=$(cat ./data/MANIFEST_SHA.txt)

# 2. 仅 CE 的一臂（150 步）
python3 train.py --data-dir ./data --run-dir ./run_ce --run-tag ce \
  --expected-manifest-sha "$MSHA" --kl-weight 0.0 --micro-bs 4 --grad-accum 16 --max-steps 150 --eval-every 25 --lr-dec 5e-6 --lr-enc 1e-6

# 3. 在线 2B 前向 KL + CE 的一臂（150 步）
python3 train.py --data-dir ./data --run-dir ./run_kd --run-tag kd \
  --expected-manifest-sha "$MSHA" --kl-weight 0.25 --kl-temp 2.0 --micro-bs 4 --grad-accum 16 --max-steps 150 --eval-every 25 --lr-dec 5e-6 --lr-enc 1e-6

# 4. 50/50 FP32 权重融合（需要 mlx，Apple Silicon）
python3 blend_checkpoints.py --ckpt-a ./run_ce/checkpoints/nano-ft-ce-diag-s0150 --ckpt-b ./run_kd/checkpoints/nano-ft-kd-s0150 --alpha 0.5 --out-dir ./cohere-asr-nano-zh-en-fr
```

每次运行会写出 `<run-dir>/checkpoints/nano-ft-<tag>-diag-s0150`（最后一步），当防遗忘门控在某个评测步通过时，还会写出 `nano-ft-<tag>-sNNNN`（受门控的最佳点，名称见 `BEST_DIR.txt`）。发布权重是 CE 臂第 150 步检查点与 KL 臂第 150 步检查点的 50/50 FP32 融合（CE 臂在 FLEURS zh 门控上没有任何一步通过，因此使用最后一步）。正式训练前可加 `--smoke-steps 20` 预估显存与速度。

**我们的训练：** Colab 上 1 张 A100-SXM4-40GB，全程 72 分钟（采数据、2B 过滤、20 步 smoke、两臂各 150 步），约 11.5 个 Colab 计算单元；KL 臂峰值显存 8.59 GB（CE 臂未记录）。

## 许可协议

本仓库代码与发布的模型权重均采用 **Apache-2.0**（见 [LICENSE](LICENSE)）。训练数据的许可与署名要求见 [MODEL_CARD.md](MODEL_CARD.md#license--data-provenance)。
