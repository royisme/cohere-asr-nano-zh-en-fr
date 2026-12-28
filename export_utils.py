#!/usr/bin/env python3
"""Exact original-format safetensors exporter for CohereAsrV2ForConditionalGeneration.

Maps Hugging Face internal keys back to Cohere's original on-disk checkpoint naming
using the exact forward renaming table from transformers.conversion_mapping, preserving
original tensor names, shapes, and dtypes so both `ninehills/cohere-asr-mlx` and
`transformers.AutoModelForSpeechSeq2Seq.from_pretrained` load the exported directory seamlessly.
"""
from __future__ import annotations

import pathlib
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FORWARD_RENAMINGS: list[tuple[str, str]] = [
    (r"encoder\.pre_encode\.conv\.", r"encoder.subsampler.layers."),
    (r"encoder\.pre_encode\.out\.", r"encoder.subsampler.linear."),
    (r"encoder\.final_norm\.", r"encoder.out_norm."),
    (r"encoder\.(.+)\.self_attn\.linear_q", r"encoder.\1.self_attn.q_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_k", r"encoder.\1.self_attn.k_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_v", r"encoder.\1.self_attn.v_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_out", r"encoder.\1.self_attn.o_proj"),
    (r"\.conv\.batch_norm", r".conv.norm"),
    (r"transf_decoder\._decoder\.embedding\.token_embedding", r"decoder.embed_tokens"),
    (r"transf_decoder\._decoder\.encoder_bridge", r"multi_modal_projector.linear"),
    (r"transf_decoder\._decoder\.final_norm", r"decoder.norm"),
    (r"transf_decoder\._decoder\.layers", r"decoder.layers"),
    (r"decoder\.layers\.(\d+)\.self_norm", r"decoder.layers.\1.input_layernorm"),
    (r"decoder\.layers\.(\d+)\.self_attention", r"decoder.layers.\1.self_attn"),
    (r"decoder\.layers\.(\d+)\.cross_norm", r"decoder.layers.\1.post_attention_layernorm"),
    (r"decoder\.layers\.(\d+)\.cross_attention", r"decoder.layers.\1.encoder_attn"),
    (r"decoder\.layers\.(\d+)\.ffn_norm", r"decoder.layers.\1.final_layernorm"),
    (r"decoder\.layers\.(\d+)\.ffn\.", r"decoder.layers.\1.mlp."),
    (r"aux_ctc\.heads\.(\d+)\.net\.1\.", r"alignment_head.word_timestamp_head.\1."),
    (r"aux_ctc\.boundary_head\.enc_proj\.", r"alignment_head.projector.encoder_projection."),
    (r"aux_ctc\.boundary_head\.sub", r"alignment_head.projector.subframe_embeddings"),
    (r"aux_ctc\.boundary_head\.mel_proj\.", r"alignment_head.projector.mel_projection."),
    (r"aux_ctc\.boundary_head\.blocks\.(\d+)\.norm\.", r"alignment_head.word_boundary_head.blocks.\1.norm."),
    (r"aux_ctc\.boundary_head\.blocks\.(\d+)\.conv\.", r"alignment_head.word_boundary_head.blocks.\1.conv."),
    (r"aux_ctc\.boundary_head\.blocks\.(\d+)\.pw\.", r"alignment_head.word_boundary_head.blocks.\1.pointwise_conv."),
    (r"aux_ctc\.boundary_head\.out\.", r"alignment_head.word_boundary_head.classifier."),
]

COPY_RESOURCE_FILES = (
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
)

COPY_RESOURCE_DIRS = (
    "alignment_tokenizer",
)


def orig_key_to_candidates(orig_key: str) -> list[str]:
    k = orig_key
    for pat, repl in FORWARD_RENAMINGS:
        k = re.sub(pat, repl, k)
    return [f"model.{k}", k]


def export_original_checkpoint(
    model: torch.nn.Module,
    orig_dir: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict[str, tuple[list[int], str]]:
    """Export model weights strictly matching original Nano safetensors keys, shapes, and dtypes."""
    orig_st = orig_dir / "model.safetensors"
    assert orig_st.exists(), f"Original safetensors not found: {orig_st}"

    sd = model.state_dict()
    out_tensors: dict[str, torch.Tensor] = {}
    orig_meta: dict[str, tuple[list[int], str]] = {}
    unmatched: list[str] = []

    with safe_open(str(orig_st), framework="pt", device="cpu") as f:
        for orig_k in f.keys():
            orig_t = f.get_tensor(orig_k)
            orig_meta[orig_k] = (list(orig_t.shape), str(orig_t.dtype))
            matched_tensor = None
            for cand in orig_key_to_candidates(orig_k):
                if cand in sd:
                    matched_tensor = sd[cand]
                    break
            if matched_tensor is None:
                if orig_k.startswith("aux_ctc.") or orig_k.startswith("preprocessor."):
                    # Frozen non-decoder auxiliary buffer not instantiated in HF model: preserve byte-identically.
                    out_tensors[orig_k] = orig_t.contiguous()
                    continue
                unmatched.append(orig_k)
                continue
            assert list(matched_tensor.shape) == list(orig_t.shape), (
                f"Shape mismatch for {orig_k}: exported={list(matched_tensor.shape)} orig={list(orig_t.shape)}"
            )
            out_tensors[orig_k] = matched_tensor.detach().to(device="cpu", dtype=orig_t.dtype).contiguous()

    assert not unmatched, f"Unmatched original keys ({len(unmatched)}): {unmatched[:10]}"

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_dir / "model.safetensors"), metadata={"format": "pt"})

    for fname in COPY_RESOURCE_FILES:
        src = orig_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    for dname in COPY_RESOURCE_DIRS:
        src_dir = orig_dir / dname
        if src_dir.is_dir():
            shutil.copytree(src_dir, out_dir / dname, dirs_exist_ok=True)

    # Hard post-write verification
    exported_meta: dict[str, tuple[list[int], str]] = {}
    with safe_open(str(out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            sl = f.get_slice(k)
            exported_meta[k] = (list(sl.get_shape()), str(sl.get_dtype()))
    assert len(exported_meta) == len(orig_meta), f"Count mismatch: {len(exported_meta)} vs {len(orig_meta)}"
    for k, (shape, _) in orig_meta.items():
        assert k in exported_meta and exported_meta[k][0] == shape, f"Post-write verification failed for {k}"
    return exported_meta
