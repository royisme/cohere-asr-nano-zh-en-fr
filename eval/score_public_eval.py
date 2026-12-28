#!/usr/bin/env python3
"""Exact scoring + 10,000-resample Paired Bootstrap 95% CI for P0 & P1 public benchmarks.

Produces:
  - cohere-nano-ft/eval_results/public_summary.json
  - cohere-nano-ft/eval_results/public_summary.md
"""
from __future__ import annotations

import ctypes
import json
import os
import pathlib
import re
import subprocess
import unicodedata
from collections import defaultdict
from typing import Any

import numpy as np

ROOT = pathlib.Path(os.environ.get("NANO_FT_ROOT", pathlib.Path(__file__).resolve().parent.parent))
DATA_DIR = ROOT / "eval_datasets"
PRED_DIR = ROOT / "eval_results" / "mlx_preds"
OUT_DIR = ROOT / "eval_results"

MODELS = ["stock_nano_q8", "ft_nano_q8", "cohere_2b_q8_q6"]
CER_LANGS = {"zh", "ja", "ko"}
FLEURS_ORDER = ["en", "es", "fr", "de", "it", "pt", "nl", "pl", "el", "ar", "ja", "ko", "vi", "zh"]

_C_LEV_SRC = r"""
#include <stdlib.h>
#include <stdint.h>

int lev_dist(const int32_t *a, int n, const int32_t *b, int m) {
    if (n == 0) return m;
    if (m == 0) return n;
    int32_t *prev = (int32_t *)malloc((size_t)(m + 1) * sizeof(int32_t));
    int32_t *curr = (int32_t *)malloc((size_t)(m + 1) * sizeof(int32_t));
    for (int j = 0; j <= m; j++) prev[j] = j;
    for (int i = 1; i <= n; i++) {
        curr[0] = i;
        int32_t ai = a[i - 1];
        for (int j = 1; j <= m; j++) {
            int cost = (ai == b[j - 1]) ? 0 : 1;
            int d1 = prev[j] + 1;
            int d2 = curr[j - 1] + 1;
            int d3 = prev[j - 1] + cost;
            int best = d1 < d2 ? d1 : d2;
            if (d3 < best) best = d3;
            curr[j] = best;
        }
        int32_t *tmp = prev; prev = curr; curr = tmp;
    }
    int ans = prev[m];
    free(prev);
    free(curr);
    return ans;
}
"""


def _load_c_lev():
    so = pathlib.Path("/tmp/lib_lev_dist_cohere.so")
    if not so.exists():
        c_file = pathlib.Path("/tmp/lib_lev_dist_cohere.c")
        c_file.write_text(_C_LEV_SRC)
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(c_file), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.lev_dist.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.lev_dist.restype = ctypes.c_int
    return lib


_LIB = _load_c_lev()


def lev_tokens(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    vocab: dict[str, int] = {}
    ia = np.array([vocab.setdefault(t, len(vocab)) for t in a], dtype=np.int32)
    ib = np.array([vocab.setdefault(t, len(vocab)) for t in b], dtype=np.int32)
    return int(_LIB.lev_dist(ia.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ia), ib.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(ib)))


def strip_punct_and_norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    # Keep letters, marks, numbers, spaces, apostrophes inside words
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "N", "M"):
            out.append(ch)
        elif ch in ("'", "’"):
            out.append("'")
        else:
            out.append(" ")
    return re.sub(r"\s+", " ", "".join(out)).strip()


def is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF) or (0x3040 <= o <= 0x30FF) or (0xAC00 <= o <= 0xD7AF)


def tokenize_for_lang(text: str, lang: str) -> list[str]:
    norm = strip_punct_and_norm(text)
    if not norm:
        return []
    if lang in CER_LANGS:
        return [ch for ch in norm if not ch.isspace()]
    if lang in ("mixed", "mixed_zh_fr"):
        toks: list[str] = []
        buf: list[str] = []
        for ch in norm:
            if is_cjk(ch):
                if buf:
                    toks.extend("".join(buf).split())
                    buf = []
                toks.append(ch)
            else:
                buf.append(ch)
        if buf:
            toks.extend("".join(buf).split())
        return [t for t in toks if t]
    return [t for t in norm.split() if t]


def split_cjk_latin(text: str) -> tuple[list[str], list[str]]:
    norm = strip_punct_and_norm(text)
    cjk = [ch for ch in norm if is_cjk(ch)]
    lat_str = "".join(" " if is_cjk(ch) else ch for ch in norm)
    lat = [w for w in lat_str.split() if w and any("a" <= c <= "z" or ord(c) >= 0xC0 for c in w)]
    return cjk, lat


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_preds(model: str, suite: str) -> dict[str, dict[str, Any]]:
    recs = load_jsonl(PRED_DIR / model / f"{suite}.jsonl")
    return {r["key"]: r for r in recs}


def paired_bootstrap_ci(
    per_item_by_model: dict[str, list[tuple[int, int]]],
    cluster_ids: list[str] | None,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute micro-averaged error rate + 95% CI per model, and paired delta CIs."""
    models = list(per_item_by_model.keys())
    n_items = len(per_item_by_model[models[0]])
    if n_items == 0:
        return {"n": 0}

    use_clusters = cluster_ids is not None and len({c for c in cluster_ids if c}) >= 5
    num_speakers_obs = len({c for c in (cluster_ids or []) if c}) if cluster_ids is not None else None
    if use_clusters:
        buckets: dict[str, list[int]] = defaultdict(list)
        for i, cid in enumerate(cluster_ids):
            buckets[cid or f"_u_{i}"].append(i)
        keys = sorted(buckets.keys())
        k = len(keys)
        unit_name = "speaker_cluster"
        # Aggregate (dist, ref_n) per cluster
        dist_mat = {m: np.array([sum(per_item_by_model[m][i][0] for i in buckets[ck]) for ck in keys], dtype=np.float64) for m in models}
        ref_arr = np.array([sum(per_item_by_model[models[0]][i][1] for i in buckets[ck]) for ck in keys], dtype=np.float64)
    else:
        k = n_items
        unit_name = "utterance"
        dist_mat = {m: np.array([x[0] for x in per_item_by_model[m]], dtype=np.float64) for m in models}
        ref_arr = np.array([x[1] for x in per_item_by_model[models[0]]], dtype=np.float64)

    rng = np.random.default_rng(seed)
    # Sample cluster indices in chunks to stay memory-light
    boot_rates: dict[str, np.ndarray] = {m: np.empty(n_boot, dtype=np.float64) for m in models}
    chunk = 1000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx = rng.integers(0, k, size=(sz, k))
        ref_sum = np.maximum(ref_arr[idx].sum(axis=1), 1.0)
        for m in models:
            boot_rates[m][start : start + sz] = dist_mat[m][idx].sum(axis=1) / ref_sum

    total_ref = max(float(ref_arr.sum()), 1.0)
    res: dict[str, Any] = {
        "n": n_items,
        "num_clusters": num_speakers_obs,
        "ci_unit": unit_name,
        "total_ref_tokens": int(total_ref),
        "models": {},
        "deltas_pp": {},
    }
    for m in models:
        point = float(dist_mat[m].sum() / total_ref)
        lo, hi = np.percentile(boot_rates[m], [2.5, 97.5])
        res["models"][m] = {
            "rate_pct": round(point * 100.0, 2),
            "ci95_pct": [round(float(lo * 100.0), 2), round(float(hi * 100.0), 2)],
        }
    pairs_delta = [(models[1], models[0])]
    if len(models) >= 3:
        pairs_delta.append((models[1], models[2]))
    for a, b in pairs_delta if len(models) >= 2 else ():
        if a in models and b in models:
            diff_pt = (dist_mat[a].sum() - dist_mat[b].sum()) / total_ref * 100.0
            diff_boot = (boot_rates[a] - boot_rates[b]) * 100.0
            lo, hi = np.percentile(diff_boot, [2.5, 97.5])
            res["deltas_pp"][f"{a}_minus_{b}"] = {
                "diff_pp": round(float(diff_pt), 2),
                "ci95_pp": [round(float(lo), 2), round(float(hi), 2)],
                "significant": bool(lo > 0 or hi < 0),
            }
    return res


FILLER_RE = re.compile(r"\b(uh+|um+|er+|erm|ah+|hmm+)\b", re.IGNORECASE)


def count_fillers_and_repeats(text: str) -> tuple[int, int]:
    norm = strip_punct_and_norm(text)
    fillers = len(FILLER_RE.findall(norm))
    words = norm.split()
    repeats = sum(1 for i in range(1, len(words)) if words[i] == words[i - 1] and len(words[i]) > 1)
    return fillers, repeats


def score_modes() -> dict[str, Any]:
    recs = load_jsonl(DATA_DIR / "nyralabs_disfluency_test" / "manifest.jsonl")
    if not recs:
        return {}
    preds = {m: load_preds(m, "modes") for m in MODELS}
    valid = [r for r in recs if all(f"{r['id']}__verbatim" in preds[m] and f"{r['id']}__clean" in preds[m] for m in MODELS)]
    spks = [r["speaker_id"] for r in valid]

    # Reference filler/repeat counts
    ref_v_fill, ref_v_rep = 0, 0
    ref_c_fill, ref_c_rep = 0, 0
    for r in valid:
        f1, r1 = count_fillers_and_repeats(r["verbatim_text"])
        f2, r2 = count_fillers_and_repeats(r["intended_text"])
        ref_v_fill += f1; ref_v_rep += r1
        ref_c_fill += f2; ref_c_rep += r2

    verb_vs_vref: dict[str, list[tuple[int, int]]] = {m: [] for m in MODELS}
    clean_vs_cref: dict[str, list[tuple[int, int]]] = {m: [] for m in MODELS}
    stats_per_model: dict[str, Any] = {}

    for m in MODELS:
        same_norm = 0
        v_fill = v_rep = c_fill = c_rep = 0
        examples = []
        for r in valid:
            hv = preds[m][f"{r['id']}__verbatim"]["text"]
            hc = preds[m][f"{r['id']}__clean"]["text"]
            rv_toks = tokenize_for_lang(r["verbatim_text"], "en")
            rc_toks = tokenize_for_lang(r["intended_text"], "en")
            hv_toks = tokenize_for_lang(hv, "en")
            hc_toks = tokenize_for_lang(hc, "en")
            verb_vs_vref[m].append((lev_tokens(rv_toks, hv_toks), len(rv_toks)))
            clean_vs_cref[m].append((lev_tokens(rc_toks, hc_toks), len(rc_toks)))
            if hv_toks == hc_toks:
                same_norm += 1
            f1, r1 = count_fillers_and_repeats(hv)
            f2, r2 = count_fillers_and_repeats(hc)
            v_fill += f1; v_rep += r1
            c_fill += f2; c_rep += r2
            if len(examples) < 5 and (f1 > 0 or r1 > 0):
                examples.append({"id": r["id"], "ref_v": r["verbatim_text"], "ref_c": r["intended_text"], "hyp_v": hv, "hyp_c": hc})
        stats_per_model[m] = {
            "verbatim_eq_clean_pct": round(100.0 * same_norm / max(len(valid), 1), 2),
            "verbatim_fillers": v_fill,
            "clean_fillers": c_fill,
            "filler_reduction_pct": round(100.0 * (v_fill - c_fill) / max(v_fill, 1), 1),
            "verbatim_repeats": v_rep,
            "clean_repeats": c_rep,
            "repeat_reduction_pct": round(100.0 * (v_rep - c_rep) / max(v_rep, 1), 1),
            "examples": examples,
        }

    return {
        "n": len(valid),
        "num_speakers": len({s for s in spks if s}),
        "ref_stats": {"verbatim_fillers": ref_v_fill, "verbatim_repeats": ref_v_rep, "intended_fillers": ref_c_fill, "intended_repeats": ref_c_rep},
        "verbatim_wer_vs_verbatim_ref": paired_bootstrap_ci(verb_vs_vref, spks),
        "clean_wer_vs_intended_ref": paired_bootstrap_ci(clean_vs_cref, spks),
        "mode_behavior": stats_per_model,
    }


def script_mismatch(text: str, true_lang: str) -> bool:
    norm = strip_punct_and_norm(text)
    if not norm:
        return True
    cjk_n = sum(1 for c in norm if is_cjk(c))
    lat_n = sum(1 for c in norm if "a" <= c <= "z" or (0xC0 <= ord(c) <= 0x24F))
    other_n = sum(1 for c in norm if not c.isspace() and not c.isdigit() and not is_cjk(c) and not ("a" <= c <= "z" or 0xC0 <= ord(c) <= 0x24F) and c != "'")
    tot = max(cjk_n + lat_n + other_n, 1)
    if true_lang == "zh":
        return (cjk_n / tot) < 0.5
    if true_lang in ("en", "fr"):
        return (lat_n / tot) < 0.7
    if true_lang == "mixed_zh_fr":
        return cjk_n == 0 or lat_n == 0
    return False


def score_short_lid() -> dict[str, Any]:
    preds = {m: load_preds(m, "short_lid") for m in MODELS}
    # Load manifests for reference lookup
    ref_map: dict[str, dict[str, Any]] = {}
    for code in ("zh", "en", "fr"):
        for r in load_jsonl(DATA_DIR / "fleurs_14_test" / f"manifest_{code}.jsonl"):
            ref_map[r["id"]] = r
    for r in load_jsonl(DATA_DIR / "ascend_test" / "manifest.jsonl"):
        ref_map[r["id"]] = r
    for r in load_jsonl(DATA_DIR / "synth_zh_fr_public_test" / "manifest.jsonl"):
        ref_map[r["id"]] = r
    for r in load_jsonl(DATA_DIR / "short_fr_zhfr_test" / "manifest.jsonl"):
        ref_map[r["id"]] = r

    # Group by (subset, dur_bucket, tag)
    all_keys = sorted(set.intersection(*(set(preds[m].keys()) for m in MODELS))) if all(preds[m] for m in MODELS) else []
    buckets: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for k in all_keys:
        p0 = preds[MODELS[0]][k]
        tag = "auto" if p0["language"] is None else "explicit"
        dur = float(p0["duration_s"])
        subset = p0["subset"]
        buckets[(subset, "lt4s", tag)].append(k)
        buckets[(subset, "lt3s" if dur < 3.0 else "3_to_4s", tag)].append(k)

    out: dict[str, Any] = {}
    for (subset, db, tag), keys in sorted(buckets.items()):
        if not keys:
            continue
        per_m: dict[str, list[tuple[int, int]]] = {m: [] for m in MODELS}
        mismatch: dict[str, int] = {m: 0 for m in MODELS}
        spks: list[str] = []
        for k in keys:
            rid = preds[MODELS[0]][k]["id"]
            ref = ref_map[rid]
            tlang = preds[MODELS[0]][k]["true_lang"]
            score_lang = "mixed" if tlang.startswith("mixed") else tlang
            rtoks = tokenize_for_lang(ref["text"], score_lang)
            spks.append(ref.get("speaker_id", ""))
            for m in MODELS:
                hyp = preds[m][k]["text"]
                htoks = tokenize_for_lang(hyp, score_lang)
                per_m[m].append((lev_tokens(rtoks, htoks), len(rtoks)))
                if script_mismatch(hyp, tlang):
                    mismatch[m] += 1
        bstats = paired_bootstrap_ci(per_m, spks if any(spks) else None)
        bstats["script_mismatch_pct"] = {m: round(100.0 * mismatch[m] / len(keys), 2) for m in MODELS}
        out[f"{subset}__{db}__{tag}"] = bstats
    return out


def score_dataset_generic(suite: str, manifest_path: pathlib.Path, lang_override: str | None = None, group_by: str | None = None) -> dict[str, Any]:
    recs = load_jsonl(manifest_path)
    if not recs:
        return {}
    preds = {m: load_preds(m, suite) for m in MODELS}
    valid = [r for r in recs if all(r["id"] in preds[m] for m in MODELS)]
    if not valid:
        return {}

    def eval_group(items: list[dict[str, Any]], forced_lang: str | None = None) -> dict[str, Any]:
        per_m: dict[str, list[tuple[int, int]]] = {m: [] for m in MODELS}
        cjk_m: dict[str, list[tuple[int, int]]] = {m: [] for m in MODELS}
        lat_m: dict[str, list[tuple[int, int]]] = {m: [] for m in MODELS}
        spks = [r.get("speaker_id", "") for r in items]
        is_mixed = False
        for r in items:
            lg = forced_lang or lang_override or r["lang"]
            if lg in ("mixed", "mixed_zh_fr"):
                is_mixed = True
            rtoks = tokenize_for_lang(r["text"], lg)
            rcjk, rlat = split_cjk_latin(r["text"]) if is_mixed else ([], [])
            for m in MODELS:
                hyp = preds[m][r["id"]]["text"]
                htoks = tokenize_for_lang(hyp, lg)
                per_m[m].append((lev_tokens(rtoks, htoks), len(rtoks)))
                if is_mixed:
                    hcjk, hlat = split_cjk_latin(hyp)
                    cjk_m[m].append((lev_tokens(rcjk, hcjk), len(rcjk)))
                    lat_m[m].append((lev_tokens(rlat, hlat), len(rlat)))
        res = paired_bootstrap_ci(per_m, spks if any(spks) else None)
        if is_mixed:
            res["cjk_cer"] = paired_bootstrap_ci(cjk_m, spks if any(spks) else None)
            res["lat_wer"] = paired_bootstrap_ci(lat_m, spks if any(spks) else None)
        return res

    result: dict[str, Any] = {}
    if group_by:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in valid:
            groups[str(r.get(group_by, "all"))].append(r)
        for g, items in sorted(groups.items()):
            result[g] = eval_group(items)
        if suite == "fleurs14":
            # Compute unweighted 14-language macro average (matching Cohere official card)
            langs_present = [l for l in FLEURS_ORDER if l in result]
            if langs_present:
                macro = {}
                for m in MODELS:
                    vals = [result[l]["models"][m]["rate_pct"] for l in langs_present]
                    macro[m] = round(float(np.mean(vals)), 2)
                zh_en_fr = {m: round(float(np.mean([result[l]["models"][m]["rate_pct"] for l in ("zh", "en", "fr") if l in result])), 2) for m in MODELS}
                other11_langs = [l for l in langs_present if l not in ("zh", "en", "fr")]
                other11 = {m: round(float(np.mean([result[l]["models"][m]["rate_pct"] for l in other11_langs])), 2) for m in MODELS} if other11_langs else {}
                result["_macro_14_avg_pct"] = macro
                result["_macro_zh_en_fr_pct"] = zh_en_fr
                result["_macro_other11_pct"] = other11
    else:
        result["all"] = eval_group(valid)
    return result


def main() -> int:
    import argparse
    global PRED_DIR, MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", default=str(PRED_DIR))
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--out-json", default=str(OUT_DIR / "public_summary.json"))
    args = ap.parse_args()
    PRED_DIR = pathlib.Path(args.preds_dir)
    MODELS = list(args.models)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "modes": score_modes(),
        "short_lid": score_short_lid(),
        "ascend": score_dataset_generic("ascend", DATA_DIR / "ascend_test" / "manifest.jsonl", group_by="lang"),
        "aishell1": score_dataset_generic("aishell1", DATA_DIR / "aishell1_test" / "manifest.jsonl", lang_override="zh"),
        "fleurs14": score_dataset_generic("fleurs14", DATA_DIR / "fleurs_14_test" / "manifest.jsonl", group_by="lang"),
        "synth_zh_fr": score_dataset_generic("synth_zh_fr", DATA_DIR / "synth_zh_fr_public_test" / "manifest.jsonl", lang_override="mixed_zh_fr", group_by="subset"),
    }
    out_json = pathlib.Path(args.out_json)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved -> {out_json}")

    # Compact console print
    if summary["modes"] and summary["modes"].get("n", 0) > 0:
        m = summary["modes"]
        print("\n=== P0: verbatim vs clean (nyralabs_disfluency_test) ===")
        print(f"N={m['n']}, speakers={m['num_speakers']}, ref_fillers(v->c)={m['ref_stats']['verbatim_fillers']}->{m['ref_stats']['intended_fillers']}")
        for mod in MODELS:
            vw = m["verbatim_wer_vs_verbatim_ref"]["models"][mod]
            cw = m["clean_wer_vs_intended_ref"]["models"][mod]
            mb = m["mode_behavior"][mod]
            print(f"  {mod:16s} | verb WER={vw['rate_pct']:5.2f}% {vw['ci95_pct']} | clean WER={cw['rate_pct']:5.2f}% {cw['ci95_pct']} | v==c:{mb['verbatim_eq_clean_pct']:5.1f}% | fillers:{mb['verbatim_fillers']}->{mb['clean_fillers']} (-{mb['filler_reduction_pct']}%) | rep:{mb['verbatim_repeats']}->{mb['clean_repeats']}")

    if summary["aishell1"]:
        a = summary["aishell1"]["all"]
        print(f"\n=== P1: AISHELL-1 test (N={a['n']}, speakers={a['num_clusters']}, CI={a['ci_unit']}) ===")
        for mod in MODELS:
            print(f"  {mod:16s}: CER={a['models'][mod]['rate_pct']:5.2f}% {a['models'][mod]['ci95_pct']}")
        print("  deltas:", a["deltas_pp"])

    if summary["ascend"]:
        print("\n=== P1: CAiRE/ASCEND test ===")
        for g, d in summary["ascend"].items():
            if not isinstance(d, dict) or "models" not in d:
                continue
            print(f"  [{g}] N={d['n']}, speakers={d['num_clusters']} ({d['ci_unit']}): " + " | ".join(f"{m}={d['models'][m]['rate_pct']:.2f}%{d['models'][m]['ci95_pct']}" for m in MODELS))
            if "lat_wer" in d:
                print(f"      CJK CER: " + " | ".join(f"{m}={d['cjk_cer']['models'][m]['rate_pct']:.2f}%" for m in MODELS))
                print(f"      LAT WER: " + " | ".join(f"{m}={d['lat_wer']['models'][m]['rate_pct']:.2f}%" for m in MODELS))

    if summary["fleurs14"]:
        f14 = summary["fleurs14"]
        print("\n=== P1: FLEURS 14 languages test ===")
        print("  Macro 14 avg:", f14.get("_macro_14_avg_pct"))
        print("  ZH/EN/FR avg:", f14.get("_macro_zh_en_fr_pct"))
        print("  Other 11 avg:", f14.get("_macro_other11_pct"))
        for lg in FLEURS_ORDER:
            if lg in f14:
                d = f14[lg]
                print(f"  {lg:3s} (N={d['n']:3d}): " + " | ".join(f"{m}={d['models'][m]['rate_pct']:5.2f}%{d['models'][m]['ci95_pct']}" for m in MODELS))

    if summary["synth_zh_fr"]:
        print("\n=== P1: Controlled Synthetic ZH+FR public test ===")
        for g, d in summary["synth_zh_fr"].items():
            print(f"  [{g}] N={d['n']}, zh_speakers={d['num_clusters']}: " + " | ".join(f"{m}={d['models'][m]['rate_pct']:.2f}%{d['models'][m]['ci95_pct']}" for m in MODELS))
            if "lat_wer" in d:
                print(f"      LAT(FR) WER: " + " | ".join(f"{m}={d['lat_wer']['models'][m]['rate_pct']:.2f}%{d['lat_wer']['models'][m]['ci95_pct']}" for m in MODELS))

    if summary["short_lid"]:
        print("\n=== P0: Short-Audio (<4s) Auto LID vs Explicit ===")
        for k, d in summary["short_lid"].items():
            if "__lt4s__" not in k:
                continue
            print(
                f"  {k:34s} N={d['n']:3d}: "
                + " | ".join(
                    f"{m}={d['models'][m]['rate_pct']:5.2f}%(mis={d['script_mismatch_pct'][m]:4.1f}%)"
                    for m in MODELS
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())