#!/usr/bin/env python3
"""
Preset Fit, C++/Python Tier Parity, and Mistral/Ministral HF Compiler Verification.

Verifies:
1. Exact field-by-field parity between `include/archzkp/common/tier_config.hpp` and
   `tools/compile_hf_model.py` (`TIERS`), including all power-of-2 invariants.
2. Exact compiler occupancy and tier fit for all 15 target small-LLM architectures across
   Qwen2.5 (0.5B/1.5B/3B/7B), Qwen3 (0.6B/1.7B/4B/8B), Llama (3.2-1B/3B, 3.1-8B, 2-7B),
   and Mistral/Ministral (Ministral-3-3B, Mistral-7B v0.1/v0.3, Ministral-8B) — confirming
   both positive fit in the designated tier and rejection by strictly smaller tiers.
3. End-to-end HF `.safetensors` compilation + Phase-1 invariant verification for:
   - Mistral v0.1 (`model_type="mistral"`, `sliding_window=4096` without `use_sliding_window`)
   - Mistral v0.3 (`model_type="mistral"`, `sliding_window=null`)
   - Ministral-3 (`model_type="mistral3"`, nested `text_config`, `language_model.model.*` keys,
     non-square `n_q * head_dim != hidden_size`)
   - Ministral-8B (`model_type="mistral"`, mixed `layer_types` full + sliding attention)
"""

from __future__ import annotations

import json
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import compile_hf_model as chm  # noqa: E402


def _parse_cpp_tiers(header_path: Path) -> Dict[str, Dict[str, int]]:
    src = header_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r'if\s*\(\s*id\s*==\s*"([^"]+)"\s*\)\s*\{.*?return\s+TierConfig\{(.*?)\};',
        re.DOTALL,
    )
    field_pat = re.compile(r"/\*(\w+)=\*/\s*(\d+)")
    out: Dict[str, Dict[str, int]] = {}
    for m in pattern.finditer(src):
        tid = m.group(1)
        body = m.group(2)
        fields = {fm.group(1): int(fm.group(2)) for fm in field_pat.finditer(body)}
        out[tid] = fields
    return out


def test_cpp_python_tier_parity() -> None:
    cpp_tiers = _parse_cpp_tiers(REPO_ROOT / "include" / "archzkp" / "common" / "tier_config.hpp")
    expected_ids = {"TINY", "SMALL", "0.5B", "1.5B", "3B", "8B"}
    assert set(cpp_tiers.keys()) == expected_ids, f"C++ tiers mismatch: {set(cpp_tiers.keys())}"
    assert set(chm.TIERS.keys()) == expected_ids, f"Python tiers mismatch: {set(chm.TIERS.keys())}"

    pow2_fields = (
        "S_cap", "D", "R_cap", "I_mm", "N_lin", "B_norm", "G_norm",
        "B_swiglu", "B_rope", "B_attn", "B_emb_max",
    )
    all_fields = pow2_fields + ("T_max", "Q_rep_default")

    for tid in sorted(expected_ids):
        py_t = chm.TIERS[tid]
        cpp_t = cpp_tiers[tid]
        for fname in all_fields:
            py_v = getattr(py_t, fname)
            cpp_v = cpp_t[fname]
            assert py_v == cpp_v, f"Tier {tid}.{fname}: Python={py_v} != C++={cpp_v}"
        for fname in pow2_fields:
            val = getattr(py_t, fname)
            assert chm.is_pow2(val), f"Tier {tid}.{fname}={val} is not power of 2"
        assert py_t.G_norm >= py_t.B_norm, f"Tier {tid}: G_norm < B_norm"
        assert py_t.S_cap <= 65536 and py_t.N_lin <= 65536 and py_t.G_norm <= 65536
        assert py_t.R_cap < (1 << 24) and py_t.T_max < (1 << 24)

    print(f"[PASS] C++/Python tier parity across all {len(expected_ids)} tiers: {sorted(expected_ids)}")


def _exact_model_occupancy(
    L: int, dm: int, dff: int, nq: int, nkv: int, hd: int, vtok: int, has_qk_norm: bool, D: int = 128
) -> Dict[str, int]:
    b_tok = (vtok + D - 1) // D
    b_v = chm.next_pow2(max(b_tok, 1))
    n_dm = (dm + D - 1) // D
    n_ff = (dff + D - 1) // D
    qk_slots = (L * (nq + nkv)) if has_qk_norm else 0
    base_layer_drawers = (
        n_dm + nq + nkv + nkv + (nq + nkv) + nq + n_dm
        + n_dm + n_ff + n_ff + n_ff + n_dm
    )
    n_mid = n_dm + L * base_layer_drawers + qk_slots + n_dm
    s_need = 1 + b_v + n_mid
    emb_blk = n_dm * b_tok
    layer_mm = (
        n_dm * nq + n_dm * nkv + n_dm * nkv
        + nq * n_dm + n_dm * n_ff + n_dm * n_ff + n_ff * n_dm
    )
    i_mm = L * layer_mm + b_tok * n_dm
    r_need = 1 + emb_blk + i_mm
    n_lin = L * (nq + nkv + nkv + n_dm + n_ff + n_ff + n_dm) + b_v
    b_norm = L * (2 * n_dm) + qk_slots + n_dm
    g_norm = L * 2 + qk_slots + 1
    b_swiglu = L * n_ff
    b_rope = L * (nq + nkv)
    b_attn = L * nq
    return {
        "S_cap": s_need,
        "R_cap": r_need,
        "I_mm": i_mm,
        "N_lin": n_lin,
        "B_norm": b_norm,
        "G_norm": g_norm,
        "B_swiglu": b_swiglu,
        "B_rope": b_rope,
        "B_attn": b_attn,
        "B_emb_max": n_dm,
    }


def _fits_tier(occ: Dict[str, int], tier: chm.TierConfig) -> bool:
    return all(occ[k] <= getattr(tier, k) for k in occ)


def test_15_model_preset_fit() -> None:
    # (name, expected_min_tier, L, dm, dff, nq, nkv, hd, vtok, has_qk_norm)
    catalog: List[Tuple[str, str, int, int, int, int, int, int, int, bool]] = [
        ("Qwen2.5-0.5B",   "0.5B", 24,  896,  4864, 14,  2,  64, 151936, False),
        ("Qwen3-0.6B",     "0.5B", 28, 1024,  3072, 16,  8, 128, 151936, True),
        ("Llama-3.2-1B",   "1.5B", 16, 2048,  8192, 32,  8,  64, 128256, False),
        ("Qwen2.5-1.5B",   "1.5B", 28, 1536,  8960, 12,  2, 128, 151936, False),
        ("Qwen3-1.7B",     "1.5B", 28, 2048,  6144, 16,  8, 128, 151936, True),
        ("Qwen2.5-3B",     "3B",   36, 2048, 11008, 16,  2, 128, 151936, False),
        ("Llama-3.2-3B",   "3B",   28, 3072,  8192, 24,  8, 128, 128256, False),
        ("Ministral-3-3B", "3B",   26, 3072,  9216, 32,  8, 128, 131072, False),
        ("Qwen3-4B",       "8B",   36, 2560,  9728, 32,  8, 128, 151936, True),
        ("Llama-2-7B",     "8B",   32, 4096, 11008, 32, 32, 128,  32000, False),
        ("Mistral-7B-v01", "8B",   32, 4096, 14336, 32,  8, 128,  32000, False),
        ("Mistral-7B-v03", "8B",   32, 4096, 14336, 32,  8, 128,  32768, False),
        ("Qwen2.5-7B",     "8B",   28, 3584, 18944, 28,  4, 128, 152064, False),
        ("Llama-3.1-8B",   "8B",   32, 4096, 14336, 32,  8, 128, 128256, False),
        ("Ministral-8B",   "8B",   36, 4096, 12288, 32,  8, 128, 131072, False),
        ("Qwen3-8B",       "8B",   36, 4096, 12288, 32,  8, 128, 151936, True),
    ]
    ladder = ["0.5B", "1.5B", "3B", "8B"]
    for name, exp_tier, L, dm, dff, nq, nkv, hd, vtok, qkn in catalog:
        occ = _exact_model_occupancy(L, dm, dff, nq, nkv, hd, vtok, qkn)
        matched = [t for t in ladder if _fits_tier(occ, chm.TIERS[t])]
        assert matched, f"{name} did not fit ANY tier! occ={occ}"
        assert matched[0] == exp_tier, (
            f"{name}: expected smallest fitting tier {exp_tier}, got {matched[0]} (occ={occ})"
        )
        # Also verify monotonicity: fits every strictly larger tier too (for anonymity-set expansion)
        idx = ladder.index(exp_tier)
        assert matched == ladder[idx:], f"{name}: non-monotone tier fit {matched} vs {ladder[idx:]}"
    print(f"[PASS] All {len(catalog)} target Qwen2.5/Qwen3/Llama/Mistral models fit exact intended tiers monotonically")


def _write_safetensors(path: Path, tensors: Dict[str, np.ndarray]) -> None:
    hdr: Dict[str, object] = {}
    payloads: List[bytes] = []
    off = 0
    for k, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f4")
        raw = a.tobytes()
        hdr[k] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [off, off + len(raw)],
        }
        payloads.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for p in payloads:
            f.write(p)


def _write_fake_hf_mistral(
    mdir: Path,
    *,
    cfg_obj: Dict[str, object],
    prefix: str,
    lm_head_key: Optional[str],
    L: int,
    dm: int,
    dff: int,
    nq: int,
    nkv: int,
    hd: int,
    vocab: int,
) -> None:
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
    tok_obj = {
        "model": {"vocab": {f"tok_{i}": i for i in range(vocab)}},
        "added_tokens": [],
    }
    (mdir / "tokenizer.json").write_text(json.dumps(tok_obj), encoding="utf-8")

    rng = np.random.default_rng(42)
    tensors: Dict[str, np.ndarray] = {
        f"{prefix}embed_tokens.weight": rng.normal(0.0, 0.1, (vocab, dm)).astype(np.float32),
        f"{prefix}norm.weight": rng.uniform(0.8, 1.2, (dm,)).astype(np.float32),
    }
    if lm_head_key is not None:
        tensors[lm_head_key] = rng.normal(0.0, 0.1, (vocab, dm)).astype(np.float32)

    q_out = nq * hd
    kv_out = nkv * hd
    for l_idx in range(L):
        lp = f"{prefix}layers.{l_idx}."
        tensors[lp + "input_layernorm.weight"] = rng.uniform(0.8, 1.2, (dm,)).astype(np.float32)
        tensors[lp + "self_attn.q_proj.weight"] = rng.normal(0.0, 0.1, (q_out, dm)).astype(np.float32)
        tensors[lp + "self_attn.k_proj.weight"] = rng.normal(0.0, 0.1, (kv_out, dm)).astype(np.float32)
        tensors[lp + "self_attn.v_proj.weight"] = rng.normal(0.0, 0.1, (kv_out, dm)).astype(np.float32)
        tensors[lp + "self_attn.o_proj.weight"] = rng.normal(0.0, 0.1, (dm, q_out)).astype(np.float32)
        tensors[lp + "post_attention_layernorm.weight"] = rng.uniform(0.8, 1.2, (dm,)).astype(np.float32)
        tensors[lp + "mlp.gate_proj.weight"] = rng.normal(0.0, 0.1, (dff, dm)).astype(np.float32)
        tensors[lp + "mlp.up_proj.weight"] = rng.normal(0.0, 0.1, (dff, dm)).astype(np.float32)
        tensors[lp + "mlp.down_proj.weight"] = rng.normal(0.0, 0.1, (dm, dff)).astype(np.float32)
    _write_safetensors(mdir / "model.safetensors", tensors)


def test_mistral_hf_compilation() -> None:
    with tempfile.TemporaryDirectory(prefix="archzkp_mistral_test_") as td:
        root = Path(td)

        # 1. Mistral-7B-v0.1 style: sliding_window=64 WITHOUT use_sliding_window
        v01_dir = root / "mistral_v01"
        _write_fake_hf_mistral(
            v01_dir,
            cfg_obj={
                "model_type": "mistral",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "sliding_window": 64,
                "tie_word_embeddings": False,
                "eos_token_id": 2,
            },
            prefix="model.",
            lm_head_key="lm_head.weight",
            L=2, dm=16, dff=32, nq=4, nkv=2, hd=8, vocab=48,
        )
        src_v01 = chm.open_hf_checkpoint_source(v01_dir)
        b_v01 = chm.compile_streaming_model(src_v01, "TINY", shuffle_seed=1)
        act_swa_v01 = b_v01.tables["W_swa"][b_v01.tables["is_real_attn"] == 1]
        assert np.all(act_swa_v01 == 64), f"Expected all-layer SWA=64 for Mistral v0.1, got {act_swa_v01}"

        # 2. Mistral-7B-v0.3 style: sliding_window=null -> full attention (T_max)
        v03_dir = root / "mistral_v03"
        _write_fake_hf_mistral(
            v03_dir,
            cfg_obj={
                "model_type": "mistral",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000000.0,
                "sliding_window": None,
                "tie_word_embeddings": False,
                "eos_token_id": 2,
            },
            prefix="model.",
            lm_head_key="lm_head.weight",
            L=2, dm=16, dff=32, nq=4, nkv=2, hd=8, vocab=48,
        )
        src_v03 = chm.open_hf_checkpoint_source(v03_dir)
        b_v03 = chm.compile_streaming_model(src_v03, "TINY", shuffle_seed=2)
        act_swa_v03 = b_v03.tables["W_swa"][b_v03.tables["is_real_attn"] == 1]
        assert np.all(act_swa_v03 == chm.TIERS["TINY"].T_max), f"Expected full attn for Mistral v0.3, got {act_swa_v03}"

        # 3. Ministral-3-3B multimodal wrapper style: nested text_config + language_model.model.* keys
        #    and non-square n_q * head_dim (4 * 8 = 32 != hidden_size = 24)
        m3_dir = root / "ministral3"
        _write_fake_hf_mistral(
            m3_dir,
            cfg_obj={
                "model_type": "mistral3",
                "text_config": {
                    "model_type": "ministral3",
                    "hidden_size": 24,
                    "intermediate_size": 32,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "hidden_act": "silu",
                    "rms_norm_eps": 1e-5,
                    "rope_theta": 1000000.0,
                    "sliding_window": None,
                    "tie_word_embeddings": True,
                    "eos_token_id": 2,
                },
            },
            prefix="language_model.model.",
            lm_head_key=None,
            L=2, dm=24, dff=32, nq=4, nkv=2, hd=8, vocab=48,
        )
        src_m3 = chm.open_hf_checkpoint_source(m3_dir)
        b_m3 = chm.compile_streaming_model(src_m3, "SMALL", shuffle_seed=3)
        assert b_m3.occupancy["attention_heads"] == 8

        # 4. Ministral-8B style: explicit mixed layer_types (full + sliding_attention)
        m8_dir = root / "ministral8b"
        _write_fake_hf_mistral(
            m8_dir,
            cfg_obj={
                "model_type": "mistral",
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000000.0,
                "sliding_window": 32,
                "layer_types": ["full_attention", "sliding_attention"],
                "tie_word_embeddings": False,
                "eos_token_id": 2,
            },
            prefix="model.",
            lm_head_key="lm_head.weight",
            L=2, dm=16, dff=32, nq=2, nkv=1, hd=8, vocab=48,
        )
        src_m8 = chm.open_hf_checkpoint_source(m8_dir)
        b_m8 = chm.compile_streaming_model(src_m8, "TINY", shuffle_seed=4)
        act_swa_m8 = sorted(b_m8.tables["W_swa"][b_m8.tables["is_real_attn"] == 1].tolist())
        assert act_swa_m8 == [32, 32, chm.TIERS["TINY"].T_max, chm.TIERS["TINY"].T_max], (
            f"Expected mixed SWA [32,32,256,256], got {act_swa_m8}"
        )

        # 5. Synthetic mistral fixture compiles cleanly on TINY
        syn_m = chm.open_synthetic_source("mistral", "TINY", vocab_size=48, eos_token_ids=(1,), seed=77)
        b_syn = chm.compile_streaming_model(syn_m, "TINY", shuffle_seed=5)
        assert b_syn.occupancy["attention_heads"] == 8

    print("[PASS] Mistral v0.1 / v0.3 / Ministral-3 (mistral3 text_config) / Ministral-8B (layer_types) HF compile checks")


def main() -> int:
    test_cpp_python_tier_parity()
    test_15_model_preset_fit()
    test_mistral_hf_compilation()
    print("\nALL PRESET FIT & MISTRAL COMPILER CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
