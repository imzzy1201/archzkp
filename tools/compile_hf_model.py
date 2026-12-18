#!/usr/bin/env python3
"""
ArchZKP Production Offline Compiler (Milestone M1).

Pure Python + NumPy (zero PyTorch / transformers / sentencepiece dependency) compiler
converting HuggingFace `.safetensors` checkpoints (Llama 2/3.1/3.2, Qwen2/2.5, Qwen3,
Mistral/Ministral, SmolLM2), `karpathy/tinyllamas` (`stories260K.bin` + `tok512.bin`), or synthetic
heterogeneous architecture-hiding fixtures (`llama`, `qwen2`, `qwen3`, `mistral`) into canonical
binary `.azkp_tok` (`AZKPTOK1`) and `.azkp_model` (`AZKPMDL1`) container bundles.

Quantization (`Q12.12`), RoPE half-split -> adjacent even/odd pre-interleaving, GQA/SWA
routing, idle `RMSNorm` slot -> idle group routing, deterministic pool shuffling, and
all Phase-1 DAG/pivot/SSA invariants match `archzkp-toy` 100% bit-for-bit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import struct
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# ============================================================================
# 1. Protocol Constants, Tier Configs & Exact Rounding / Norm-Scale Helpers
# ============================================================================

PROTOCOL_VERSION: str = "ARCHZKP-PROD-V3"
AZKP_TOK_MAGIC: bytes = b"AZKPTOK1"
AZKP_MODEL_MAGIC: bytes = b"AZKPMDL1"

INT20_MIN: int = -(1 << 19)       # -524,288
INT20_MAX: int = (1 << 19) - 1    # +524,287
INT24_MIN: int = -(1 << 23)       # -8,388,608
INT24_MAX: int = (1 << 23) - 1    # +8,388,607
NORM_SCALE_MAX_DIM: int = 1 << 15  # 32,768

# Wire element codes in `.azkp_model` (per-table self-describing header)
ELEM_I24_PACKED3: int = 1  # 3-byte signed two's-complement LE (W: int20)
ELEM_I32_LE: int = 2       # 4-byte signed LE (beta, gamma)
ELEM_U32_LE: int = 3       # 4-byte unsigned LE (routing indices, masks, u16/u32 params)
ELEM_U64_LE: int = 4       # 8-byte unsigned LE (eps_scaled, num_scale)

_MAX_SAFETENSORS_HEADER_BYTES: int = 100 * 1024 * 1024
_SAFETENSORS_DTYPE_ITEMSIZE: Dict[str, int] = {
    "F32": 4,
    "F64": 8,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
}


def is_canonical_int(x: object) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def is_pow2(n: int) -> bool:
    return is_canonical_int(n) and int(n) > 0 and (int(n) & (int(n) - 1)) == 0


def next_pow2(n: int) -> int:
    val = int(n)
    if val <= 1:
        return 1
    return 1 << (val - 1).bit_length()


def round_half_floor_scalar(x: float) -> int:
    """Protocol rounding rule: floor(x + 0.5) via exact IEEE-754 remainder."""
    fx = float(x)
    if not math.isfinite(fx):
        raise ValueError(f"Cannot round non-finite float {x}")
    t = math.trunc(fx)
    r = fx - t
    if r >= 0.5:
        return int(t + 1)
    if r < -0.5:
        return int(t - 1)
    return int(t)


def round_half_floor_array(x: np.ndarray) -> np.ndarray:
    """Vectorized exact floor(x + 0.5) -> int64."""
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cannot round non-finite float array")
    t = np.trunc(arr)
    r = arr - t
    out = np.where(r >= 0.5, t + 1.0, np.where(r < -0.5, t - 1.0, t))
    if out.size > 0 and np.any((out < -9223372036854775808.0) | (out >= 9223372036854775808.0)):
        raise OverflowError("Rounded float value exceeds signed int64 range")
    return out.astype(np.int64)


def exact_norm_scale(d: int) -> int:
    """Exact integer round(2^24 * sqrt(d)) == (isqrt(d << 50) + 1) >> 1."""
    di = int(d)
    if di < 1 or di > NORM_SCALE_MAX_DIM:
        raise ValueError(f"Dimension d={d} out of [1, {NORM_SCALE_MAX_DIM}]")
    return (math.isqrt(di << 50) + 1) >> 1


def quantize_int20(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("Cannot quantize non-finite float array to int20")
    bounded = np.clip(arr_f, -256.0, 256.0)
    q = round_half_floor_array(bounded * 4096.0)
    return np.clip(q, INT20_MIN, INT20_MAX).astype(np.int32)


def quantize_int24(arr: np.ndarray) -> np.ndarray:
    arr_f = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("Cannot quantize non-finite float array to int24")
    bounded = np.clip(arr_f, -4096.0, 4096.0)
    q = round_half_floor_array(bounded * 4096.0)
    return np.clip(q, INT24_MIN, INT24_MAX).astype(np.int32)


def pack_int20_to_3bytes(arr_i32: np.ndarray) -> np.ndarray:
    """Pack int20/int24 int32 array into 3-byte two's-complement little-endian uint8 array."""
    a = np.ascontiguousarray(arr_i32, dtype=np.int32)
    u = a.view(np.uint32)
    out = np.empty(a.shape + (3,), dtype=np.uint8)
    out[..., 0] = (u & np.uint32(0xFF)).astype(np.uint8)
    out[..., 1] = ((u >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    out[..., 2] = ((u >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    return out


def unpack_3bytes_to_int32(packed: np.ndarray) -> np.ndarray:
    """Unpack 3-byte two's-complement little-endian uint8 array to signed int32."""
    b0 = packed[..., 0].astype(np.int32)
    b1 = packed[..., 1].astype(np.int32)
    b2 = packed[..., 2].view(np.int8).astype(np.int32)
    return b0 + (b1 << 8) + (b2 << 16)


def compute_eps_scaled(eff_dim: int, eps_rms: float) -> int:
    if eps_rms < 0.0 or not math.isfinite(eps_rms):
        raise ValueError(f"Invalid rms_norm_eps={eps_rms}")
    val = max(1, round_half_floor_scalar(float(eff_dim) * float(1 << 24) * float(eps_rms)))
    if val > (1 << 36):
        raise ValueError(f"eps_scaled={val} exceeds protocol bound 2^36")
    return val


def interleave_head_half_to_evenodd(arr: np.ndarray, head_dim: int, axis: int = 0) -> np.ndarray:
    if head_dim < 2 or (head_dim % 2) != 0:
        raise ValueError(f"head_dim must be an even integer >= 2, got {head_dim}")
    a = np.asarray(arr)
    if a.shape[axis] != head_dim:
        raise ValueError(f"Axis {axis} has size {a.shape[axis]} != head_dim={head_dim}")
    half = head_dim // 2
    perm = np.empty(head_dim, dtype=np.int64)
    perm[0::2] = np.arange(half, dtype=np.int64)
    perm[1::2] = np.arange(half, head_dim, dtype=np.int64)
    return np.take(a, perm, axis=axis)


def deinterleave_head_evenodd_to_half(arr: np.ndarray, head_dim: int, axis: int = 0) -> np.ndarray:
    if head_dim < 2 or (head_dim % 2) != 0:
        raise ValueError(f"head_dim must be an even integer >= 2, got {head_dim}")
    a = np.asarray(arr)
    if a.shape[axis] != head_dim:
        raise ValueError(f"Axis {axis} has size {a.shape[axis]} != head_dim={head_dim}")
    perm = np.concatenate([np.arange(0, head_dim, 2, dtype=np.int64), np.arange(1, head_dim, 2, dtype=np.int64)])
    return np.take(a, perm, axis=axis)


@dataclass(frozen=True)
class TierConfig:
    tier_id: str
    S_cap: int
    D: int
    R_cap: int
    I_mm: int
    N_lin: int
    B_norm: int
    G_norm: int
    B_swiglu: int
    B_rope: int
    B_attn: int
    B_emb_max: int
    T_max: int
    Q_rep_default: int

    @property
    def F_max(self) -> int:
        return 65536 // self.D

    @property
    def C_norm_max(self) -> int:
        return 32768 // self.D


TIERS: Dict[str, TierConfig] = {
    "TINY": TierConfig(
        tier_id="TINY", S_cap=128, D=16, R_cap=2048, I_mm=2048, N_lin=128,
        B_norm=32, G_norm=32, B_swiglu=32, B_rope=16, B_attn=8,
        B_emb_max=16, T_max=256, Q_rep_default=64,
    ),
    "SMALL": TierConfig(
        tier_id="SMALL", S_cap=512, D=16, R_cap=2048, I_mm=2048, N_lin=512,
        B_norm=128, G_norm=128, B_swiglu=64, B_rope=64, B_attn=64,
        B_emb_max=16, T_max=512, Q_rep_default=256,
    ),
    "0.5B": TierConfig(
        tier_id="0.5B", S_cap=8192, D=128, R_cap=65536, I_mm=65536, N_lin=8192,
        B_norm=2048, G_norm=2048, B_swiglu=1024, B_rope=1024, B_attn=512,
        B_emb_max=32, T_max=262144, Q_rep_default=4096,
    ),
    "1.5B": TierConfig(
        tier_id="1.5B", S_cap=16384, D=128, R_cap=131072, I_mm=131072, N_lin=8192,
        B_norm=2048, G_norm=2048, B_swiglu=2048, B_rope=1024, B_attn=512,
        B_emb_max=32, T_max=262144, Q_rep_default=4096,
    ),
    "3B": TierConfig(
        tier_id="3B", S_cap=16384, D=128, R_cap=262144, I_mm=262144, N_lin=16384,
        B_norm=2048, G_norm=2048, B_swiglu=4096, B_rope=2048, B_attn=1024,
        B_emb_max=32, T_max=262144, Q_rep_default=4096,
    ),
    "8B": TierConfig(
        tier_id="8B", S_cap=32768, D=128, R_cap=524288, I_mm=524288, N_lin=16384,
        B_norm=4096, G_norm=4096, B_swiglu=8192, B_rope=2048, B_attn=2048,
        B_emb_max=64, T_max=262144, Q_rep_default=4096,
    ),
}


def get_tier(tier_id: str) -> TierConfig:
    if tier_id not in TIERS:
        raise ValueError(f"Unknown tier_id {tier_id!r}; expected one of {sorted(TIERS)}")
    return TIERS[tier_id]


def build_static_table_schema(t: TierConfig) -> List[Tuple[str, Tuple[int, ...], int]]:
    """Exact 44-table canonical order matching include/archzkp/common/binary_io.hpp."""
    D = t.D
    return [
        ("active_drawer",  (t.S_cap,),        ELEM_U32_LE),
        ("W",              (t.R_cap, D, D),   ELEM_I24_PACKED3),
        ("is_real_emb",    (t.B_emb_max,),    ELEM_U32_LE),
        ("dst_emb",        (t.B_emb_max,),    ELEM_U32_LE),
        ("emb_base",       (t.B_emb_max,),    ELEM_U32_LE),
        ("is_real_mm",     (t.I_mm,),         ELEM_U32_LE),
        ("src_X",          (t.I_mm,),         ELEM_U32_LE),
        ("acc_slot",       (t.I_mm,),         ELEM_U32_LE),
        ("wid",            (t.I_mm,),         ELEM_U32_LE),
        ("is_real_lin",    (t.N_lin,),        ELEM_U32_LE),
        ("dst_lin",        (t.N_lin,),        ELEM_U32_LE),
        ("res_en",         (t.N_lin,),        ELEM_U32_LE),
        ("src_res",        (t.N_lin,),        ELEM_U32_LE),
        ("fanin_lin",      (t.N_lin,),        ELEM_U32_LE),
        ("beta",           (t.N_lin, D),      ELEM_I32_LE),
        ("is_real_norm",   (t.B_norm,),       ELEM_U32_LE),
        ("src_norm",       (t.B_norm,),       ELEM_U32_LE),
        ("dst_norm",       (t.B_norm,),       ELEM_U32_LE),
        ("grp_id",         (t.B_norm,),       ELEM_U32_LE),
        ("valid_norm_col", (t.B_norm, D),     ELEM_U32_LE),
        ("gamma",          (t.B_norm, D),     ELEM_I32_LE),
        ("b_grp",          (t.G_norm,),       ELEM_U32_LE),
        ("pivot_norm",     (t.G_norm,),       ELEM_U32_LE),
        ("count_norm",     (t.G_norm,),       ELEM_U32_LE),
        ("eff_dim",        (t.G_norm,),       ELEM_U32_LE),
        ("m_dim",          (t.G_norm,),       ELEM_U32_LE),
        ("eps_scaled",     (t.G_norm,),       ELEM_U64_LE),
        ("num_scale",      (t.G_norm,),       ELEM_U64_LE),
        ("is_real_rope",   (t.B_rope,),       ELEM_U32_LE),
        ("src_rope",       (t.B_rope,),       ELEM_U32_LE),
        ("dst_rope",       (t.B_rope,),       ELEM_U32_LE),
        ("rope_amp",       (t.B_rope,),       ELEM_U32_LE),
        ("Omega",          (t.B_rope, D // 2), ELEM_U32_LE),
        ("is_real_swiglu", (t.B_swiglu,),     ELEM_U32_LE),
        ("src_gate",       (t.B_swiglu,),     ELEM_U32_LE),
        ("src_up",         (t.B_swiglu,),     ELEM_U32_LE),
        ("dst_swiglu",     (t.B_swiglu,),     ELEM_U32_LE),
        ("is_real_attn",   (t.B_attn,),       ELEM_U32_LE),
        ("src_Q",          (t.B_attn,),       ELEM_U32_LE),
        ("src_K",          (t.B_attn,),       ELEM_U32_LE),
        ("src_V",          (t.B_attn,),       ELEM_U32_LE),
        ("dst_O",          (t.B_attn,),       ELEM_U32_LE),
        ("q_scale",        (t.B_attn,),       ELEM_U32_LE),
        ("W_swa",          (t.B_attn,),       ELEM_U32_LE),
    ]


# ============================================================================
# 2. Public Tokenizer Spec & Binary Serialization (.azkp_tok)
# ============================================================================

@dataclass(frozen=True)
class PublicTokenizerSpec:
    V_tok: int
    D: int
    B_tok: int
    B_V: int
    V_pad: int
    valid_vocab: np.ndarray  # uint8 0/1 (V_pad,)
    is_eos: np.ndarray       # uint8 0/1 (V_pad,)

    @classmethod
    def from_vocab(
        cls,
        V_tok: int,
        D: int,
        eos_token_ids: Sequence[int],
        valid_token_mask: Optional[Sequence[int] | np.ndarray] = None,
    ) -> "PublicTokenizerSpec":
        if not is_canonical_int(V_tok) or int(V_tok) < 2:
            raise ValueError(f"V_tok must be >= 2, got {V_tok!r}")
        if not is_pow2(D):
            raise ValueError(f"D must be power of 2, got {D!r}")
        v_tok = int(V_tok)
        d = int(D)
        b_tok = (v_tok + d - 1) // d
        b_v = next_pow2(max(b_tok, 1))
        v_pad = b_v * d

        valid = np.zeros(v_pad, dtype=np.uint8)
        if valid_token_mask is None:
            valid[:v_tok] = 1
        else:
            m = np.asarray(valid_token_mask)
            if m.ndim != 1 or m.shape[0] != v_tok:
                raise ValueError(f"valid_token_mask shape {m.shape} != ({v_tok},)")
            if not np.all((m == 0) | (m == 1)):
                raise ValueError("valid_token_mask must contain only 0/1")
            valid[:v_tok] = m.astype(np.uint8)

        eos = np.zeros(v_pad, dtype=np.uint8)
        for eid in eos_token_ids:
            if not is_canonical_int(eid):
                raise TypeError(f"EOS token ID must be int, got {eid!r}")
            ei = int(eid)
            if ei < 0 or ei >= v_tok or valid[ei] != 1:
                raise ValueError(f"Invalid EOS token ID {ei} for V_tok={v_tok}")
            eos[ei] = 1
        if not np.any(eos[:v_tok] == 1):
            raise ValueError("At least one valid EOS token is required")
        if not np.any((valid[:v_tok] == 1) & (eos[:v_tok] == 0)):
            raise ValueError("At least one valid non-EOS token is required")

        return cls(
            V_tok=v_tok, D=d, B_tok=b_tok, B_V=b_v, V_pad=v_pad,
            valid_vocab=valid, is_eos=eos,
        )

    def validate_for_tier(self, tier: TierConfig) -> None:
        if self.D != tier.D:
            raise ValueError(f"Tokenizer D={self.D} != tier D={tier.D}")
        if not (tier.S_cap > 1 + self.B_V):
            raise ValueError(f"Tier S_cap={tier.S_cap} must exceed 1 + B_V={1 + self.B_V}")
        if not (self.B_tok < tier.R_cap):
            raise ValueError(f"Tokenizer B_tok={self.B_tok} must be < R_cap={tier.R_cap}")

    def digest(self) -> bytes:
        """Exact BLAKE2b-256 matching archzkp-toy PublicTokenizerSpec.digest()."""
        h = hashlib.blake2b(digest_size=32, person=b"ARCHZKP_TOK_V1")
        for val in (self.V_tok, self.D, self.B_tok, self.B_V, self.V_pad):
            h.update(int(val).to_bytes(8, "little", signed=False))
        h.update(np.packbits(self.valid_vocab, bitorder="little").tobytes())
        h.update(np.packbits(self.is_eos, bitorder="little").tobytes())
        return h.digest()

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        dig = self.digest()
        with open(p, "wb") as f:
            f.write(AZKP_TOK_MAGIC)
            f.write(struct.pack("<5I", self.V_tok, self.D, self.B_tok, self.B_V, self.V_pad))
            f.write(np.ascontiguousarray(self.valid_vocab, dtype=np.uint8).tobytes())
            f.write(np.ascontiguousarray(self.is_eos, dtype=np.uint8).tobytes())
            f.write(dig)


# ============================================================================
# 3. RoPE & Sliding-Window Helpers (Exact Match to archzkp-toy)
# ============================================================================

def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _parse_positive_finite_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Invalid boolean {name}={val!r}; expected finite positive float")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}={val!r}; expected finite positive float") from exc
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"Invalid {name}={val!r}; expected finite positive float")
    return f


def compute_static_rope_omega_and_amp(
    head_dim: int,
    D_tile: int,
    rope_theta: float,
    rope_type: str = "default",
    rope_scaling: Optional[Dict[str, Any]] = None,
    max_position_embeddings: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    if head_dim < 2 or (head_dim % 2) != 0 or head_dim > D_tile:
        raise ValueError(f"Invalid head_dim={head_dim} for D={D_tile}")
    rtype = str(rope_type or "default").lower()
    if rope_scaling is not None:
        rtype = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or rtype).lower()

    if rtype in ("dynamic", "longrope", "ntk-by-parts-dynamic"):
        raise ValueError(f"Unsupported length-dependent RoPE type {rtype!r}")
    if rtype not in ("default", "linear", "llama3", "yarn"):
        raise ValueError(f"Unsupported rope_type {rtype!r}")

    rope_theta = _parse_positive_finite_float(rope_theta, "rope_theta")
    half = head_dim // 2
    m_idx = np.arange(half, dtype=np.float64)
    base_inv_freq = 1.0 / (float(rope_theta) ** ((2.0 * m_idx) / float(head_dim)))
    amp = 1.0

    if rtype == "default":
        inv_freq = base_inv_freq
    elif rtype == "linear":
        if not rope_scaling or "factor" not in rope_scaling:
            raise ValueError("linear RoPE requires rope_scaling['factor']")
        factor = float(rope_scaling["factor"])
        if not (math.isfinite(factor) and factor > 0.0):
            raise ValueError(f"Invalid linear RoPE factor={factor}")
        inv_freq = base_inv_freq / factor
    elif rtype == "llama3":
        if not rope_scaling:
            raise ValueError("llama3 RoPE requires rope_scaling parameters")
        factor = float(rope_scaling["factor"])
        low_freq_factor = float(rope_scaling.get("low_freq_factor", 1.0))
        high_freq_factor = float(rope_scaling.get("high_freq_factor", 4.0))
        old_ctx = float(rope_scaling["original_max_position_embeddings"])
        if not (math.isfinite(factor) and factor > 0.0):
            raise ValueError(f"Invalid llama3 RoPE factor={factor}")
        if not (math.isfinite(low_freq_factor) and low_freq_factor > 0.0 and
                math.isfinite(high_freq_factor) and high_freq_factor > low_freq_factor):
            raise ValueError(
                f"Invalid llama3 RoPE freq factors: low={low_freq_factor}, high={high_freq_factor} "
                f"(require 0 < low_freq_factor < high_freq_factor)"
            )
        if not (math.isfinite(old_ctx) and old_ctx > 0.0):
            raise ValueError(f"Invalid llama3 original_max_position_embeddings={old_ctx}")
        low_freq_wavelen = old_ctx / low_freq_factor
        high_freq_wavelen = old_ctx / high_freq_factor
        wavelen = (2.0 * math.pi) / base_inv_freq
        inv_llama = np.where(wavelen > low_freq_wavelen, base_inv_freq / factor, base_inv_freq)
        smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed = (1.0 - smooth) * (base_inv_freq / factor) + smooth * base_inv_freq
        is_med = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
        inv_freq = np.where(is_med, smoothed, inv_llama)
    elif rtype == "yarn":
        if not rope_scaling:
            raise ValueError("yarn RoPE requires rope_scaling parameters")
        factor = float(rope_scaling["factor"])
        if not (math.isfinite(factor) and factor > 0.0):
            raise ValueError(f"Invalid YaRN factor={factor}")
        if not (math.isfinite(float(rope_theta)) and float(rope_theta) > 1.0):
            raise ValueError(f"Invalid YaRN rope_theta={rope_theta} (must be > 1.0)")
        raw_orig_max = rope_scaling.get("original_max_position_embeddings")
        if raw_orig_max is None:
            raw_orig_max = max_position_embeddings
        if raw_orig_max is None or isinstance(raw_orig_max, (bool, np.bool_)):
            raise ValueError(
                "YaRN RoPE requires original_max_position_embeddings in rope_scaling "
                "or top-level max_position_embeddings"
            )
        orig_max = float(raw_orig_max)
        beta_fast = float(rope_scaling.get("beta_fast", 32.0))
        beta_slow = float(rope_scaling.get("beta_slow", 1.0))
        if not (math.isfinite(orig_max) and orig_max > 0.0 and
                math.isfinite(beta_fast) and beta_fast > 0.0 and
                math.isfinite(beta_slow) and beta_slow > 0.0):
            raise ValueError(f"Invalid YaRN parameters orig_max={orig_max}, beta_fast={beta_fast}, beta_slow={beta_slow}")
        mscale = float(rope_scaling.get("mscale", 1.0))
        mscale_all_dim = float(rope_scaling.get("mscale_all_dim", 0.0))

        def find_correction_dim(num_rot: float) -> float:
            return (head_dim * math.log(orig_max / (num_rot * 2.0 * math.pi))) / (2.0 * math.log(float(rope_theta)))

        low = max(math.floor(find_correction_dim(beta_fast)), 0)
        high = min(math.ceil(find_correction_dim(beta_slow)), head_dim - 1)
        if low == high:
            high += 0.001
        ramp = np.clip((m_idx - low) / (high - low), 0.0, 1.0)
        inv_freq = (base_inv_freq / factor) * ramp + base_inv_freq * (1.0 - ramp)
        explicit_attn_factor = rope_scaling.get("attention_factor")
        if explicit_attn_factor is not None:
            if isinstance(explicit_attn_factor, (bool, np.bool_)):
                raise ValueError(f"Invalid YaRN attention_factor={explicit_attn_factor!r}")
            amp = float(explicit_attn_factor)
            if not math.isfinite(amp) or amp <= 0.0:
                raise ValueError(f"Invalid YaRN attention_factor={explicit_attn_factor!r}")
        else:
            amp = _yarn_get_mscale(factor, mscale) / _yarn_get_mscale(factor, mscale_all_dim)

    amp_q12 = round_half_floor_scalar(4096.0 * amp)
    if amp_q12 < 0 or amp_q12 >= 65536:
        raise ValueError(f"Quantized RoPE amplitude {amp_q12} outside [0, 65536)")

    two32 = 1 << 32
    omega_active = np.array(
        [round_half_floor_scalar(float(two32) * float(f) / (2.0 * math.pi)) % two32 for f in inv_freq],
        dtype=np.uint32,
    )
    omega_padded = np.zeros(D_tile // 2, dtype=np.uint32)
    omega_padded[:half] = omega_active
    return omega_padded, amp_q12


def normalize_layer_window_widths(
    arch_type: str,
    num_layers: int,
    tier: TierConfig,
    use_sliding_window: bool = False,
    sliding_window: Optional[int] = None,
    max_window_layers: Optional[int] = None,
    layer_types: Optional[Sequence[str]] = None,
) -> List[int]:
    if layer_types is not None:
        if len(layer_types) != num_layers:
            raise ValueError(f"layer_types length {len(layer_types)} != num_layers={num_layers}")
        ltypes = [str(x) for x in layer_types]
    elif use_sliding_window:
        if sliding_window is None or not is_canonical_int(sliding_window) or int(sliding_window) < 1:
            raise ValueError(f"use_sliding_window=True requires positive int sliding_window, got {sliding_window!r}")
        if max_window_layers is not None:
            if not is_canonical_int(max_window_layers) or int(max_window_layers) < 0:
                raise ValueError(f"Invalid max_window_layers={max_window_layers!r}")
            mwl = int(max_window_layers)
        elif str(arch_type).lower() in ("qwen2", "qwen2.5", "qwen3"):
            mwl = 28
        elif str(arch_type).lower() in ("mistral", "mistral3", "ministral", "ministral3"):
            mwl = 0
        else:
            raise ValueError(f"use_sliding_window=True without layer_types or max_window_layers for {arch_type!r}")
        ltypes = ["sliding_attention" if l >= mwl else "full_attention" for l in range(num_layers)]
    else:
        ltypes = ["full_attention"] * num_layers

    widths: List[int] = []
    for l, lt in enumerate(ltypes):
        if lt == "full_attention":
            widths.append(tier.T_max)
        elif lt == "sliding_attention":
            if sliding_window is None or not is_canonical_int(sliding_window) or int(sliding_window) < 1:
                raise ValueError(f"Layer {l} sliding_attention requires valid sliding_window")
            widths.append(min(int(sliding_window), tier.T_max))
        else:
            raise ValueError(f"Unknown layer_type {lt!r} at layer {l}")
    return widths


# ============================================================================
# 4. Streaming / Lazy Multi-Shard `.safetensors` Reader (Pure NumPy)
# ============================================================================

def _decode_safetensor_bytes(raw: memoryview, dtype_str: str, shape: Tuple[int, ...]) -> np.ndarray:
    if dtype_str == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(shape).astype(np.float32, copy=True)
    if dtype_str == "F64":
        return np.frombuffer(raw, dtype="<f8").reshape(shape).astype(np.float64, copy=True)
    if dtype_str == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32, copy=True)
    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << np.uint32(16)
        return u32.view(np.float32).reshape(shape).copy()
    if dtype_str == "I64":
        return np.frombuffer(raw, dtype="<i8").reshape(shape).copy()
    if dtype_str == "I32":
        return np.frombuffer(raw, dtype="<i4").reshape(shape).copy()
    raise ValueError(f"Unsupported safetensors dtype {dtype_str!r}")


class LazySafetensorsReader:
    """Indexes single or sharded `.safetensors` headers and reads tensors on demand."""

    def __init__(self, shard_paths: Sequence[Path]) -> None:
        self._entries: Dict[str, Tuple[Path, int, int, str, Tuple[int, ...]]] = {}
        for p in shard_paths:
            file_size = p.stat().st_size
            with open(p, "rb") as f:
                hdr_len_bytes = f.read(8)
                if len(hdr_len_bytes) < 8:
                    raise ValueError(f"Truncated safetensors file {p}")
                (hdr_len,) = struct.unpack("<Q", hdr_len_bytes)
                if hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > file_size:
                    raise ValueError(f"Invalid safetensors header length {hdr_len} in {p}")
                hdr_json = json.loads(f.read(hdr_len).decode("utf-8"))
                if not isinstance(hdr_json, dict):
                    raise ValueError(f"Safetensors header in {p} must be a JSON object")
                data_start = 8 + hdr_len
                payload_size = file_size - data_start
                for k, meta in hdr_json.items():
                    if k == "__metadata__":
                        continue
                    if not isinstance(meta, dict):
                        raise ValueError(f"Invalid safetensors metadata for tensor {k!r} in {p}")
                    if k in self._entries:
                        raise ValueError(f"Duplicate tensor key {k!r} across safetensors shards")
                    dtype_str = meta.get("dtype")
                    if not isinstance(dtype_str, str) or dtype_str not in _SAFETENSORS_DTYPE_ITEMSIZE:
                        raise ValueError(f"Unsupported dtype {dtype_str!r} for {k!r}")
                    raw_shape = meta.get("shape")
                    if not isinstance(raw_shape, list) or not all(
                        is_canonical_int(x) and int(x) >= 0 for x in raw_shape
                    ):
                        raise ValueError(f"Invalid safetensors shape {raw_shape!r} for {k!r} in {p}")
                    shape = tuple(int(x) for x in raw_shape)
                    expected_nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_ITEMSIZE[dtype_str]
                    raw_offsets = meta.get("data_offsets")
                    if (
                        not isinstance(raw_offsets, list)
                        or len(raw_offsets) != 2
                        or not is_canonical_int(raw_offsets[0])
                        or not is_canonical_int(raw_offsets[1])
                    ):
                        raise ValueError(f"Invalid safetensors data_offsets {raw_offsets!r} for {k!r} in {p}")
                    off_start, off_end = int(raw_offsets[0]), int(raw_offsets[1])
                    if off_start < 0 or off_end < off_start or off_end > payload_size:
                        raise ValueError(f"Out-of-bounds offsets for {k!r} in {p}")
                    if off_end - off_start != expected_nbytes:
                        raise ValueError(f"Byte length mismatch for {k!r} in {p}")
                    self._entries[k] = (p, data_start + off_start, expected_nbytes, dtype_str, shape)

    def has(self, key: str) -> bool:
        return key in self._entries

    def shape_of(self, key: str) -> Tuple[int, ...]:
        return self._entries[key][4]

    def get(self, key: str) -> np.ndarray:
        p, abs_off, nbytes, dtype_str, shape = self._entries[key]
        with open(p, "rb") as f:
            f.seek(abs_off)
            buf = f.read(nbytes)
        if len(buf) != nbytes:
            raise ValueError(f"Truncated tensor payload for {key!r} in {p}")
        return _decode_safetensor_bytes(memoryview(buf), dtype_str, shape)

    def get_any(self, candidates: Tuple[str, ...], *, required: bool = True) -> Optional[np.ndarray]:
        for k in candidates:
            if k in self._entries:
                return self.get(k)
        if required:
            raise KeyError(f"None of expected tensor keys {candidates} found in checkpoint")
        return None


# ============================================================================
# 5. Model Source Abstractions (HF Safetensors, TinyLlamas .bin, Synthetic)
# ============================================================================

@dataclass
class DenseLayerWeights:
    in_norm_gamma: np.ndarray
    w_q: np.ndarray
    w_k: np.ndarray
    w_v: np.ndarray
    w_o: np.ndarray
    post_norm_gamma: np.ndarray
    w_gate: np.ndarray
    w_up: np.ndarray
    w_down: np.ndarray
    b_q: Optional[np.ndarray] = None
    b_k: Optional[np.ndarray] = None
    b_v: Optional[np.ndarray] = None
    b_o: Optional[np.ndarray] = None
    q_norm_gamma: Optional[np.ndarray] = None
    k_norm_gamma: Optional[np.ndarray] = None
    b_gate: Optional[np.ndarray] = None
    b_up: Optional[np.ndarray] = None
    b_down: Optional[np.ndarray] = None


@dataclass
class StreamingModelSource:
    """Uniform streaming model metadata + lazy tensor fetchers for memory-efficient 8B compilation."""
    arch_type: str
    num_layers: int
    d_model: int
    d_ff: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    vocab_size: int
    eos_token_ids: Tuple[int, ...]
    valid_token_mask: Optional[np.ndarray]
    rms_norm_eps: float
    rope_theta: float
    rope_type: str
    rope_scaling: Optional[Dict[str, Any]]
    use_sliding_window: bool
    sliding_window: Optional[int]
    max_window_layers: Optional[int]
    layer_types: Optional[Sequence[str]]
    has_qk_norm: bool
    tie_word_embeddings: bool
    get_embed_tokens: Callable[[], np.ndarray]
    get_lm_head: Callable[[], np.ndarray]
    get_final_norm_gamma: Callable[[], np.ndarray]
    get_layer: Callable[[int], DenseLayerWeights]


def _parse_eos_field(raw_eos: Any, source_name: str) -> List[int]:
    if is_canonical_int(raw_eos):
        return [int(raw_eos)]
    if isinstance(raw_eos, list):
        out: List[int] = []
        for item in raw_eos:
            if not is_canonical_int(item):
                raise ValueError(f"Non-integer eos_token_id {item!r} in {source_name}")
            out.append(int(item))
        return out
    raise ValueError(f"Unsupported eos_token_id format {raw_eos!r} in {source_name}")


def _resolve_hf_tokenizer(
    model_dir: Path,
    cfg: Dict[str, Any],
    *,
    tokenizer_dir: Optional[Path] = None,
    public_V_tok: Optional[int] = None,
    eos_token_ids: Optional[Sequence[int]] = None,
) -> Tuple[int, np.ndarray, Tuple[int, ...]]:
    t_dir = tokenizer_dir if tokenizer_dir is not None else model_dir
    tok_json_path = t_dir / "tokenizer.json"
    vocab_json_path = t_dir / "vocab.json"
    tok_cfg_path = t_dir / "tokenizer_config.json"

    token_to_id: Dict[str, int] = {}
    allocated_ids: set[int] = set()

    if tok_json_path.exists():
        tok_obj = json.loads(tok_json_path.read_text(encoding="utf-8"))
        base_vocab = tok_obj.get("model", {}).get("vocab", {})
        if not isinstance(base_vocab, dict):
            raise ValueError(f"Unsupported model.vocab type in {tok_json_path}")
        for tok_str, raw_tid in base_vocab.items():
            if not is_canonical_int(raw_tid) or int(raw_tid) < 0:
                raise ValueError(f"Invalid token ID {raw_tid!r} for {tok_str!r} in {tok_json_path}")
            tid = int(raw_tid)
            token_to_id[str(tok_str)] = tid
            allocated_ids.add(tid)
        for added in tok_obj.get("added_tokens", []):
            raw_tid = added.get("id") if isinstance(added, dict) else None
            if not is_canonical_int(raw_tid) or int(raw_tid) < 0:
                raise ValueError(f"Invalid added_token entry {added!r} in {tok_json_path}")
            tid = int(raw_tid)
            content = added.get("content")
            if isinstance(content, str):
                token_to_id[content] = tid
            allocated_ids.add(tid)
    elif vocab_json_path.exists():
        v_obj = json.loads(vocab_json_path.read_text(encoding="utf-8"))
        if not isinstance(v_obj, dict):
            raise ValueError(f"Expected dict in {vocab_json_path}")
        for tok_str, raw_tid in v_obj.items():
            if not is_canonical_int(raw_tid) or int(raw_tid) < 0:
                raise ValueError(f"Invalid token ID {raw_tid!r} for {tok_str!r} in {vocab_json_path}")
            tid = int(raw_tid)
            token_to_id[str(tok_str)] = tid
            allocated_ids.add(tid)
    else:
        raise FileNotFoundError(f"Missing tokenizer.json or vocab.json in {t_dir}")

    if tok_cfg_path.exists():
        tc_obj = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        for k_id, info in tc_obj.get("added_tokens_decoder", {}).items():
            try:
                tid = int(k_id)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid added_tokens_decoder key {k_id!r} in {tok_cfg_path}") from exc
            if tid < 0:
                raise ValueError(f"Negative added_tokens_decoder ID {tid} in {tok_cfg_path}")
            allocated_ids.add(tid)
            if isinstance(info, dict) and isinstance(info.get("content"), str):
                token_to_id[info["content"]] = tid

    if len(allocated_ids) < 2:
        raise ValueError(f"Tokenizer in {t_dir} has fewer than 2 tokens")

    intrinsic_v_tok = max(allocated_ids) + 1
    if public_V_tok is not None:
        if int(public_V_tok) < intrinsic_v_tok:
            raise ValueError(f"public_V_tok={public_V_tok} < intrinsic_v_tok={intrinsic_v_tok}")
        v_tok = int(public_V_tok)
    else:
        v_tok = intrinsic_v_tok

    valid_mask = np.zeros(v_tok, dtype=np.uint8)
    for tid in allocated_ids:
        valid_mask[tid] = 1

    cand_eos: List[int] = []
    gen_cfg_path = model_dir / "generation_config.json"
    if eos_token_ids is not None:
        cand_eos = [int(x) for x in eos_token_ids]
    else:
        resolved = False
        if gen_cfg_path.exists():
            gcfg = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            if gcfg.get("eos_token_id") is not None:
                cand_eos = _parse_eos_field(gcfg["eos_token_id"], str(gen_cfg_path))
                resolved = True
        if not resolved and cfg.get("eos_token_id") is not None:
            cand_eos = _parse_eos_field(cfg["eos_token_id"], "config.json")
            resolved = True
        if not resolved and tok_cfg_path.exists():
            tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            eos_tok_entry = tcfg.get("eos_token")
            if isinstance(eos_tok_entry, dict):
                eos_tok_entry = eos_tok_entry.get("content")
            if isinstance(eos_tok_entry, str) and eos_tok_entry in token_to_id:
                cand_eos = [token_to_id[eos_tok_entry]]

    if not cand_eos:
        raise ValueError("Cannot determine EOS token IDs; pass --eos-token-ids explicitly")
    dedup_eos = tuple(sorted(set(cand_eos)))
    for eid in dedup_eos:
        if eid < 0 or eid >= v_tok or valid_mask[eid] != 1:
            raise ValueError(f"EOS token ID {eid} invalid for V_tok={v_tok}")
    return v_tok, valid_mask, dedup_eos


def _require_tensor_shape(arr: np.ndarray, expected: Tuple[int, ...], name: str) -> np.ndarray:
    """Strictly validate exact tensor rank and axis lengths before any reshape or tiling."""
    a = np.asarray(arr)
    actual = tuple(int(x) for x in a.shape)
    if a.ndim != len(expected) or actual != expected:
        raise ValueError(
            f"Tensor {name!r} shape mismatch: expected {expected} (ndim={len(expected)}), "
            f"got {actual} (ndim={a.ndim})"
        )
    return a


def _align_vocab_matrix(mat: np.ndarray, v_tok: int, d_model: int, max_valid_id: int, name: str) -> np.ndarray:
    a = np.asarray(mat)
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2D (vocab_rows, d_model={d_model}), got shape {tuple(int(x) for x in a.shape)}")
    rows, cols = int(a.shape[0]), int(a.shape[1])
    if cols != d_model:
        raise ValueError(f"{name} shape {(rows, cols)} has cols={cols} != d_model={d_model}")
    if rows <= max_valid_id:
        raise ValueError(f"{name} rows={rows} <= max_valid_id={max_valid_id}")
    if rows == v_tok:
        return a
    if rows > v_tok:
        return a[:v_tok].copy()
    padded = np.zeros((v_tok, cols), dtype=a.dtype)
    padded[:rows] = a
    return padded


def open_hf_checkpoint_source(
    model_dir: Path | str,
    *,
    tokenizer_dir: Optional[Path | str] = None,
    max_layers: Optional[int] = None,
    public_V_tok: Optional[int] = None,
    eos_token_ids: Optional[Sequence[int]] = None,
) -> StreamingModelSource:
    mpath = Path(model_dir)
    if mpath.is_file() and mpath.suffix == ".safetensors":
        mdir = mpath.parent
        shards = [mpath]
    else:
        mdir = mpath
        if (mdir / "model.safetensors").exists():
            shards = [mdir / "model.safetensors"]
        elif (mdir / "model.safetensors.index.json").exists():
            idx_obj = json.loads((mdir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            shards = [mdir / s for s in sorted(set(idx_obj["weight_map"].values()))]
        else:
            shards = sorted(mdir.glob("*.safetensors"))
            if not shards:
                raise FileNotFoundError(f"No .safetensors files found in {mdir}")

    cfg_p = mdir / "config.json"
    if not cfg_p.exists():
        raise FileNotFoundError(f"Missing config.json at {cfg_p}")
    top_cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    # Unwrap multimodal wrapper configs (e.g. mistral3 / Ministral-3-3B-Instruct-2512) whose
    # LLM architecture parameters live inside `text_config`.
    if (
        isinstance(top_cfg.get("text_config"), dict)
        and "num_hidden_layers" not in top_cfg
        and "n_layers" not in top_cfg
    ):
        cfg = dict(top_cfg["text_config"])
        if cfg.get("eos_token_id") is None and top_cfg.get("eos_token_id") is not None:
            cfg["eos_token_id"] = top_cfg["eos_token_id"]
        if cfg.get("tie_word_embeddings") is None and "tie_word_embeddings" in top_cfg:
            cfg["tie_word_embeddings"] = top_cfg["tie_word_embeddings"]
    else:
        cfg = top_cfg

    reader = LazySafetensorsReader(shards)

    has_q_norm_tensor = (
        reader.has("model.layers.0.self_attn.q_norm.weight")
        or reader.has("language_model.model.layers.0.self_attn.q_norm.weight")
        or reader.has("layers.0.attn.q_norm.weight")
    )
    model_type = str(cfg.get("model_type", "qwen3" if has_q_norm_tensor else "llama")).lower()
    hidden_act = str(cfg.get("hidden_act", "silu")).lower()
    if hidden_act not in ("silu", "swish"):
        raise ValueError(f"Unsupported hidden_act={hidden_act!r}; expected silu/swish")

    # Reject partial rotary embeddings (compiler assumes full head_dim rotation)
    def _check_partial_rotary(val: Any, ctx: str) -> None:
        if val is None:
            return
        if isinstance(val, (bool, np.bool_)):
            raise ValueError(f"Invalid boolean {ctx}={val!r}; expected numeric partial_rotary_factor == 1.0")
        try:
            prf = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {ctx}={val!r}") from exc
        if not math.isfinite(prf) or abs(prf - 1.0) > 1e-12:
            raise ValueError(
                f"Unsupported partial rotary embeddings ({ctx}={prf}); archzkp requires partial_rotary_factor == 1.0"
            )

    _check_partial_rotary(cfg.get("partial_rotary_factor"), "config.partial_rotary_factor")
    for _rkey in ("rope_scaling", "rope_parameters"):
        _robj = cfg.get(_rkey)
        if isinstance(_robj, dict):
            _check_partial_rotary(_robj.get("partial_rotary_factor"), f"{_rkey}.partial_rotary_factor")
            for _subk, _subv in _robj.items():
                if isinstance(_subv, dict):
                    _check_partial_rotary(
                        _subv.get("partial_rotary_factor"), f"{_rkey}.{_subk}.partial_rotary_factor"
                    )

    total_layers = int(cfg.get("num_hidden_layers") or cfg["n_layers"])
    num_layers = total_layers if max_layers is None else min(int(max_layers), total_layers)
    d_model = int(cfg.get("hidden_size") or cfg["embed_dim"])
    d_ff = int(cfg.get("intermediate_size") or cfg["inter_dim"])
    n_q = int(cfg["num_attention_heads"])
    raw_n_kv = cfg.get("num_key_value_heads")
    if raw_n_kv is None:
        n_kv = n_q
    else:
        if isinstance(raw_n_kv, (bool, np.bool_)):
            raise ValueError(f"Invalid boolean num_key_value_heads={raw_n_kv!r}")
        n_kv = int(raw_n_kv)
    head_dim = int(cfg.get("head_dim") or (d_model // n_q))

    emb_candidates = (
        "model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "embed.weight",
    )
    emb_key = next((k for k in emb_candidates if reader.has(k)), None)
    if emb_key is None:
        raise KeyError("Missing embed_tokens.weight in checkpoint")
    raw_embed_shape = reader.shape_of(emb_key)
    if len(raw_embed_shape) != 2 or int(raw_embed_shape[1]) != d_model:
        raise ValueError(
            f"embed_tokens shape mismatch: expected 2D (*, {d_model}), got {raw_embed_shape}"
        )

    lm_head_candidates = ("lm_head.weight", "language_model.lm_head.weight")
    lm_head_key = next((k for k in lm_head_candidates if reader.has(k)), None)
    has_lm_head = lm_head_key is not None
    if "tie_word_embeddings" in cfg:
        tie_emb = bool(cfg["tie_word_embeddings"])
        if not tie_emb and not has_lm_head:
            raise KeyError("tie_word_embeddings=False but lm_head.weight missing")
    else:
        if has_lm_head:
            tie_emb = False
        else:
            raise KeyError("lm_head.weight missing and tie_word_embeddings not set")
    if not tie_emb:
        assert lm_head_key is not None
        raw_lm_shape = reader.shape_of(lm_head_key)
        if len(raw_lm_shape) != 2 or int(raw_lm_shape[1]) != d_model:
            raise ValueError(
                f"lm_head.weight shape mismatch: expected 2D (*, {d_model}), got {raw_lm_shape}"
            )

    tdir = Path(tokenizer_dir) if tokenizer_dir is not None else None
    v_tok, valid_mask, eos_ids = _resolve_hf_tokenizer(
        mdir, cfg, tokenizer_dir=tdir, public_V_tok=public_V_tok, eos_token_ids=eos_token_ids
    )
    max_valid_id = int(np.flatnonzero(valid_mask)[-1])

    # Normalize RoPE settings identically to archzkp-toy
    def _norm_rope_dict(raw: Dict[str, Any], src_name: str) -> Dict[str, Any]:
        out = dict(raw)
        has_rt = "rope_type" in out and out["rope_type"] is not None
        has_t = "type" in out and out["type"] is not None
        if has_rt and has_t and str(out["rope_type"]).lower() != str(out["type"]).lower():
            raise ValueError(f"Conflicting RoPE type aliases in {src_name}: {out['rope_type']!r} vs {out['type']!r}")
        if has_rt:
            out["rope_type"] = str(out["rope_type"]).lower()
        elif has_t:
            out["rope_type"] = str(out["type"]).lower()
        out.pop("type", None)
        return out

    raw_rope_scaling = cfg.get("rope_scaling")
    raw_rope_params = cfg.get("rope_parameters")
    if raw_rope_scaling is not None and not isinstance(raw_rope_scaling, dict):
        raise ValueError(f"config.json rope_scaling must be a dict or null, got {type(raw_rope_scaling).__name__}")
    if raw_rope_params is not None and not isinstance(raw_rope_params, dict):
        raise ValueError(f"config.json rope_parameters must be a dict or null, got {type(raw_rope_params).__name__}")

    rope_scaling: Optional[Dict[str, Any]] = None
    rope_theta_val: Optional[float] = None
    norm_legacy = _norm_rope_dict(raw_rope_scaling, "rope_scaling") if isinstance(raw_rope_scaling, dict) else None
    if isinstance(raw_rope_params, dict):
        if any(isinstance(v, dict) for v in raw_rope_params.values()):
            sub_dicts = [v for v in raw_rope_params.values() if isinstance(v, dict)]
            if len(sub_dicts) != len(raw_rope_params):
                raise ValueError("config.json rope_parameters mixes per-layer dicts and scalar entries")
            norm_subs = [_norm_rope_dict(sd, "rope_parameters") for sd in sub_dicts]
            first_sub = norm_subs[0]
            if not all(sd == first_sub for sd in norm_subs[1:]):
                raise ValueError(
                    "config.json specifies distinct per-layer rope_parameters; "
                    "compiler requires one uniform static RoPE configuration"
                )
            norm_params = dict(first_sub)
        else:
            norm_params = _norm_rope_dict(raw_rope_params, "rope_parameters")
        if "rope_theta" in norm_params and norm_params["rope_theta"] is not None:
            rope_theta_val = _parse_positive_finite_float(norm_params["rope_theta"], "rope_parameters.rope_theta")
        if norm_legacy is not None:
            merged = dict(norm_legacy)
            for k, v in norm_params.items():
                if k in merged and merged[k] != v:
                    raise ValueError(f"Conflicting RoPE key {k!r} between rope_scaling and rope_parameters")
                merged[k] = v
            rope_scaling = merged
        else:
            rope_scaling = norm_params
    elif norm_legacy is not None:
        rope_scaling = norm_legacy

    top_rope_theta = cfg.get("rope_theta")
    if top_rope_theta is not None:
        rope_theta = _parse_positive_finite_float(top_rope_theta, "config.rope_theta")
    elif rope_theta_val is not None:
        rope_theta = rope_theta_val
    else:
        rope_theta = 10000.0

    rope_type = "default"
    if isinstance(rope_scaling, dict):
        rope_type = str(rope_scaling.get("rope_type") or rope_scaling.get("type") or "default").lower()
        if rope_type == "yarn" and rope_scaling.get("original_max_position_embeddings") is None:
            top_max_pos = cfg.get("max_position_embeddings")
            if top_max_pos is not None:
                if isinstance(top_max_pos, (bool, np.bool_)):
                    raise ValueError(f"Invalid boolean config.max_position_embeddings={top_max_pos!r}")
                rope_scaling = dict(rope_scaling)
                rope_scaling["original_max_position_embeddings"] = _parse_positive_finite_float(
                    top_max_pos, "config.max_position_embeddings"
                )

    layer_types = cfg.get("layer_types")
    if layer_types is not None:
        layer_types = list(layer_types)[:num_layers]
    raw_use_swa = cfg.get("use_sliding_window")
    swa_win = cfg.get("sliding_window")
    mwl_cfg = cfg.get("max_window_layers")
    # Mistral v0.1 sets `"sliding_window": 4096` without `"use_sliding_window"`; Mistral v0.3 sets `"sliding_window": null`.
    if (
        layer_types is None
        and model_type in ("mistral", "mistral3", "ministral", "ministral3")
        and swa_win is not None
        and raw_use_swa is not False
    ):
        use_swa = True
        if mwl_cfg is None:
            mwl_cfg = 0
    else:
        use_swa = bool(raw_use_swa) if raw_use_swa is not None else False
    if layer_types is None and use_swa and mwl_cfg is None and model_type in ("qwen2", "qwen2.5", "qwen3"):
        mwl_cfg = 28

    has_qk_norm = has_q_norm_tensor or (model_type == "qwen3")
    default_eps = 1e-6 if model_type in ("llama", "qwen2", "qwen2.5", "qwen3") else 1e-5

    def _get_embed() -> np.ndarray:
        return _align_vocab_matrix(reader.get(emb_key), v_tok, d_model, max_valid_id, "embed_tokens")

    def _get_lm_head() -> np.ndarray:
        if tie_emb:
            return _get_embed()
        assert lm_head_key is not None
        return _align_vocab_matrix(reader.get(lm_head_key), v_tok, d_model, max_valid_id, "lm_head")

    def _get_final_norm() -> np.ndarray:
        arr = reader.get_any(
            ("model.norm.weight", "language_model.model.norm.weight", "norm.weight"),
            required=True,
        )
        assert arr is not None
        return _require_tensor_shape(arr, (d_model,), "final_norm.weight")

    def _opt_1d(arr: Optional[np.ndarray], dim: int, name: str) -> Optional[np.ndarray]:
        if arr is None:
            return None
        return _require_tensor_shape(arr, (dim,), name)

    def _get_layer(l_idx: int) -> DenseLayerWeights:
        p_hf = f"model.layers.{l_idx}."
        p_lm = f"language_model.model.layers.{l_idx}."
        p_sh = f"layers.{l_idx}."
        q_out = n_q * head_dim
        kv_out = n_kv * head_dim
        return DenseLayerWeights(
            in_norm_gamma=_require_tensor_shape(
                reader.get_any((p_hf + "input_layernorm.weight", p_lm + "input_layernorm.weight", p_sh + "attn_norm.weight")),  # type: ignore[arg-type]
                (d_model,),
                f"layer[{l_idx}].input_layernorm.weight",
            ),
            w_q=_require_tensor_shape(
                reader.get_any((p_hf + "self_attn.q_proj.weight", p_lm + "self_attn.q_proj.weight", p_sh + "attn.q_proj.weight")),  # type: ignore[arg-type]
                (q_out, d_model),
                f"layer[{l_idx}].self_attn.q_proj.weight",
            ),
            w_k=_require_tensor_shape(
                reader.get_any((p_hf + "self_attn.k_proj.weight", p_lm + "self_attn.k_proj.weight", p_sh + "attn.k_proj.weight")),  # type: ignore[arg-type]
                (kv_out, d_model),
                f"layer[{l_idx}].self_attn.k_proj.weight",
            ),
            w_v=_require_tensor_shape(
                reader.get_any((p_hf + "self_attn.v_proj.weight", p_lm + "self_attn.v_proj.weight", p_sh + "attn.v_proj.weight")),  # type: ignore[arg-type]
                (kv_out, d_model),
                f"layer[{l_idx}].self_attn.v_proj.weight",
            ),
            w_o=_require_tensor_shape(
                reader.get_any((p_hf + "self_attn.o_proj.weight", p_lm + "self_attn.o_proj.weight", p_sh + "attn.o_proj.weight")),  # type: ignore[arg-type]
                (d_model, q_out),
                f"layer[{l_idx}].self_attn.o_proj.weight",
            ),
            b_q=_opt_1d(
                reader.get_any((p_hf + "self_attn.q_proj.bias", p_lm + "self_attn.q_proj.bias", p_sh + "attn.q_proj.bias"), required=False),
                q_out,
                f"layer[{l_idx}].self_attn.q_proj.bias",
            ),
            b_k=_opt_1d(
                reader.get_any((p_hf + "self_attn.k_proj.bias", p_lm + "self_attn.k_proj.bias", p_sh + "attn.k_proj.bias"), required=False),
                kv_out,
                f"layer[{l_idx}].self_attn.k_proj.bias",
            ),
            b_v=_opt_1d(
                reader.get_any((p_hf + "self_attn.v_proj.bias", p_lm + "self_attn.v_proj.bias", p_sh + "attn.v_proj.bias"), required=False),
                kv_out,
                f"layer[{l_idx}].self_attn.v_proj.bias",
            ),
            b_o=_opt_1d(
                reader.get_any((p_hf + "self_attn.o_proj.bias", p_lm + "self_attn.o_proj.bias", p_sh + "attn.o_proj.bias"), required=False),
                d_model,
                f"layer[{l_idx}].self_attn.o_proj.bias",
            ),
            q_norm_gamma=_opt_1d(
                reader.get_any((p_hf + "self_attn.q_norm.weight", p_lm + "self_attn.q_norm.weight", p_sh + "attn.q_norm.weight"), required=False),
                head_dim,
                f"layer[{l_idx}].self_attn.q_norm.weight",
            ),
            k_norm_gamma=_opt_1d(
                reader.get_any((p_hf + "self_attn.k_norm.weight", p_lm + "self_attn.k_norm.weight", p_sh + "attn.k_norm.weight"), required=False),
                head_dim,
                f"layer[{l_idx}].self_attn.k_norm.weight",
            ),
            post_norm_gamma=_require_tensor_shape(
                reader.get_any((p_hf + "post_attention_layernorm.weight", p_lm + "post_attention_layernorm.weight", p_sh + "mlp_norm.weight")),  # type: ignore[arg-type]
                (d_model,),
                f"layer[{l_idx}].post_attention_layernorm.weight",
            ),
            w_gate=_require_tensor_shape(
                reader.get_any((p_hf + "mlp.gate_proj.weight", p_lm + "mlp.gate_proj.weight", p_sh + "mlp.gate_proj.weight")),  # type: ignore[arg-type]
                (d_ff, d_model),
                f"layer[{l_idx}].mlp.gate_proj.weight",
            ),
            w_up=_require_tensor_shape(
                reader.get_any((p_hf + "mlp.up_proj.weight", p_lm + "mlp.up_proj.weight", p_sh + "mlp.up_proj.weight")),  # type: ignore[arg-type]
                (d_ff, d_model),
                f"layer[{l_idx}].mlp.up_proj.weight",
            ),
            w_down=_require_tensor_shape(
                reader.get_any((p_hf + "mlp.down_proj.weight", p_lm + "mlp.down_proj.weight", p_sh + "mlp.down_proj.weight")),  # type: ignore[arg-type]
                (d_model, d_ff),
                f"layer[{l_idx}].mlp.down_proj.weight",
            ),
            b_gate=_opt_1d(
                reader.get_any((p_hf + "mlp.gate_proj.bias", p_lm + "mlp.gate_proj.bias", p_sh + "mlp.gate_proj.bias"), required=False),
                d_ff,
                f"layer[{l_idx}].mlp.gate_proj.bias",
            ),
            b_up=_opt_1d(
                reader.get_any((p_hf + "mlp.up_proj.bias", p_lm + "mlp.up_proj.bias", p_sh + "mlp.up_proj.bias"), required=False),
                d_ff,
                f"layer[{l_idx}].mlp.up_proj.bias",
            ),
            b_down=_opt_1d(
                reader.get_any((p_hf + "mlp.down_proj.bias", p_lm + "mlp.down_proj.bias", p_sh + "mlp.down_proj.bias"), required=False),
                d_model,
                f"layer[{l_idx}].mlp.down_proj.bias",
            ),
        )

    return StreamingModelSource(
        arch_type=model_type,
        num_layers=num_layers,
        d_model=d_model,
        d_ff=d_ff,
        n_q_heads=n_q,
        n_kv_heads=n_kv,
        head_dim=head_dim,
        vocab_size=v_tok,
        eos_token_ids=eos_ids,
        valid_token_mask=valid_mask,
        rms_norm_eps=float(cfg.get("rms_norm_eps", default_eps)),
        rope_theta=rope_theta,
        rope_type=rope_type,
        rope_scaling=rope_scaling,
        use_sliding_window=use_swa,
        sliding_window=swa_win,
        max_window_layers=mwl_cfg,
        layer_types=layer_types,
        has_qk_norm=has_qk_norm,
        tie_word_embeddings=tie_emb,
        get_embed_tokens=_get_embed,
        get_lm_head=_get_lm_head,
        get_final_norm_gamma=_get_final_norm,
        get_layer=_get_layer,
    )


def open_tinyllamas_source(
    model_bin_path: Path | str,
    *,
    eos_token_ids: Sequence[int] = (1, 2),
    rms_norm_eps: float = 1e-5,
    rope_theta: float = 10000.0,
) -> StreamingModelSource:
    """Exact loader for karpathy/tinyllamas stories260K.bin (llama2.c legacy format)."""
    rope_theta = _parse_positive_finite_float(rope_theta, "rope_theta")
    raw = Path(model_bin_path).read_bytes()
    if len(raw) < 28:
        raise ValueError(f"Truncated tinyllamas checkpoint {model_bin_path}")
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, raw_vocab, seq_len = struct.unpack_from("<7i", raw, 0)
    if (
        dim <= 0
        or hidden_dim <= 0
        or n_layers <= 0
        or n_heads <= 0
        or n_kv_heads <= 0
        or raw_vocab == 0
        or seq_len <= 0
    ):
        raise ValueError(
            f"Invalid non-positive header fields in tinyllamas checkpoint {model_bin_path}: "
            f"dim={dim}, hidden_dim={hidden_dim}, n_layers={n_layers}, n_heads={n_heads}, "
            f"n_kv_heads={n_kv_heads}, raw_vocab={raw_vocab}, seq_len={seq_len}"
        )
    if (dim % n_heads) != 0:
        raise ValueError(f"Invalid tinyllamas header: dim={dim} not divisible by n_heads={n_heads}")
    if (n_heads % n_kv_heads) != 0:
        raise ValueError(f"Invalid tinyllamas header: n_heads={n_heads} not divisible by n_kv_heads={n_kv_heads}")
    shared_weights = raw_vocab > 0
    vocab_size = abs(int(raw_vocab))
    head_dim = dim // n_heads
    if head_dim < 2 or (head_dim % 2) != 0:
        raise ValueError(f"Invalid tinyllamas header: head_dim={head_dim} must be even and >= 2")
    kv_dim = n_kv_heads * head_dim

    expected_floats = (
        vocab_size * dim
        + n_layers * dim
        + n_layers * dim * dim
        + n_layers * kv_dim * dim
        + n_layers * kv_dim * dim
        + n_layers * dim * dim
        + n_layers * dim
        + n_layers * hidden_dim * dim
        + n_layers * dim * hidden_dim
        + n_layers * hidden_dim * dim
        + dim
        + seq_len * (head_dim // 2) * 2
        + (0 if shared_weights else vocab_size * dim)
    )
    if len(raw) != 28 + expected_floats * 4:
        raise ValueError(f"Tinyllamas byte size {len(raw)} != expected {28 + expected_floats * 4}")

    floats = np.frombuffer(raw, dtype="<f4", offset=28)
    cursor = 0

    def take(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal cursor
        count = int(math.prod(shape))
        arr = floats[cursor : cursor + count].reshape(shape).astype(np.float64, copy=True)
        cursor += count
        return arr

    tok_emb = take((vocab_size, dim))
    rms_att = take((n_layers, dim))
    wq_all = take((n_layers, n_heads, head_dim, dim))
    wk_all = take((n_layers, n_kv_heads, head_dim, dim))
    wv_all = take((n_layers, kv_dim, dim))
    wo_all = take((n_layers, dim, dim))
    rms_ffn = take((n_layers, dim))
    w1_gate = take((n_layers, hidden_dim, dim))
    w2_down = take((n_layers, dim, hidden_dim))
    w3_up = take((n_layers, hidden_dim, dim))
    rms_final = take((dim,))
    _ = take((seq_len, head_dim // 2))
    _ = take((seq_len, head_dim // 2))
    wcls = tok_emb if shared_weights else take((vocab_size, dim))

    layers: List[DenseLayerWeights] = []
    for l_idx in range(n_layers):
        wq_half = deinterleave_head_evenodd_to_half(wq_all[l_idx], head_dim, axis=1).reshape(dim, dim)
        wk_half = deinterleave_head_evenodd_to_half(wk_all[l_idx], head_dim, axis=1).reshape(kv_dim, dim)
        layers.append(
            DenseLayerWeights(
                in_norm_gamma=rms_att[l_idx],
                w_q=wq_half,
                w_k=wk_half,
                w_v=wv_all[l_idx],
                w_o=wo_all[l_idx],
                post_norm_gamma=rms_ffn[l_idx],
                w_gate=w1_gate[l_idx],
                w_up=w3_up[l_idx],
                w_down=w2_down[l_idx],
            )
        )

    return StreamingModelSource(
        arch_type="llama",
        num_layers=n_layers,
        d_model=dim,
        d_ff=hidden_dim,
        n_q_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        eos_token_ids=tuple(sorted(set(int(x) for x in eos_token_ids))),
        valid_token_mask=None,
        rms_norm_eps=float(rms_norm_eps),
        rope_theta=rope_theta,
        rope_type="default",
        rope_scaling=None,
        use_sliding_window=False,
        sliding_window=None,
        max_window_layers=None,
        layer_types=None,
        has_qk_norm=False,
        tie_word_embeddings=shared_weights,
        get_embed_tokens=lambda: tok_emb,
        get_lm_head=lambda: wcls,
        get_final_norm_gamma=lambda: rms_final,
        get_layer=lambda idx: layers[idx],
    )


def open_synthetic_source(
    arch_type: str,
    tier_id: str,
    *,
    vocab_size: Optional[int] = None,
    eos_token_ids: Tuple[int, ...] = (1,),
    seed: int = 1234,
) -> StreamingModelSource:
    """
    Construct heterogeneous synthetic Dense Transformer fixtures.
    For `TINY`, matches `archzkp-toy`'s `make_toy_heterogeneous_spec` 100% bit-for-bit!
    For `1B` / `8B`, builds realistic D=128 heterogeneous Llama/Qwen2/Qwen3 models sharing a tokenizer.
    """
    rng = np.random.default_rng(seed)
    kind = arch_type.lower()
    tier = get_tier(tier_id)

    if tier.D == 16:
        v_sz = 48 if vocab_size is None else int(vocab_size)
    else:
        v_sz = 2048 if vocab_size is None else int(vocab_size)

    vmask = np.ones(v_sz, dtype=np.uint8)
    if v_sz > 10:
        vmask[v_sz - 3] = 0  # realistic unallocated vocab hole

    def rmat(r: int, c: int, scale: float = 0.28) -> np.ndarray:
        return rng.normal(0.0, scale, size=(r, c)).astype(np.float64)

    def rgamma(dim: int) -> np.ndarray:
        return rng.uniform(0.75, 1.35, size=(dim,)).astype(np.float64)

    if tier.D == 16:
        # Exact match to archzkp-toy make_toy_heterogeneous_spec
        if kind == "llama":
            L, dm, dff, nq, nkv, hd = 2, 24, 32, 3, 1, 8
            embed = rmat(v_sz, dm, 0.45)
            layers = [
                DenseLayerWeights(
                    in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm), w_k=rmat(nkv * hd, dm),
                    w_v=rmat(nkv * hd, dm), w_o=rmat(dm, nq * hd),
                    post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm), w_up=rmat(dff, dm), w_down=rmat(dm, dff),
                )
                for _ in range(L)
            ]
            final_g = rgamma(dm)
            return StreamingModelSource(
                arch_type="llama", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
                head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
                rms_norm_eps=1e-5, rope_theta=10000.0, rope_type="default", rope_scaling=None,
                use_sliding_window=False, sliding_window=None, max_window_layers=None, layer_types=None,
                has_qk_norm=False, tie_word_embeddings=True,
                get_embed_tokens=lambda: embed, get_lm_head=lambda: embed,
                get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
            )
        if kind == "qwen2":
            L, dm, dff, nq, nkv, hd = 1, 16, 48, 4, 2, 8
            embed = rmat(v_sz, dm, 0.45)
            lm_head = rmat(v_sz, dm, 0.40)
            layers = [
                DenseLayerWeights(
                    in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm), w_k=rmat(nkv * hd, dm),
                    w_v=rmat(nkv * hd, dm), w_o=rmat(dm, nq * hd),
                    b_q=rng.normal(0.0, 0.12, size=(nq * hd,)),
                    b_k=rng.normal(0.0, 0.12, size=(nkv * hd,)),
                    b_v=rng.normal(0.0, 0.12, size=(nkv * hd,)),
                    post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm), w_up=rmat(dff, dm), w_down=rmat(dm, dff),
                )
            ]
            final_g = rgamma(dm)
            return StreamingModelSource(
                arch_type="qwen2", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
                head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
                rms_norm_eps=1e-6, rope_theta=1000000.0, rope_type="default", rope_scaling=None,
                use_sliding_window=True, sliding_window=3, max_window_layers=0, layer_types=None,
                has_qk_norm=False, tie_word_embeddings=False,
                get_embed_tokens=lambda: embed, get_lm_head=lambda: lm_head,
                get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
            )
        if kind == "qwen3":
            L, dm, dff, nq, nkv, hd = 2, 16, 24, 2, 1, 12
            embed = rmat(v_sz, dm, 0.45)
            lm_head = rmat(v_sz, dm, 0.42)
            layers = [
                DenseLayerWeights(
                    in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm), w_k=rmat(nkv * hd, dm),
                    w_v=rmat(nkv * hd, dm), w_o=rmat(dm, nq * hd),
                    q_norm_gamma=rgamma(hd), k_norm_gamma=rgamma(hd),
                    post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm), w_up=rmat(dff, dm), w_down=rmat(dm, dff),
                )
                for _ in range(L)
            ]
            final_g = rgamma(dm)
            return StreamingModelSource(
                arch_type="qwen3", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
                head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
                rms_norm_eps=1e-6, rope_theta=1000000.0, rope_type="yarn",
                rope_scaling={
                    "rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 64,
                    "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 0.0,
                },
                use_sliding_window=True, sliding_window=5, max_window_layers=1, layer_types=None,
                has_qk_norm=True, tie_word_embeddings=False,
                get_embed_tokens=lambda: embed, get_lm_head=lambda: lm_head,
                get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
            )
        if kind == "mistral":
            L, dm, dff, nq, nkv, hd = 2, 16, 32, 4, 2, 8
            embed = rmat(v_sz, dm, 0.45)
            lm_head = rmat(v_sz, dm, 0.40)
            layers = [
                DenseLayerWeights(
                    in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm), w_k=rmat(nkv * hd, dm),
                    w_v=rmat(nkv * hd, dm), w_o=rmat(dm, nq * hd),
                    post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm), w_up=rmat(dff, dm), w_down=rmat(dm, dff),
                )
                for _ in range(L)
            ]
            final_g = rgamma(dm)
            return StreamingModelSource(
                arch_type="mistral", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
                head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
                rms_norm_eps=1e-5, rope_theta=1000000.0, rope_type="default", rope_scaling=None,
                use_sliding_window=True, sliding_window=4, max_window_layers=0, layer_types=None,
                has_qk_norm=False, tie_word_embeddings=False,
                get_embed_tokens=lambda: embed, get_lm_head=lambda: lm_head,
                get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
            )
        raise ValueError(f"Unknown synthetic arch_type {arch_type!r}")

    # D=128 production tiers (0.5B / 1.5B / 3B / 8B): fast heterogeneous shared-tokenizer hiding fixtures
    is_compact_d128 = tier_id in ("0.5B", "1.5B")
    if kind == "llama":
        L, dm, dff, nq, nkv, hd = (4, 256, 512, 4, 2, 64) if is_compact_d128 else (6, 512, 1024, 8, 2, 64)
        embed = rmat(v_sz, dm, 0.12)
        layers = [
            DenseLayerWeights(
                in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm, 0.08), w_k=rmat(nkv * hd, dm, 0.08),
                w_v=rmat(nkv * hd, dm, 0.08), w_o=rmat(dm, nq * hd, 0.08),
                post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm, 0.08), w_up=rmat(dff, dm, 0.08), w_down=rmat(dm, dff, 0.08),
            )
            for _ in range(L)
        ]
        final_g = rgamma(dm)
        return StreamingModelSource(
            arch_type="llama", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
            head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
            rms_norm_eps=1e-5, rope_theta=500000.0, rope_type="default", rope_scaling=None,
            use_sliding_window=False, sliding_window=None, max_window_layers=None, layer_types=None,
            has_qk_norm=False, tie_word_embeddings=True,
            get_embed_tokens=lambda: embed, get_lm_head=lambda: embed,
            get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
        )
    if kind == "qwen2":
        L, dm, dff, nq, nkv, hd = (3, 384, 768, 6, 2, 64) if is_compact_d128 else (5, 512, 1280, 8, 4, 64)
        embed = rmat(v_sz, dm, 0.12)
        lm_head = rmat(v_sz, dm, 0.10)
        layers = [
            DenseLayerWeights(
                in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm, 0.08), w_k=rmat(nkv * hd, dm, 0.08),
                w_v=rmat(nkv * hd, dm, 0.08), w_o=rmat(dm, nq * hd, 0.08),
                b_q=rng.normal(0.0, 0.05, size=(nq * hd,)),
                b_k=rng.normal(0.0, 0.05, size=(nkv * hd,)),
                b_v=rng.normal(0.0, 0.05, size=(nkv * hd,)),
                post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm, 0.08), w_up=rmat(dff, dm, 0.08), w_down=rmat(dm, dff, 0.08),
            )
            for _ in range(L)
        ]
        final_g = rgamma(dm)
        return StreamingModelSource(
            arch_type="qwen2", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
            head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
            rms_norm_eps=1e-6, rope_theta=1000000.0, rope_type="default", rope_scaling=None,
            use_sliding_window=True, sliding_window=64, max_window_layers=1, layer_types=None,
            has_qk_norm=False, tie_word_embeddings=False,
            get_embed_tokens=lambda: embed, get_lm_head=lambda: lm_head,
            get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
        )
    if kind == "qwen3":
        L, dm, dff, nq, nkv, hd = (3, 256, 640, 4, 2, 128) if is_compact_d128 else (4, 512, 1536, 8, 4, 128)
        embed = rmat(v_sz, dm, 0.12)
        lm_head = rmat(v_sz, dm, 0.10)
        layers = [
            DenseLayerWeights(
                in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm, 0.08), w_k=rmat(nkv * hd, dm, 0.08),
                w_v=rmat(nkv * hd, dm, 0.08), w_o=rmat(dm, nq * hd, 0.08),
                q_norm_gamma=rgamma(hd), k_norm_gamma=rgamma(hd),
                post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm, 0.08), w_up=rmat(dff, dm, 0.08), w_down=rmat(dm, dff, 0.08),
            )
            for _ in range(L)
        ]
        final_g = rgamma(dm)
        return StreamingModelSource(
            arch_type="qwen3", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
            head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
            rms_norm_eps=1e-6, rope_theta=1000000.0, rope_type="default", rope_scaling=None,
            use_sliding_window=False, sliding_window=None, max_window_layers=None, layer_types=None,
            has_qk_norm=True, tie_word_embeddings=False,
            get_embed_tokens=lambda: embed, get_lm_head=lambda: lm_head,
            get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
        )
    if kind == "mistral":
        L, dm, dff, nq, nkv, hd = (4, 384, 1024, 4, 2, 128) if is_compact_d128 else (6, 512, 1536, 8, 2, 128)
        embed = rmat(v_sz, dm, 0.12)
        lm_head = rmat(v_sz, dm, 0.10)
        layers = [
            DenseLayerWeights(
                in_norm_gamma=rgamma(dm), w_q=rmat(nq * hd, dm, 0.08), w_k=rmat(nkv * hd, dm, 0.08),
                w_v=rmat(nkv * hd, dm, 0.08), w_o=rmat(dm, nq * hd, 0.08),
                post_norm_gamma=rgamma(dm), w_gate=rmat(dff, dm, 0.08), w_up=rmat(dff, dm, 0.08), w_down=rmat(dm, dff, 0.08),
            )
            for _ in range(L)
        ]
        final_g = rgamma(dm)
        return StreamingModelSource(
            arch_type="mistral", num_layers=L, d_model=dm, d_ff=dff, n_q_heads=nq, n_kv_heads=nkv,
            head_dim=hd, vocab_size=v_sz, eos_token_ids=eos_token_ids, valid_token_mask=vmask,
            rms_norm_eps=1e-5, rope_theta=1000000.0, rope_type="default", rope_scaling=None,
            use_sliding_window=True, sliding_window=4096, max_window_layers=0, layer_types=None,
            has_qk_norm=False, tie_word_embeddings=False,
            get_embed_tokens=lambda: embed, get_lm_head=lambda: lm_head,
            get_final_norm_gamma=lambda: final_g, get_layer=lambda i: layers[i],
        )
    raise ValueError(f"Unknown synthetic arch_type {arch_type!r}")


# ============================================================================
# 6. Memory-Efficient Streaming Compiler + Phase-1 Invariant Verifier
# ============================================================================

@dataclass
class CompiledBundle:
    tier: TierConfig
    tokenizer: PublicTokenizerSpec
    tables: Dict[str, np.ndarray]  # 44 tables matching build_static_table_schema(tier)
    occupancy: Dict[str, int]

    def save_model(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        schema = build_static_table_schema(self.tier)
        tok_digest = self.tokenizer.digest()
        ver_bytes = PROTOCOL_VERSION.encode("ascii")
        tid_bytes = self.tier.tier_id.encode("ascii")
        with open(p, "wb") as f:
            f.write(AZKP_MODEL_MAGIC)
            f.write(struct.pack("<I", len(ver_bytes)))
            f.write(ver_bytes)
            f.write(struct.pack("<I", len(tid_bytes)))
            f.write(tid_bytes)
            f.write(tok_digest)
            for name, shp, elem_code in schema:
                arr = self.tables[name]
                num_elems = int(math.prod(shp))
                f.write(struct.pack("<BQ", elem_code, num_elems))
                if elem_code == ELEM_I24_PACKED3:
                    assert arr.dtype == np.uint8 and arr.shape == shp + (3,)
                    # Stream in 64 MiB chunks to avoid extra Python buffer copies on 24 GiB W
                    flat = arr.reshape(-1)
                    chunk = 64 * 1024 * 1024
                    for off in range(0, flat.size, chunk):
                        f.write(memoryview(flat[off : off + chunk]))
                elif elem_code == ELEM_I32_LE:
                    f.write(np.ascontiguousarray(arr, dtype="<i4").tobytes())
                elif elem_code == ELEM_U32_LE:
                    f.write(np.ascontiguousarray(arr, dtype="<u4").tobytes())
                elif elem_code == ELEM_U64_LE:
                    f.write(np.ascontiguousarray(arr, dtype="<u8").tobytes())
                else:
                    raise ValueError(f"Unknown elem_code {elem_code}")


def verify_bundle_invariants(bundle: CompiledBundle) -> None:
    """Enforce ALL Phase-1 Offline Setup Rules (1, 2, 3) on CompiledBundle."""
    def _req(cond: bool, msg: str) -> None:
        if not bool(cond):
            raise ValueError(f"CompiledBundle invariant violation: {msg}")

    tier = bundle.tier
    tok = bundle.tokenizer
    tok.validate_for_tier(tier)
    t = bundle.tables

    schema = build_static_table_schema(tier)
    _req(len(schema) == 44, "Schema must have 44 tables")
    for name, shp, elem_code in schema:
        _req(name in t, f"Missing table {name}")
        arr = t[name]
        if elem_code == ELEM_I24_PACKED3:
            _req(arr.shape == shp + (3,) and arr.dtype == np.uint8, f"{name} shape/dtype mismatch")
        else:
            _req(arr.shape == shp, f"{name} shape {arr.shape} != {shp}")

    # Rule 1: Fixed drawers, bit-widths, booleans, idle defaults, fan-in/group counts
    active_drawer = t["active_drawer"]
    W_packed = t["W"]
    _req(int(active_drawer[0]) == 1, "active_drawer[0] must be 1")
    _req(bool(np.all(active_drawer[tier.S_cap - tok.B_V :] == 1)), "logit drawers must be active")
    _req(bool(np.all(W_packed[0] == 0)), "W[0] zero anchor tile must be 0")
    # Every packed 3-byte int20 has byte2 (signed int8) in [-8, 7]
    w_b2 = W_packed[..., 2].view(np.int8)
    _req(bool(np.all((w_b2 >= -8) & (w_b2 <= 7))), "W outside int20")
    _req(bool(np.all((t["gamma"] >= INT20_MIN) & (t["gamma"] <= INT20_MAX))), "gamma outside int20")
    _req(bool(np.all((t["beta"] >= INT24_MIN) & (t["beta"] <= INT24_MAX))), "beta outside int24")
    _req(bool(np.all(t["acc_slot"] < tier.N_lin)), "acc_slot out of range")
    _req(bool(np.all(t["grp_id"] < tier.G_norm)), "grp_id out of range")
    _req(bool(np.all(t["wid"] < tier.R_cap)), "wid out of range")
    _req(bool(np.all(t["emb_base"] <= tier.R_cap - tok.B_tok)), "emb_base out of range")
    _req(bool(np.all(t["q_scale"] < 65536)), "q_scale outside u16")
    _req(bool(np.all(t["rope_amp"] < 65536)), "rope_amp outside u16")
    _req(bool(np.all((t["W_swa"] >= 1) & (t["W_swa"] <= tier.T_max))), "W_swa outside [1, T_max]")
    _req(bool(np.all((t["eps_scaled"] >= 1) & (t["eps_scaled"] <= (1 << 36)))), "eps_scaled outside [1, 2^36]")
    _req(bool(np.all(t["fanin_lin"] <= tier.F_max)), "fanin_lin out of range")
    _req(bool(np.all(t["count_norm"] <= tier.C_norm_max)), "count_norm out of range")

    for bname in (
        "active_drawer", "is_real_emb", "is_real_mm", "is_real_lin", "res_en",
        "is_real_norm", "valid_norm_col", "b_grp", "is_real_rope", "is_real_swiglu", "is_real_attn",
    ):
        col = t[bname]
        _req(bool(np.all((col == 0) | (col == 1))), f"{bname} must be boolean")

    # Idle defaults
    _req(bool(np.all((1 - t["is_real_emb"]) * (t["dst_emb"] - 1) == 0)), "idle dst_emb != 1")
    _req(bool(np.all((1 - t["is_real_emb"]) * t["emb_base"] == 0)), "idle emb_base != 0")
    _req(bool(np.all((1 - t["is_real_mm"]) * t["src_X"] == 0)), "idle src_X != 0")
    _req(bool(np.all((1 - t["is_real_mm"]) * t["acc_slot"] == 0)), "idle acc_slot != 0")
    _req(bool(np.all((1 - t["is_real_mm"]) * t["wid"] == 0)), "idle wid != 0")
    _req(bool(np.all((1 - t["is_real_lin"]) * (t["dst_lin"] - 1) == 0)), "idle dst_lin != 1")
    _req(bool(np.all((1 - t["is_real_lin"]) * t["res_en"] == 0)), "idle res_en != 0")
    _req(bool(np.all((1 - t["res_en"]) * t["src_res"] == 0)), "inactive src_res != 0")
    _req(bool(np.all((1 - t["is_real_lin"]) * t["fanin_lin"] == 0)), "idle fanin_lin != 0")
    _req(bool(np.all((1 - t["is_real_lin"])[:, None].astype(np.int64) * t["beta"].astype(np.int64) == 0)), "idle beta != 0")
    _req(bool(np.all((1 - t["is_real_norm"]) * t["src_norm"] == 0)), "idle src_norm != 0")
    _req(bool(np.all((1 - t["is_real_norm"]) * (t["dst_norm"] - 1) == 0)), "idle dst_norm != 1")
    _req(bool(np.all((1 - t["is_real_norm"])[:, None] * t["valid_norm_col"] == 0)), "idle valid_norm_col != 0")
    _req(bool(np.all((1 - t["valid_norm_col"]).astype(np.int64) * t["gamma"].astype(np.int64) == 0)), "inactive gamma != 0")
    _req(bool(np.all((1 - t["b_grp"]) * t["count_norm"] == 0)), "idle count_norm != 0")
    _req(bool(np.all((1 - t["b_grp"]) * (t["eff_dim"] - 1) == 0)), "idle eff_dim != 1")
    _req(bool(np.all((1 - t["b_grp"]) * (t["pivot_norm"] - 1) == 0)), "idle pivot_norm != 1")
    _req(bool(np.all((1 - t["b_grp"]) * (t["eps_scaled"] - 1) == 0)), "idle eps_scaled != 1")
    _req(bool(np.all(t["m_dim"] == t["b_grp"] * t["eff_dim"])), "m_dim != b_grp * eff_dim")
    _req(bool(np.all((1 - t["is_real_rope"]) * t["src_rope"] == 0)), "idle src_rope != 0")
    _req(bool(np.all((1 - t["is_real_rope"]) * (t["dst_rope"] - 1) == 0)), "idle dst_rope != 1")
    _req(bool(np.all((1 - t["is_real_rope"]) * t["rope_amp"] == 0)), "idle rope_amp != 0")
    _req(bool(np.all((1 - t["is_real_rope"])[:, None] * t["Omega"] == 0)), "idle Omega != 0")
    _req(bool(np.all((1 - t["is_real_swiglu"]) * t["src_gate"] == 0)), "idle src_gate != 0")
    _req(bool(np.all((1 - t["is_real_swiglu"]) * t["src_up"] == 0)), "idle src_up != 0")
    _req(bool(np.all((1 - t["is_real_swiglu"]) * (t["dst_swiglu"] - 1) == 0)), "idle dst_swiglu != 1")
    _req(bool(np.all((1 - t["is_real_attn"]) * t["src_Q"] == 0)), "idle src_Q != 0")
    _req(bool(np.all((1 - t["is_real_attn"]) * t["src_K"] == 0)), "idle src_K != 0")
    _req(bool(np.all((1 - t["is_real_attn"]) * t["src_V"] == 0)), "idle src_V != 0")
    _req(bool(np.all((1 - t["is_real_attn"]) * (t["dst_O"] - 1) == 0)), "idle dst_O != 1")
    _req(bool(np.all((1 - t["is_real_attn"]) * t["q_scale"] == 0)), "idle q_scale != 0")
    _req(bool(np.all((1 - t["is_real_attn"]) * (t["W_swa"] - 1) == 0)), "idle W_swa != 1")

    # Exact fanin_lin, count_norm, m_dim, num_scale
    mm_counts = np.bincount(t["acc_slot"][t["is_real_mm"] == 1].astype(np.int64), minlength=tier.N_lin)
    _req(bool(np.array_equal(mm_counts, t["fanin_lin"])), "mm_counts != fanin_lin")
    ns_counts = np.bincount(t["grp_id"][t["is_real_norm"] == 1].astype(np.int64), minlength=tier.G_norm)
    _req(bool(np.array_equal(ns_counts, t["count_norm"])), "norm_slot_counts != count_norm")
    col_counts = np.zeros(tier.G_norm, dtype=np.int64)
    act_ns = np.flatnonzero(t["is_real_norm"] == 1)
    if act_ns.size > 0:
        np.add.at(col_counts, t["grp_id"][act_ns], t["valid_norm_col"][act_ns].sum(axis=1))
    _req(bool(np.array_equal(col_counts, t["m_dim"])), "col_counts != m_dim")
    for g in range(tier.G_norm):
        _req(int(t["num_scale"][g]) == exact_norm_scale(int(t["eff_dim"][g])), f"num_scale[{g}] mismatch")

    # Rule 2: Acyclic DAG, RMSNorm pivot barrier, idle norm slot -> idle group, reads active drawers
    _req(bool(np.all((t["dst_emb"] >= 1) & (t["dst_emb"] < tier.S_cap))), "dst_emb range")
    d_mm = t["dst_lin"][t["acc_slot"]]
    _req(bool(np.all((t["src_X"] < d_mm) & (d_mm < tier.S_cap))), "mm causal order")
    _req(bool(np.all((t["src_res"] < t["dst_lin"]) & (t["dst_lin"] < tier.S_cap))), "lin causal order")
    p_norm = t["pivot_norm"][t["grp_id"]]
    b_grp_sel = t["b_grp"][t["grp_id"]]
    _req(bool(np.all((1 - t["is_real_norm"]) * b_grp_sel == 0)), "idle norm slot bound to active group")
    _req(bool(np.all((t["src_norm"] < p_norm) & (p_norm <= t["dst_norm"]) & (t["dst_norm"] < tier.S_cap))), "norm pivot")
    _req(bool(np.all((t["src_rope"] < t["dst_rope"]) & (t["dst_rope"] < tier.S_cap))), "rope causal order")
    _req(bool(np.all((t["src_gate"] < t["dst_swiglu"]) & (t["src_up"] < t["dst_swiglu"]) & (t["dst_swiglu"] < tier.S_cap))), "swiglu causal order")
    _req(bool(np.all((t["src_Q"] < t["dst_O"]) & (t["src_K"] < t["dst_O"]) & (t["src_V"] < t["dst_O"]) & (t["dst_O"] < tier.S_cap))), "attn causal order")

    for sname, mname in (
        ("src_X", "is_real_mm"), ("src_res", "res_en"), ("src_norm", "is_real_norm"),
        ("src_rope", "is_real_rope"), ("src_gate", "is_real_swiglu"), ("src_up", "is_real_swiglu"),
        ("src_Q", "is_real_attn"), ("src_K", "is_real_attn"), ("src_V", "is_real_attn"),
    ):
        act_srcs = t[sname][t[mname] == 1]
        _req(bool(np.all(active_drawer[act_srcs] == 1)), f"{sname} reads inactive drawer")

    # Rule 3: SSA unique writer onto active_drawer
    writes = [np.array([0], dtype=np.int64)]
    for dname, mname in (
        ("dst_emb", "is_real_emb"), ("dst_lin", "is_real_lin"), ("dst_norm", "is_real_norm"),
        ("dst_rope", "is_real_rope"), ("dst_swiglu", "is_real_swiglu"), ("dst_O", "is_real_attn"),
    ):
        act_d = t[dname][t[mname] == 1].astype(np.int64)
        _req(bool(np.all((act_d >= 1) & (act_d < tier.S_cap))), f"{dname} out of range")
        writes.append(act_d)
    write_hist = np.bincount(np.concatenate(writes, axis=0), minlength=tier.S_cap)
    _req(bool(np.array_equal(write_hist, active_drawer)), "SSA write histogram != active_drawer")


def compile_streaming_model(
    src: StreamingModelSource,
    tier_id: str,
    *,
    shuffle_seed: Optional[int] = None,
    verbose: bool = False,
) -> CompiledBundle:
    """
    Stream-compile a `StreamingModelSource` directly into packed 3-byte `W` and 43 static tables.

    Slot permutation & dummy-slot selection RNG modes:
      - `shuffle_seed is None` (production default): draws all slot permutations, sparse drawer
        selections, weight-block assignments, and idle RMSNorm group selections directly from OS
        CSPRNG via `secrets.SystemRandom()` (`sys_rng.shuffle` / `sys_rng.randrange`, backed by
        rejection-sampled `os.urandom` with zero PCG64 PRNG state).
      - `shuffle_seed is not None` (explicit integer for deterministic test reproduction): uses
        `np.random.default_rng(int(shuffle_seed))` with the exact same RNG call order as
        `archzkp-toy/arch_zkp/compiler/compiler.py` for 100% bit-for-bit differential parity.
    """
    if shuffle_seed is not None and not is_canonical_int(shuffle_seed):
        raise TypeError(
            f"shuffle_seed must be None (OS CSPRNG secrets.SystemRandom) or an integer, got {type(shuffle_seed).__name__}"
        )
    t0 = time.perf_counter()
    tier = get_tier(tier_id)
    D = tier.D

    if src.num_layers < 1:
        raise ValueError("num_layers must be >= 1")
    if src.head_dim < 2 or (src.head_dim % 2) != 0 or src.head_dim > D:
        raise ValueError(f"head_dim={src.head_dim} incompatible with D={D}")
    n_kv_eff = src.n_q_heads if src.n_kv_heads is None else src.n_kv_heads
    if src.n_q_heads < 1 or n_kv_eff < 1 or (src.n_q_heads % n_kv_eff) != 0:
        raise ValueError(f"Invalid GQA n_q={src.n_q_heads}, n_kv={n_kv_eff}")

    tokenizer = PublicTokenizerSpec.from_vocab(
        V_tok=src.vocab_size, D=D, eos_token_ids=src.eos_token_ids, valid_token_mask=src.valid_token_mask
    )
    tokenizer.validate_for_tier(tier)

    nq = src.n_q_heads
    nkv = n_kv_eff
    hd = src.head_dim
    gqa_group = nq // nkv
    n_dm_tiles = (src.d_model + D - 1) // D
    n_ff_tiles = (src.d_ff + D - 1) // D
    if n_dm_tiles > tier.B_emb_max:
        raise ValueError(f"d_model tiles {n_dm_tiles} > B_emb_max={tier.B_emb_max}")
    if n_dm_tiles > tier.C_norm_max:
        raise ValueError(f"d_model tiles {n_dm_tiles} > C_norm_max={tier.C_norm_max}")
    if max(n_dm_tiles, n_ff_tiles, nq) > tier.F_max:
        raise ValueError("Linear fanin exceeds tier.F_max")

    omega_padded, rope_amp_q12 = compute_static_rope_omega_and_amp(
        hd, D, src.rope_theta, src.rope_type, src.rope_scaling
    )
    layer_w_swas = normalize_layer_window_widths(
        src.arch_type, src.num_layers, tier,
        use_sliding_window=src.use_sliding_window,
        sliding_window=src.sliding_window,
        max_window_layers=src.max_window_layers,
        layer_types=src.layer_types,
    )
    q_scale_val = round_half_floor_scalar(4096.0 / math.sqrt(float(hd)))

    # ------------------------------------------------------------------------
    # Pass A: Exact topology counts (matching archzkp-toy deterministically)
    # ------------------------------------------------------------------------
    n_qk_layers = src.num_layers if src.has_qk_norm else 0
    qk_norm_slots_total = n_qk_layers * (nq + nkv)
    base_layer_drawers = (
        n_dm_tiles + nq + nkv + nkv + (nq + nkv) + nq + n_dm_tiles
        + n_dm_tiles + n_ff_tiles + n_ff_tiles + n_ff_tiles + n_dm_tiles
    )
    n_mid_drawers = n_dm_tiles + src.num_layers * base_layer_drawers + qk_norm_slots_total + n_dm_tiles
    max_mid_capacity = tier.S_cap - 1 - tokenizer.B_V
    if n_mid_drawers > max_mid_capacity:
        raise ValueError(f"Intermediate drawers {n_mid_drawers} > capacity {max_mid_capacity}")

    n_emb_runs = n_dm_tiles
    emb_blocks_total = n_emb_runs * tokenizer.B_tok
    layer_mm = (
        n_dm_tiles * nq + n_dm_tiles * nkv + n_dm_tiles * nkv
        + nq * n_dm_tiles + n_dm_tiles * n_ff_tiles + n_dm_tiles * n_ff_tiles + n_ff_tiles * n_dm_tiles
    )
    n_linear_tiles = src.num_layers * layer_mm + tokenizer.B_tok * n_dm_tiles
    filled_w_blocks = 1 + emb_blocks_total + n_linear_tiles
    if filled_w_blocks > tier.R_cap:
        raise ValueError(f"Weight blocks {filled_w_blocks} > R_cap={tier.R_cap}")
    if n_linear_tiles > tier.I_mm:
        raise ValueError(f"Micro-ops {n_linear_tiles} > I_mm={tier.I_mm}")

    n_lin_slots_total = src.num_layers * (nq + nkv + nkv + n_dm_tiles + n_ff_tiles + n_ff_tiles + n_dm_tiles) + tokenizer.B_V
    n_norm_slots_total = src.num_layers * (2 * n_dm_tiles) + qk_norm_slots_total + n_dm_tiles
    n_norm_grps_total = src.num_layers * 2 + qk_norm_slots_total + 1
    n_rope_total = src.num_layers * (nq + nkv)
    n_swiglu_total = src.num_layers * n_ff_tiles
    n_attn_total = src.num_layers * nq

    if n_lin_slots_total > tier.N_lin:
        raise ValueError(f"Linear slots {n_lin_slots_total} > N_lin={tier.N_lin}")
    if n_norm_slots_total > tier.B_norm or n_norm_grps_total > tier.G_norm:
        raise ValueError("RMSNorm slots/groups exceed tier capacity")
    if n_rope_total > tier.B_rope:
        raise ValueError(f"RoPE slots {n_rope_total} > B_rope={tier.B_rope}")
    if n_swiglu_total > tier.B_swiglu:
        raise ValueError(f"SwiGLU slots {n_swiglu_total} > B_swiglu={tier.B_swiglu}")
    if n_attn_total > tier.B_attn:
        raise ValueError(f"Attention heads {n_attn_total} > B_attn={tier.B_attn}")

    # ------------------------------------------------------------------------
    # Pass B: Pre-sample pool permutations (OS CSPRNG secrets.SystemRandom by default;
    # deterministic np.random.default_rng ONLY when an explicit int shuffle_seed is passed)
    # ------------------------------------------------------------------------
    if shuffle_seed is None:
        sys_rng: Optional[secrets.SystemRandom] = secrets.SystemRandom()
        rng = None
    else:
        sys_rng = None
        rng = np.random.default_rng(int(shuffle_seed))

    def _csprng_sample_no_replace(population: Sequence[int], k: int) -> List[int]:
        assert sys_rng is not None
        pool = list(population)
        n = len(pool)
        if k < 0 or k > n:
            raise ValueError(f"Invalid sample size k={k} for population n={n}")
        for i in range(k):
            j = i + sys_rng.randrange(n - i)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]

    if max_mid_capacity > n_mid_drawers:
        if sys_rng is not None:
            sampled_drawers = _csprng_sample_no_replace(range(1, 1 + max_mid_capacity), n_mid_drawers)
            sampled_drawers.sort()
            chosen_phys = np.array(sampled_drawers, dtype=np.int64)
        else:
            assert rng is not None
            chosen_phys = np.sort(
                rng.choice(np.arange(1, 1 + max_mid_capacity, dtype=np.int64), size=n_mid_drawers, replace=False)
            )
    else:
        chosen_phys = np.arange(1, 1 + n_mid_drawers, dtype=np.int64)

    w_cap = tier.R_cap
    n_single_pool = w_cap - 1 - emb_blocks_total
    item_kinds = [1] * n_emb_runs + [0] * n_single_pool
    if sys_rng is not None:
        perm_item_list = list(range(len(item_kinds)))
        sys_rng.shuffle(perm_item_list)
        emb_bases_list: List[int] = []
        free_single_ids: List[int] = []
        cursor_w = 1
        for it_idx in perm_item_list:
            if item_kinds[it_idx] == 1:
                emb_bases_list.append(cursor_w)
                cursor_w += tokenizer.B_tok
            else:
                free_single_ids.append(cursor_w)
                cursor_w += 1
        assert cursor_w == w_cap
        sys_rng.shuffle(emb_bases_list)
        chosen_lin_wids = np.array(
            _csprng_sample_no_replace(free_single_ids, n_linear_tiles),
            dtype=np.int64,
        )
    else:
        assert rng is not None
        perm_items = rng.permutation(len(item_kinds))
        emb_bases_list = []
        free_single_ids = []
        cursor_w = 1
        for it_idx in perm_items.tolist():
            if item_kinds[it_idx] == 1:
                emb_bases_list.append(cursor_w)
                cursor_w += tokenizer.B_tok
            else:
                free_single_ids.append(cursor_w)
                cursor_w += 1
        assert cursor_w == w_cap
        rng.shuffle(emb_bases_list)
        chosen_lin_wids = rng.choice(np.array(free_single_ids, dtype=np.int64), size=n_linear_tiles, replace=False)

    def perm_indices(cap: int) -> np.ndarray:
        if sys_rng is not None:
            perm_list = list(range(cap))
            sys_rng.shuffle(perm_list)
            return np.array(perm_list, dtype=np.int64)
        assert rng is not None
        return rng.permutation(cap)

    p_emb = perm_indices(tier.B_emb_max)
    p_lin = perm_indices(tier.N_lin)
    p_mm = perm_indices(tier.I_mm)
    p_grp = perm_indices(tier.G_norm)
    p_nslot = perm_indices(tier.B_norm)
    p_rope = perm_indices(tier.B_rope)
    p_swi = perm_indices(tier.B_swiglu)
    p_attn = perm_indices(tier.B_attn)

    def map_drawer(v: Any) -> int:
        if isinstance(v, tuple) and v[0] == "LOGIT":
            return tier.S_cap - tokenizer.B_V + int(v[1])
        vi = int(v)
        if vi == 0:
            return 0
        return int(chosen_phys[vi - 1])

    # ------------------------------------------------------------------------
    # Pass C: Allocate target 44 static tables & stream weights directly into W_packed
    # ------------------------------------------------------------------------
    if verbose:
        print(f"[compile] Allocating W_packed ({w_cap} x {D} x {D} x 3B = {w_cap*D*D*3 / (1024**3):.2f} GiB)...", flush=True)
    W_packed = np.zeros((w_cap, D, D, 3), dtype=np.uint8)

    active_drawer = np.zeros(tier.S_cap, dtype=np.uint32)
    active_drawer[0] = 1
    active_drawer[chosen_phys] = 1
    active_drawer[tier.S_cap - tokenizer.B_V :] = 1

    is_real_emb = np.zeros(tier.B_emb_max, dtype=np.uint32)
    dst_emb = np.ones(tier.B_emb_max, dtype=np.uint32)
    emb_base = np.zeros(tier.B_emb_max, dtype=np.uint32)

    is_real_mm = np.zeros(tier.I_mm, dtype=np.uint32)
    src_X = np.zeros(tier.I_mm, dtype=np.uint32)
    acc_slot = np.zeros(tier.I_mm, dtype=np.uint32)
    wid = np.zeros(tier.I_mm, dtype=np.uint32)

    is_real_lin = np.zeros(tier.N_lin, dtype=np.uint32)
    dst_lin = np.ones(tier.N_lin, dtype=np.uint32)
    res_en = np.zeros(tier.N_lin, dtype=np.uint32)
    src_res = np.zeros(tier.N_lin, dtype=np.uint32)
    fanin_lin = np.zeros(tier.N_lin, dtype=np.uint32)
    beta = np.zeros((tier.N_lin, D), dtype=np.int32)

    b_grp = np.zeros(tier.G_norm, dtype=np.uint32)
    pivot_norm = np.ones(tier.G_norm, dtype=np.uint32)
    count_norm = np.zeros(tier.G_norm, dtype=np.uint32)
    eff_dim = np.ones(tier.G_norm, dtype=np.uint32)
    m_dim = np.zeros(tier.G_norm, dtype=np.uint32)
    eps_scaled = np.ones(tier.G_norm, dtype=np.uint64)
    num_scale = np.full(tier.G_norm, 1 << 24, dtype=np.uint64)

    # Pre-mark active groups and bind idle RMSNorm slots to idle groups (random CSPRNG choice when shuffle_seed is None;
    # first idle group when explicit int shuffle_seed is provided for archzkp-toy bit-exactness)
    active_grp_phys = set(int(p_grp[g]) for g in range(n_norm_grps_total))
    idle_grps = [g_cand for g_cand in range(tier.G_norm) if g_cand not in active_grp_phys]

    is_real_norm = np.zeros(tier.B_norm, dtype=np.uint32)
    src_norm = np.zeros(tier.B_norm, dtype=np.uint32)
    dst_norm = np.ones(tier.B_norm, dtype=np.uint32)
    if not idle_grps:
        grp_id = np.zeros(tier.B_norm, dtype=np.uint32)
    elif sys_rng is not None:
        grp_id = np.array(
            [idle_grps[sys_rng.randrange(len(idle_grps))] for _ in range(tier.B_norm)],
            dtype=np.uint32,
        )
    else:
        grp_id = np.full(tier.B_norm, idle_grps[0], dtype=np.uint32)
    valid_norm_col = np.zeros((tier.B_norm, D), dtype=np.uint32)
    gamma = np.zeros((tier.B_norm, D), dtype=np.int32)

    is_real_rope = np.zeros(tier.B_rope, dtype=np.uint32)
    src_rope = np.zeros(tier.B_rope, dtype=np.uint32)
    dst_rope = np.ones(tier.B_rope, dtype=np.uint32)
    rope_amp = np.zeros(tier.B_rope, dtype=np.uint32)
    Omega = np.zeros((tier.B_rope, D // 2), dtype=np.uint32)

    is_real_swiglu = np.zeros(tier.B_swiglu, dtype=np.uint32)
    src_gate = np.zeros(tier.B_swiglu, dtype=np.uint32)
    src_up = np.zeros(tier.B_swiglu, dtype=np.uint32)
    dst_swiglu = np.ones(tier.B_swiglu, dtype=np.uint32)

    is_real_attn = np.zeros(tier.B_attn, dtype=np.uint32)
    src_Q = np.zeros(tier.B_attn, dtype=np.uint32)
    src_K = np.zeros(tier.B_attn, dtype=np.uint32)
    src_V = np.zeros(tier.B_attn, dtype=np.uint32)
    dst_O = np.ones(tier.B_attn, dtype=np.uint32)
    q_scale = np.zeros(tier.B_attn, dtype=np.uint32)
    W_swa = np.ones(tier.B_attn, dtype=np.uint32)

    next_virt = 1
    lin_slot_cursor = 0
    mm_cursor = 0
    grp_cursor = 0
    nslot_cursor = 0
    rope_cursor = 0
    swi_cursor = 0
    attn_cursor = 0

    def alloc_drawers(count: int) -> List[int]:
        nonlocal next_virt
        ids = list(range(next_virt, next_virt + count))
        next_virt += count
        return ids

    def emit_rmsnorm(in_drawers: Sequence[int], total_dim: int, gamma_1d_q: np.ndarray) -> List[int]:
        nonlocal grp_cursor, nslot_cursor
        gamma_checked = _require_tensor_shape(gamma_1d_q, (total_dim,), "rmsnorm.gamma")
        n_slots = len(in_drawers)
        if n_slots * D < total_dim:
            raise ValueError(f"RMSNorm n_slots*D={n_slots * D} < total_dim={total_dim}")
        out_drawers = alloc_drawers(n_slots)
        g_phys = int(p_grp[grp_cursor])
        grp_cursor += 1
        b_grp[g_phys] = 1
        pivot_norm[g_phys] = map_drawer(out_drawers[0])
        count_norm[g_phys] = n_slots
        eff_dim[g_phys] = total_dim
        m_dim[g_phys] = total_dim
        eps_scaled[g_phys] = compute_eps_scaled(total_dim, src.rms_norm_eps)
        num_scale[g_phys] = exact_norm_scale(total_dim)

        g_pad = np.zeros(n_slots * D, dtype=np.int32)
        g_pad[:total_dim] = gamma_checked
        v_pad = np.zeros(n_slots * D, dtype=np.uint32)
        v_pad[:total_dim] = 1
        for k in range(n_slots):
            s_phys = int(p_nslot[nslot_cursor])
            nslot_cursor += 1
            is_real_norm[s_phys] = 1
            src_norm[s_phys] = map_drawer(in_drawers[k])
            dst_norm[s_phys] = map_drawer(out_drawers[k])
            grp_id[s_phys] = g_phys
            valid_norm_col[s_phys] = v_pad[k * D : (k + 1) * D]
            gamma[s_phys] = g_pad[k * D : (k + 1) * D]
        return out_drawers

    def emit_tiled_linear(
        in_drawers: Sequence[int],
        in_dim: int,
        w_out_in_q: np.ndarray,
        bias_1d_q: Optional[np.ndarray],
        *,
        expected_out_dim: Optional[int] = None,
        res_drawers: Optional[Sequence[int]] = None,
        out_drawers_override: Optional[Sequence[Any]] = None,
        total_out_slots_override: Optional[int] = None,
    ) -> List[Any]:
        nonlocal lin_slot_cursor, mm_cursor
        w_arr = np.asarray(w_out_in_q)
        if w_arr.ndim != 2:
            raise ValueError(f"Linear weight must be 2D, got shape {tuple(int(x) for x in w_arr.shape)}")
        out_dim = int(w_arr.shape[0]) if expected_out_dim is None else int(expected_out_dim)
        _require_tensor_shape(w_arr, (out_dim, in_dim), "tiled_linear.weight")
        if bias_1d_q is not None:
            _require_tensor_shape(bias_1d_q, (out_dim,), "tiled_linear.bias")
        n_in_tiles = len(in_drawers)
        if n_in_tiles != (in_dim + D - 1) // D:
            raise ValueError(f"Linear in_drawers len={n_in_tiles} != ceil(in_dim/D)={(in_dim + D - 1) // D}")
        n_active_out = (out_dim + D - 1) // D
        n_total_out = n_active_out if total_out_slots_override is None else int(total_out_slots_override)
        if n_active_out > n_total_out:
            raise ValueError(f"Linear n_active_out={n_active_out} > n_total_out={n_total_out}")
        out_drawers = list(out_drawers_override) if out_drawers_override is not None else alloc_drawers(n_total_out)

        b_pad = np.zeros(n_total_out * D, dtype=np.int32)
        if bias_1d_q is not None:
            b_pad[:out_dim] = bias_1d_q

        # Process tile-by-tile without allocating a giant transposed copy for LM head
        for u_out in range(n_total_out):
            s_phys = int(p_lin[lin_slot_cursor])
            lin_slot_cursor += 1
            is_real_lin[s_phys] = 1
            dst_lin[s_phys] = map_drawer(out_drawers[u_out])
            has_res = res_drawers is not None
            res_en[s_phys] = 1 if has_res else 0
            src_res[s_phys] = map_drawer(res_drawers[u_out]) if has_res else 0
            fanin_lin[s_phys] = n_in_tiles if u_out < n_active_out else 0
            beta[s_phys] = b_pad[u_out * D : (u_out + 1) * D]

            if u_out < n_active_out:
                c0 = u_out * D
                c1 = min(c0 + D, out_dim)
                w_out_slice = w_arr[c0:c1, :]  # (c1-c0, in_dim)
                for k_in in range(n_in_tiles):
                    r0 = k_in * D
                    r1 = min(r0 + D, in_dim)
                    tile = np.zeros((D, D), dtype=np.int32)
                    tile[: r1 - r0, : c1 - c0] = w_out_slice[:, r0:r1].T
                    w_phys = int(chosen_lin_wids[mm_cursor])
                    W_packed[w_phys] = pack_int20_to_3bytes(tile)
                    m_phys = int(p_mm[mm_cursor])
                    mm_cursor += 1
                    is_real_mm[m_phys] = 1
                    src_X[m_phys] = map_drawer(in_drawers[k_in])
                    acc_slot[m_phys] = s_phys
                    wid[m_phys] = w_phys
        return out_drawers

    def emit_per_head_proj(
        in_drawers: Sequence[int],
        w_heads_q: np.ndarray,  # (n_heads, head_dim, d_model)
        b_heads_q: np.ndarray,  # (n_heads, head_dim)
    ) -> List[int]:
        nonlocal lin_slot_cursor, mm_cursor
        if w_heads_q.ndim != 3 or int(w_heads_q.shape[1]) != hd or int(w_heads_q.shape[2]) != src.d_model:
            raise ValueError(
                f"per_head_proj weight shape mismatch: expected (*, {hd}, {src.d_model}), "
                f"got {tuple(int(x) for x in w_heads_q.shape)}"
            )
        n_heads = int(w_heads_q.shape[0])
        _require_tensor_shape(b_heads_q, (n_heads, hd), "per_head_proj.bias")
        out_drawers = alloc_drawers(n_heads)
        n_in_tiles = len(in_drawers)
        for h in range(n_heads):
            s_phys = int(p_lin[lin_slot_cursor])
            lin_slot_cursor += 1
            is_real_lin[s_phys] = 1
            dst_lin[s_phys] = map_drawer(out_drawers[h])
            res_en[s_phys] = 0
            src_res[s_phys] = 0
            fanin_lin[s_phys] = n_in_tiles
            b_pad = np.zeros(D, dtype=np.int32)
            b_pad[:hd] = b_heads_q[h]
            beta[s_phys] = b_pad
            for k_in in range(n_in_tiles):
                r0 = k_in * D
                r1 = min(r0 + D, src.d_model)
                tile = np.zeros((D, D), dtype=np.int32)
                tile[: r1 - r0, :hd] = w_heads_q[h, :, r0:r1].T
                w_phys = int(chosen_lin_wids[mm_cursor])
                W_packed[w_phys] = pack_int20_to_3bytes(tile)
                m_phys = int(p_mm[mm_cursor])
                mm_cursor += 1
                is_real_mm[m_phys] = 1
                src_X[m_phys] = map_drawer(in_drawers[k_in])
                acc_slot[m_phys] = s_phys
                wid[m_phys] = w_phys
        return out_drawers

    def _validate_vocab_tensor(arr: np.ndarray, name: str) -> np.ndarray:
        a = np.asarray(arr)
        if a.ndim != 2:
            raise ValueError(
                f"Tensor {name!r} must be 2D with shape (V, {src.d_model}) where "
                f"{tokenizer.V_tok} <= V <= {tokenizer.V_pad}, got {tuple(int(x) for x in a.shape)}"
            )
        rows, cols = int(a.shape[0]), int(a.shape[1])
        if cols != src.d_model or rows < tokenizer.V_tok or rows > tokenizer.V_pad:
            raise ValueError(
                f"Tensor {name!r} shape {(rows, cols)} incompatible with d_model={src.d_model} "
                f"and V_tok={tokenizer.V_tok} <= rows <= V_pad={tokenizer.V_pad}"
            )
        return a[: tokenizer.V_tok]

    # 1. Word Embeddings
    embed_raw = _validate_vocab_tensor(src.get_embed_tokens(), "embed_tokens.weight")
    embed_q = quantize_int20(embed_raw)  # (V_tok, d_model)
    cur_hidden = alloc_drawers(n_dm_tiles)
    for u in range(n_dm_tiles):
        c0 = u * D
        c1 = min(c0 + D, src.d_model)
        run_i32 = np.zeros((tokenizer.B_tok * D, D), dtype=np.int32)
        run_i32[: src.vocab_size, : c1 - c0] = embed_q[:, c0:c1]
        base = emb_bases_list[u]
        W_packed[base : base + tokenizer.B_tok] = pack_int20_to_3bytes(run_i32.reshape(tokenizer.B_tok, D, D))
        e_phys = int(p_emb[u])
        is_real_emb[e_phys] = 1
        dst_emb[e_phys] = map_drawer(cur_hidden[u])
        emb_base[e_phys] = base
    if not src.tie_word_embeddings:
        del embed_q  # free early when untied

    # 2. Transformer Layers 0 .. L - 1
    for l_idx in range(src.num_layers):
        if verbose and (l_idx == 0 or (l_idx + 1) % 4 == 0 or l_idx + 1 == src.num_layers):
            print(f"[compile] Layer {l_idx + 1}/{src.num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)
        lw = src.get_layer(l_idx)
        in_norm_arr = _require_tensor_shape(lw.in_norm_gamma, (src.d_model,), f"layer[{l_idx}].input_layernorm.weight")
        post_norm_arr = _require_tensor_shape(
            lw.post_norm_gamma, (src.d_model,), f"layer[{l_idx}].post_attention_layernorm.weight"
        )
        wq_arr = _require_tensor_shape(lw.w_q, (nq * hd, src.d_model), f"layer[{l_idx}].self_attn.q_proj.weight")
        wk_arr = _require_tensor_shape(lw.w_k, (nkv * hd, src.d_model), f"layer[{l_idx}].self_attn.k_proj.weight")
        wv_arr = _require_tensor_shape(lw.w_v, (nkv * hd, src.d_model), f"layer[{l_idx}].self_attn.v_proj.weight")
        wo_arr = _require_tensor_shape(lw.w_o, (src.d_model, nq * hd), f"layer[{l_idx}].self_attn.o_proj.weight")

        in_gamma_q = quantize_int20(in_norm_arr)
        post_gamma_q = quantize_int20(post_norm_arr)
        wq_raw = quantize_int20(wq_arr).reshape(nq, hd, src.d_model)
        wk_raw = quantize_int20(wk_arr).reshape(nkv, hd, src.d_model)
        wv_raw = quantize_int20(wv_arr).reshape(nkv, hd, src.d_model)
        wo_raw = quantize_int20(wo_arr)

        if lw.b_q is not None:
            bq_raw = quantize_int24(
                _require_tensor_shape(lw.b_q, (nq * hd,), f"layer[{l_idx}].self_attn.q_proj.bias")
            ).reshape(nq, hd)
        else:
            bq_raw = np.zeros((nq, hd), dtype=np.int32)
        if lw.b_k is not None:
            bk_raw = quantize_int24(
                _require_tensor_shape(lw.b_k, (nkv * hd,), f"layer[{l_idx}].self_attn.k_proj.bias")
            ).reshape(nkv, hd)
        else:
            bk_raw = np.zeros((nkv, hd), dtype=np.int32)
        if lw.b_v is not None:
            bv_raw = quantize_int24(
                _require_tensor_shape(lw.b_v, (nkv * hd,), f"layer[{l_idx}].self_attn.v_proj.bias")
            ).reshape(nkv, hd)
        else:
            bv_raw = np.zeros((nkv, hd), dtype=np.int32)
        if lw.b_o is not None:
            bo_raw = quantize_int24(
                _require_tensor_shape(lw.b_o, (src.d_model,), f"layer[{l_idx}].self_attn.o_proj.bias")
            )
        else:
            bo_raw = np.zeros(src.d_model, dtype=np.int32)

        wq_inter = interleave_head_half_to_evenodd(wq_raw, hd, axis=1)
        wk_inter = interleave_head_half_to_evenodd(wk_raw, hd, axis=1)
        bq_inter = interleave_head_half_to_evenodd(bq_raw, hd, axis=1)
        bk_inter = interleave_head_half_to_evenodd(bk_raw, hd, axis=1)

        normed_in = emit_rmsnorm(cur_hidden, src.d_model, in_gamma_q)
        q_drawers = emit_per_head_proj(normed_in, wq_inter, bq_inter)
        k_drawers = emit_per_head_proj(normed_in, wk_inter, bk_inter)
        v_drawers = emit_per_head_proj(normed_in, wv_raw, bv_raw)

        if src.has_qk_norm:
            if lw.q_norm_gamma is None or lw.k_norm_gamma is None:
                raise ValueError(f"Layer {l_idx} missing QK-Norm gamma")
            qn_arr = _require_tensor_shape(lw.q_norm_gamma, (hd,), f"layer[{l_idx}].self_attn.q_norm.weight")
            kn_arr = _require_tensor_shape(lw.k_norm_gamma, (hd,), f"layer[{l_idx}].self_attn.k_norm.weight")
            qn_inter = interleave_head_half_to_evenodd(quantize_int20(qn_arr), hd, axis=0)
            kn_inter = interleave_head_half_to_evenodd(quantize_int20(kn_arr), hd, axis=0)
            q_drawers = [emit_rmsnorm([qd], hd, qn_inter)[0] for qd in q_drawers]
            k_drawers = [emit_rmsnorm([kd], hd, kn_inter)[0] for kd in k_drawers]

        q_rot_drawers = alloc_drawers(nq)
        for h in range(nq):
            r_phys = int(p_rope[rope_cursor])
            rope_cursor += 1
            is_real_rope[r_phys] = 1
            src_rope[r_phys] = map_drawer(q_drawers[h])
            dst_rope[r_phys] = map_drawer(q_rot_drawers[h])
            rope_amp[r_phys] = rope_amp_q12
            Omega[r_phys] = omega_padded
        k_rot_drawers = alloc_drawers(nkv)
        for kv in range(nkv):
            r_phys = int(p_rope[rope_cursor])
            rope_cursor += 1
            is_real_rope[r_phys] = 1
            src_rope[r_phys] = map_drawer(k_drawers[kv])
            dst_rope[r_phys] = map_drawer(k_rot_drawers[kv])
            rope_amp[r_phys] = rope_amp_q12
            Omega[r_phys] = omega_padded

        attn_out_drawers = alloc_drawers(nq)
        for h in range(nq):
            kv_idx = h // gqa_group
            a_phys = int(p_attn[attn_cursor])
            attn_cursor += 1
            is_real_attn[a_phys] = 1
            src_Q[a_phys] = map_drawer(q_rot_drawers[h])
            src_K[a_phys] = map_drawer(k_rot_drawers[kv_idx])
            src_V[a_phys] = map_drawer(v_drawers[kv_idx])
            dst_O[a_phys] = map_drawer(attn_out_drawers[h])
            q_scale[a_phys] = q_scale_val
            W_swa[a_phys] = layer_w_swas[l_idx]

        # Per-head zero-padded W_O + residual
        wo_per_head = np.transpose(wo_raw.reshape(src.d_model, nq, hd), (1, 2, 0))  # (nq, hd, d_model)
        bo_pad = np.zeros(n_dm_tiles * D, dtype=np.int32)
        bo_pad[: src.d_model] = bo_raw
        after_attn_hidden = alloc_drawers(n_dm_tiles)
        for u_out in range(n_dm_tiles):
            s_phys = int(p_lin[lin_slot_cursor])
            lin_slot_cursor += 1
            is_real_lin[s_phys] = 1
            dst_lin[s_phys] = map_drawer(after_attn_hidden[u_out])
            res_en[s_phys] = 1
            src_res[s_phys] = map_drawer(cur_hidden[u_out])
            fanin_lin[s_phys] = nq
            beta[s_phys] = bo_pad[u_out * D : (u_out + 1) * D]
            c0 = u_out * D
            c1 = min(c0 + D, src.d_model)
            for h in range(nq):
                tile = np.zeros((D, D), dtype=np.int32)
                tile[:hd, : c1 - c0] = wo_per_head[h, :, c0:c1]
                w_phys = int(chosen_lin_wids[mm_cursor])
                W_packed[w_phys] = pack_int20_to_3bytes(tile)
                m_phys = int(p_mm[mm_cursor])
                mm_cursor += 1
                is_real_mm[m_phys] = 1
                src_X[m_phys] = map_drawer(attn_out_drawers[h])
                acc_slot[m_phys] = s_phys
                wid[m_phys] = w_phys
        cur_hidden = after_attn_hidden

        # Post-attention RMSNorm + SwiGLU MLP + residual
        wg_arr = _require_tensor_shape(lw.w_gate, (src.d_ff, src.d_model), f"layer[{l_idx}].mlp.gate_proj.weight")
        wu_arr = _require_tensor_shape(lw.w_up, (src.d_ff, src.d_model), f"layer[{l_idx}].mlp.up_proj.weight")
        wd_arr = _require_tensor_shape(lw.w_down, (src.d_model, src.d_ff), f"layer[{l_idx}].mlp.down_proj.weight")
        wg_raw = quantize_int20(wg_arr)
        wu_raw = quantize_int20(wu_arr)
        wd_raw = quantize_int20(wd_arr)
        bg_raw = (
            quantize_int24(_require_tensor_shape(lw.b_gate, (src.d_ff,), f"layer[{l_idx}].mlp.gate_proj.bias"))
            if lw.b_gate is not None
            else None
        )
        bu_raw = (
            quantize_int24(_require_tensor_shape(lw.b_up, (src.d_ff,), f"layer[{l_idx}].mlp.up_proj.bias"))
            if lw.b_up is not None
            else None
        )
        bd_raw = (
            quantize_int24(_require_tensor_shape(lw.b_down, (src.d_model,), f"layer[{l_idx}].mlp.down_proj.bias"))
            if lw.b_down is not None
            else None
        )

        normed_mlp = emit_rmsnorm(cur_hidden, src.d_model, post_gamma_q)
        gate_drawers = emit_tiled_linear(normed_mlp, src.d_model, wg_raw, bg_raw, expected_out_dim=src.d_ff)
        up_drawers = emit_tiled_linear(normed_mlp, src.d_model, wu_raw, bu_raw, expected_out_dim=src.d_ff)
        swiglu_drawers = alloc_drawers(n_ff_tiles)
        for u_ff in range(n_ff_tiles):
            sw_phys = int(p_swi[swi_cursor])
            swi_cursor += 1
            is_real_swiglu[sw_phys] = 1
            src_gate[sw_phys] = map_drawer(gate_drawers[u_ff])
            src_up[sw_phys] = map_drawer(up_drawers[u_ff])
            dst_swiglu[sw_phys] = map_drawer(swiglu_drawers[u_ff])
        cur_hidden = emit_tiled_linear(
            swiglu_drawers, src.d_ff, wd_raw, bd_raw, expected_out_dim=src.d_model, res_drawers=cur_hidden
        )

    # 3. Final RMSNorm & LM Head into trailing B_V logit drawers
    final_gamma_q = quantize_int20(_require_tensor_shape(src.get_final_norm_gamma(), (src.d_model,), "final_norm.weight"))
    final_normed = emit_rmsnorm(cur_hidden, src.d_model, final_gamma_q)
    lm_head_q = (
        embed_q
        if src.tie_word_embeddings
        else quantize_int20(_validate_vocab_tensor(src.get_lm_head(), "lm_head.weight"))
    )
    logit_tags = [("LOGIT", b) for b in range(tokenizer.B_V)]
    emit_tiled_linear(
        final_normed, src.d_model, lm_head_q, None,
        expected_out_dim=tokenizer.V_tok,
        out_drawers_override=logit_tags, total_out_slots_override=tokenizer.B_V,
    )

    assert next_virt - 1 == n_mid_drawers
    assert mm_cursor == n_linear_tiles
    assert lin_slot_cursor == n_lin_slots_total
    assert grp_cursor == n_norm_grps_total
    assert nslot_cursor == n_norm_slots_total
    assert rope_cursor == n_rope_total
    assert swi_cursor == n_swiglu_total
    assert attn_cursor == n_attn_total

    tables: Dict[str, np.ndarray] = {
        "active_drawer": active_drawer,
        "W": W_packed,
        "is_real_emb": is_real_emb,
        "dst_emb": dst_emb,
        "emb_base": emb_base,
        "is_real_mm": is_real_mm,
        "src_X": src_X,
        "acc_slot": acc_slot,
        "wid": wid,
        "is_real_lin": is_real_lin,
        "dst_lin": dst_lin,
        "res_en": res_en,
        "src_res": src_res,
        "fanin_lin": fanin_lin,
        "beta": beta,
        "is_real_norm": is_real_norm,
        "src_norm": src_norm,
        "dst_norm": dst_norm,
        "grp_id": grp_id,
        "valid_norm_col": valid_norm_col,
        "gamma": gamma,
        "b_grp": b_grp,
        "pivot_norm": pivot_norm,
        "count_norm": count_norm,
        "eff_dim": eff_dim,
        "m_dim": m_dim,
        "eps_scaled": eps_scaled,
        "num_scale": num_scale,
        "is_real_rope": is_real_rope,
        "src_rope": src_rope,
        "dst_rope": dst_rope,
        "rope_amp": rope_amp,
        "Omega": Omega,
        "is_real_swiglu": is_real_swiglu,
        "src_gate": src_gate,
        "src_up": src_up,
        "dst_swiglu": dst_swiglu,
        "is_real_attn": is_real_attn,
        "src_Q": src_Q,
        "src_K": src_K,
        "src_V": src_V,
        "dst_O": dst_O,
        "q_scale": q_scale,
        "W_swa": W_swa,
    }
    occupancy = {
        "active_drawers": int(active_drawer.sum()),
        "filled_weight_blocks": filled_w_blocks,
        "embed_slots": int(is_real_emb.sum()),
        "linear_micro_ops": int(is_real_mm.sum()),
        "linear_slots": int(is_real_lin.sum()),
        "rmsnorm_slots": int(is_real_norm.sum()),
        "rmsnorm_groups": int(b_grp.sum()),
        "rope_slots": int(is_real_rope.sum()),
        "swiglu_slots": int(is_real_swiglu.sum()),
        "attention_heads": int(is_real_attn.sum()),
    }
    bundle = CompiledBundle(tier=tier, tokenizer=tokenizer, tables=tables, occupancy=occupancy)
    verify_bundle_invariants(bundle)
    if verbose:
        print(f"[compile] Verified 44-table Phase-1 invariants in {time.perf_counter() - t0:.2f}s: {occupancy}", flush=True)
    return bundle


# ============================================================================
# 7. CLI Entry Point
# ============================================================================

def _parse_shuffle_seed(raw: Optional[str]) -> Optional[int]:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() in ("none", "random", "csprng"):
        return None
    if s.lower().startswith("0x"):
        return int(s, 16)
    return int(s, 10)


def _normalize_cli_path(raw: str) -> Path:
    return Path(raw).resolve(strict=False)


def _cli_paths_alias(a: Path, b: Path) -> bool:
    if os.path.normcase(str(a)) == os.path.normcase(str(b)):
        return True
    try:
        if a.exists() and b.exists() and a.samefile(b):
            return True
    except OSError:
        pass
    return False


def _validate_cli_io_paths(
    out_model: str,
    out_tok: str,
    hf_dir: Optional[str],
    tinyllamas_bin: Optional[str],
    tokenizer_dir: Optional[str],
) -> None:
    outputs: List[Tuple[str, Path]] = [
        ("--out-model", _normalize_cli_path(out_model)),
        ("--out-tok", _normalize_cli_path(out_tok)),
    ]
    for flag, op in outputs:
        if op.exists() and op.is_dir():
            raise ValueError(f"Output path {flag} points to an existing directory: {op}")
    if _cli_paths_alias(outputs[0][1], outputs[1][1]):
        raise ValueError("Output paths --out-model and --out-tok must be distinct")

    input_files: List[Tuple[str, Path]] = []
    if tinyllamas_bin:
        input_files.append(("--tinyllamas-bin", _normalize_cli_path(tinyllamas_bin)))
    if hf_dir:
        hdir = _normalize_cli_path(hf_dir)
        input_files.append(("--hf-dir", hdir))
        if hdir.is_dir():
            for fname in (
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors.index.json",
                "model.safetensors",
            ):
                input_files.append((f"--hf-dir/{fname}", _normalize_cli_path(str(hdir / fname))))
            for sf in sorted(hdir.glob("*.safetensors")):
                input_files.append((f"--hf-dir/{sf.name}", _normalize_cli_path(str(sf))))
    if tokenizer_dir:
        tdir = _normalize_cli_path(tokenizer_dir)
        input_files.append(("--tokenizer-dir", tdir))
        if tdir.is_dir():
            for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
                input_files.append((f"--tokenizer-dir/{fname}", _normalize_cli_path(str(tdir / fname))))

    for oflag, op in outputs:
        for iflag, ip in input_files:
            if _cli_paths_alias(op, ip):
                raise ValueError(f"Output path {oflag} must not alias input path {iflag}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ArchZKP Offline HF/.bin/Synthetic Model Compiler -> .azkp_model & .azkp_tok")
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--hf-dir", type=str, help="HuggingFace checkpoint directory (Llama/Qwen2.5/Qwen3/Mistral/Ministral/SmolLM2)")
    src_grp.add_argument("--tinyllamas-bin", type=str, help="Path to karpathy/tinyllamas stories260K.bin")
    src_grp.add_argument("--synthetic", choices=["llama", "qwen2", "qwen3", "mistral"], help="Generate synthetic heterogeneous fixture")

    ap.add_argument("--tier", required=True, choices=list(TIERS.keys()), help="Target container tier (TINY, SMALL, 0.5B, 1.5B, 3B, 8B)")
    ap.add_argument("--out-model", required=True, type=str, help="Output .azkp_model path")
    ap.add_argument("--out-tok", required=True, type=str, help="Output .azkp_tok path")
    ap.add_argument("--tokenizer-dir", type=str, default=None, help="Optional shared tokenizer directory")
    ap.add_argument("--public-v-tok", type=int, default=None, help="Optional explicit public V_tok override")
    ap.add_argument("--eos-token-ids", type=str, default=None, help="Comma-separated EOS token IDs")
    ap.add_argument("--max-layers", type=int, default=None, help="Optional layer truncation for quick tests")
    ap.add_argument("--vocab-size", type=int, default=None, help="Vocab size for --synthetic")
    ap.add_argument("--model-seed", type=int, default=1234, help="Weight RNG seed for --synthetic")
    ap.add_argument(
        "--shuffle-seed",
        type=str,
        default=None,
        help=(
            "Optional explicit integer seed for deterministic test reproduction "
            "(default: None / 'random', shuffling all pools directly via OS CSPRNG secrets.SystemRandom)"
        ),
    )
    ap.add_argument("--verbose", action="store_true", help="Print progress and occupancy")
    args = ap.parse_args(argv)

    _validate_cli_io_paths(args.out_model, args.out_tok, args.hf_dir, args.tinyllamas_bin, args.tokenizer_dir)

    eos_ids = tuple(int(x.strip()) for x in args.eos_token_ids.split(",") if x.strip()) if args.eos_token_ids else None
    shuf = _parse_shuffle_seed(args.shuffle_seed)

    if args.hf_dir:
        source = open_hf_checkpoint_source(
            args.hf_dir,
            tokenizer_dir=args.tokenizer_dir,
            max_layers=args.max_layers,
            public_V_tok=args.public_v_tok,
            eos_token_ids=eos_ids,
        )
    elif args.tinyllamas_bin:
        source = open_tinyllamas_source(
            args.tinyllamas_bin,
            eos_token_ids=eos_ids if eos_ids is not None else (1, 2),
        )
    else:
        source = open_synthetic_source(
            args.synthetic,
            args.tier,
            vocab_size=args.vocab_size,
            eos_token_ids=eos_ids if eos_ids is not None else (1,),
            seed=args.model_seed,
        )

    bundle = compile_streaming_model(source, args.tier, shuffle_seed=shuf, verbose=args.verbose)
    bundle.tokenizer.save(args.out_tok)
    bundle.save_model(args.out_model)
    print(
        f"[OK] Compiled tier={args.tier} arch={source.arch_type} V_tok={bundle.tokenizer.V_tok} "
        f"B_V={bundle.tokenizer.B_V} tok_digest={bundle.tokenizer.digest().hex()[:16]}... "
        f"-> {args.out_model} ({Path(args.out_model).stat().st_size} B)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
