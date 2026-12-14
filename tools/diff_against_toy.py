#!/usr/bin/env python3
"""
Cross-repo bit-exact differential verification driver against archived `archzkp-toy`.

Verifies 100% bit-for-bit equality across:
  1. All 44 compiled static tables + tokenizer_digest (`tools/compile_hf_model.py` == `archzkp-toy`).
  2. Greedy response tokens, padded activation bus `X[S_cap, T, D]`, `Z_logit`, `delta_greedy`,
     and all pool witness tables (including `is_real == 0` idle slots!) across:
       - `archzkp-toy` Python `IncrementalIntegerVM` & `run_batch_witness_vm`
       - `archzkp_serve_q12 --backend=cpu`
       - `archzkp_serve_q12 --backend=cuda` (branchless dense CUDA VM)
       - `archzkp_serve_q12 --backend=imma` (H100 3x3 mixed u8/s8 PTX IMMA frontend)
  3. Models tested: `TINY` (`Mini-Llama`, `Mini-Qwen2`, `Mini-Qwen3`) + `SMALL` (`stories260K` if present).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

import compile_hf_model as prod_compiler  # noqa: E402


def _find_toy_repo(explicit: Optional[str]) -> Path:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.extend([
        REPO_ROOT / "references" / "archzkp-toy",
        REPO_ROOT.parent / "archzkp-toy",
        Path.home() / "projects" / "archzkp-toy",
    ])
    for c in candidates:
        if (c / "arch_zkp" / "compiler" / "compiler.py").exists():
            return c.resolve()
    raise FileNotFoundError(f"Could not locate archzkp-toy repo in {[str(x) for x in candidates]}")


def _read_witness_dump(path: Path) -> Dict[str, np.ndarray]:
    raw = path.read_bytes()
    off = 0
    T, S_cap, D, V_pad, P_len, R_len, has_aux = struct.unpack_from("<7I", raw, off)
    off += 28

    def take_arr(count: int, dtype: str, shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal off
        item = np.dtype(dtype).itemsize
        nbytes = count * item
        arr = np.frombuffer(raw, dtype=dtype, count=count, offset=off).reshape(shape).copy()
        off += nbytes
        return arr

    out: Dict[str, np.ndarray] = {
        "T": np.array([T], dtype=np.int64),
        "X": take_arr(S_cap * T * D, "<i4", (S_cap, T, D)).astype(np.int64),
        "Z_logit": take_arr(T * V_pad, "<i4", (T, V_pad)).astype(np.int64),
        "delta_greedy": take_arr(T * V_pad, "<i8", (T, V_pad)),
    }
    if has_aux:
        def take_vec(dtype: str) -> np.ndarray:
            nonlocal off
            (n,) = struct.unpack_from("<Q", raw, off)
            off += 8
            return take_arr(int(n), dtype, (int(n),))

        out["Y_emb"] = take_vec("<i4").astype(np.int64)
        out["Acc_lin"] = take_vec("<i8")
        out["Y_lin"] = take_vec("<i4").astype(np.int64)
        out["Sigma_grp"] = take_vec("<u8").astype(np.int64)
        out["r_inv"] = take_vec("<u8").astype(np.int64)
        out["Y_norm"] = take_vec("<i4").astype(np.int64)
        out["Y_rope"] = take_vec("<i4").astype(np.int64)
        out["S_silu"] = take_vec("<i4").astype(np.int64)
        out["Y_swiglu"] = take_vec("<i4").astype(np.int64)
        out["S_qk"] = take_vec("<i8")
        out["E_attn"] = take_vec("<u4").astype(np.int64)
        out["O_attn"] = take_vec("<i4").astype(np.int64)
    else:
        raise ValueError(f"Witness dump {path} omitted auxiliary pool tables (has_aux=0)")

    if off != len(raw):
        raise ValueError(f"Witness dump {path} had trailing bytes ({off} != {len(raw)})")
    return out


def _compare_static_tables(toy_cm, prod_bundle: prod_compiler.CompiledBundle, label: str) -> None:
    toy_dig = toy_cm.tokenizer.digest()
    prod_dig = prod_bundle.tokenizer.digest()
    if toy_dig != prod_dig:
        raise AssertionError(f"[{label}] tokenizer_digest mismatch: {prod_dig.hex()} != {toy_dig.hex()}")

    for name, toy_arr in toy_cm.static_field_items():
        prod_arr = prod_bundle.tables[name]
        if name == "W":
            prod_i64 = prod_compiler.unpack_3bytes_to_int32(prod_arr).astype(np.int64)
        else:
            prod_i64 = prod_arr.astype(np.int64)
        if not np.array_equal(toy_arr, prod_i64):
            diff = np.flatnonzero(toy_arr.ravel() != prod_i64.ravel())
            first = int(diff[0])
            raise AssertionError(
                f"[{label}] Static table {name!r} mismatch at flat index {first}: "
                f"prod={prod_i64.ravel()[first]} vs toy={toy_arr.ravel()[first]}"
            )


def _run_serve_and_compare(
    serve_bin: Path,
    model_path: Path,
    tok_path: Path,
    prompt: Sequence[int],
    max_new_tokens: int,
    toy_resp: Sequence[int],
    toy_witness,
    backend: str,
    label: str,
    tmpdir: Path,
) -> List[str]:
    dump_path = tmpdir / f"{label}_{backend}.witness"
    cmd = [
        str(serve_bin),
        "--model", str(model_path),
        "--tokenizer", str(tok_path),
        "--prompt-ids", ",".join(str(x) for x in prompt),
        "--max-new-tokens", str(max_new_tokens),
        "--backend", backend,
        "--dump-witness-bin", str(dump_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}/{backend}] archzkp_serve_q12 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    resp_ids: Optional[List[int]] = None
    stats_line = ""
    for line in proc.stdout.splitlines():
        if line.startswith("tier="):
            stats_line = line
        elif line.startswith("response_ids="):
            rhs = line.split("=", 1)[1].strip()
            resp_ids = [int(x) for x in rhs.split(",") if x.strip()]
    if resp_ids is None:
        raise RuntimeError(f"[{label}/{backend}] Missing response_ids in stdout:\n{proc.stdout}")
    if resp_ids != list(toy_resp):
        raise AssertionError(f"[{label}/{backend}] response_ids mismatch: prod={resp_ids} vs toy={list(toy_resp)}")

    w = _read_witness_dump(dump_path)
    if int(w["T"][0]) != int(toy_witness.T):
        raise AssertionError(f"[{label}/{backend}] Witness T mismatch: prod={int(w['T'][0])} vs toy={int(toy_witness.T)}")

    compared_fields: List[str] = []
    for cname, p_arr in w.items():
        if cname == "T":
            continue
        if not hasattr(toy_witness, cname):
            raise AssertionError(f"[{label}/{backend}] Native witness dump contains unknown field {cname!r}")
        t_raw = np.asarray(getattr(toy_witness, cname), dtype=np.int64)
        if cname in ("X", "Z_logit", "delta_greedy"):
            if t_raw.shape != p_arr.shape:
                raise AssertionError(
                    f"[{label}/{backend}] Witness {cname!r} shape mismatch: prod={p_arr.shape} vs toy={t_raw.shape}"
                )
            t_cmp, p_cmp = t_raw, p_arr
        else:
            t_cmp, p_cmp = t_raw.ravel(), p_arr.ravel()
            if t_cmp.shape != p_cmp.shape:
                raise AssertionError(
                    f"[{label}/{backend}] Witness {cname!r} flat size mismatch: prod={p_cmp.shape} vs toy={t_cmp.shape}"
                )
        if not np.array_equal(t_cmp, p_cmp):
            diff = np.flatnonzero(t_cmp.ravel() != p_cmp.ravel())
            first = int(diff[0])
            raise AssertionError(
                f"[{label}/{backend}] Witness {cname!r} mismatch at idx {first}: "
                f"prod={p_cmp.ravel()[first]} vs toy={t_cmp.ravel()[first]}"
            )
        compared_fields.append(cname)

    if len(compared_fields) < 15:
        raise AssertionError(f"[{label}/{backend}] Expected >= 15 compared witness fields, got {compared_fields}")

    print(
        f"  [BIT-EXACT PASS] {label:<18s} backend={backend:<4s} "
        f"fields={len(compared_fields)} ({','.join(compared_fields)}) resp={resp_ids} ({stats_line})",
        flush=True,
    )
    return compared_fields


def _run_compiler_negative_tests(tmpdir: Path, serve_bin: Optional[Path], valid_model: Optional[Path], valid_tok: Optional[Path]) -> None:
    def write_safetensors(path: Path, header_obj: dict, payload: bytes) -> None:
        hdr = json.dumps(header_obj).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + payload)

    # M-4: negative safetensors shape rejected
    neg_st = tmpdir / "neg_shape.safetensors"
    write_safetensors(neg_st, {"w": {"dtype": "F32", "shape": [-2, -2], "data_offsets": [0, 16]}}, b"\x00" * 16)
    try:
        prod_compiler.LazySafetensorsReader([neg_st])
        raise AssertionError("Expected LazySafetensorsReader to reject negative shape")
    except ValueError:
        pass

    # M-4 / L-3: duplicate tensor key across shards rejected
    s1 = tmpdir / "dup1.safetensors"
    s2 = tmpdir / "dup2.safetensors"
    write_safetensors(s1, {"dup_w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}, b"\x00" * 16)
    write_safetensors(s2, {"dup_w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}, b"\x00" * 16)
    try:
        prod_compiler.LazySafetensorsReader([s1, s2])
        raise AssertionError("Expected LazySafetensorsReader to reject duplicate shard key")
    except ValueError:
        pass

    # M-4: negative token ID in tokenizer.json rejected
    tok_dir = tmpdir / "bad_tok_dir"
    tok_dir.mkdir(exist_ok=True)
    (tok_dir / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"bad": -3, "ok": 0}}}), encoding="utf-8")
    try:
        prod_compiler._resolve_hf_tokenizer(tok_dir, {"vocab_size": 4, "eos_token_id": 0})
        raise AssertionError("Expected _resolve_hf_tokenizer to reject negative token ID")
    except ValueError:
        pass

    # L-3: llama3 high_freq_factor == low_freq_factor -> ValueError (no ZeroDivisionError)
    try:
        prod_compiler.compute_static_rope_omega_and_amp(
            16, 16, 10000.0,
            rope_type="llama3",
            rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 2.0, "high_freq_factor": 2.0, "original_max_position_embeddings": 8192},
        )
        raise AssertionError("Expected ValueError for llama3 high == low")
    except ValueError:
        pass

    # L-3: yarn rope_theta == 1.0 -> ValueError (no ZeroDivisionError)
    try:
        prod_compiler.compute_static_rope_omega_and_amp(
            16, 16, 1.0,
            rope_type="yarn",
            rope_scaling={"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 4096},
        )
        raise AssertionError("Expected ValueError for yarn rope_theta <= 1")
    except ValueError:
        pass

    # L-3: mismatched nested rope_parameters rejected by open_hf_source
    bad_hf = tmpdir / "bad_hf_rope"
    bad_hf.mkdir(exist_ok=True)
    write_safetensors(bad_hf / "model.safetensors", {"model.embed_tokens.weight": {"dtype": "F32", "shape": [4, 16], "data_offsets": [0, 256]}}, b"\x00" * 256)
    (bad_hf / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {"a": 0, "b": 1, "c": 2, "d": 3}}}), encoding="utf-8")
    (bad_hf / "config.json").write_text(json.dumps({
        "model_type": "llama",
        "vocab_size": 4,
        "hidden_size": 16,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "tie_word_embeddings": True,
        "eos_token_id": 0,
        "rope_parameters": {
            "full_attention": {"rope_theta": 10000.0},
            "sliding_attention": {"rope_theta": 500000.0},
        },
    }), encoding="utf-8")
    try:
        prod_compiler.open_hf_checkpoint_source(bad_hf)
        raise AssertionError("Expected ValueError for distinct per-layer rope_parameters")
    except ValueError as exc:
        if "distinct per-layer rope_parameters" not in str(exc):
            raise AssertionError(f"Unexpected ValueError message: {exc}") from exc

    # L-2 / M-3: CLI rejects negative and u32-overflowing prompt IDs and max-new-tokens
    if serve_bin is not None and valid_model is not None and valid_tok is not None:
        for bad_args in (
            ["--prompt-ids", "4294967298,-5", "--max-new-tokens", "2"],
            ["--prompt-ids", "2,3", "--max-new-tokens", "-1"],
        ):
            proc = subprocess.run(
                [str(serve_bin), "--model", str(valid_model), "--tokenizer", str(valid_tok), "--backend", "cpu", *bad_args],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode == 0:
                raise AssertionError(f"Expected CLI to reject {bad_args}, but exited 0:\n{proc.stdout}")

    # Default shuffle_seed=None OS-CSPRNG (secrets.SystemRandom) non-determinism & type-safety checks
    csprng_src = prod_compiler.open_synthetic_source("qwen3", "TINY", vocab_size=48, eos_token_ids=(1,), seed=1234)
    b_cs1 = prod_compiler.compile_streaming_model(csprng_src, "TINY")
    b_cs2 = prod_compiler.compile_streaming_model(csprng_src, "TINY")
    if (
        np.array_equal(b_cs1.tables["active_drawer"], b_cs2.tables["active_drawer"])
        and np.array_equal(b_cs1.tables["wid"], b_cs2.tables["wid"])
        and np.array_equal(b_cs1.tables["grp_id"], b_cs2.tables["grp_id"])
    ):
        raise AssertionError("Expected two default compile_streaming_model() calls (shuffle_seed=None) to differ via OS CSPRNG")
    if prod_compiler._parse_shuffle_seed(None) is not None or prod_compiler._parse_shuffle_seed("random") is not None:
        raise AssertionError("Expected _parse_shuffle_seed(None/'random') to return None for secrets.SystemRandom")
    if prod_compiler._parse_shuffle_seed("0") != 0:
        raise AssertionError("Expected _parse_shuffle_seed('0') == 0")
    for bad_seed in (True, False, b"\x00" * 32):
        try:
            prod_compiler.compile_streaming_model(csprng_src, "TINY", shuffle_seed=bad_seed)  # type: ignore[arg-type]
            raise AssertionError(f"Expected TypeError for non-int shuffle_seed={bad_seed!r}")
        except TypeError:
            pass

    # Round-2 strict tensor rank & axis-length validation regressions
    # 1) Transposed (in, out) q_proj weight on TINY qwen2 (expected (32, 16), pass (16, 32)) -> ValueError
    q2_src = prod_compiler.open_synthetic_source("qwen2", "TINY", vocab_size=48, eos_token_ids=(1,), seed=1234)
    q2_l0 = q2_src.get_layer(0)
    assert q2_l0.w_q.shape == (32, 16)
    bad_qproj_layer = prod_compiler.DenseLayerWeights(
        in_norm_gamma=q2_l0.in_norm_gamma,
        w_q=q2_l0.w_q.T.copy(),  # transposed (16, 32) instead of (32, 16)!
        w_k=q2_l0.w_k,
        w_v=q2_l0.w_v,
        w_o=q2_l0.w_o,
        b_q=q2_l0.b_q,
        b_k=q2_l0.b_k,
        b_v=q2_l0.b_v,
        post_norm_gamma=q2_l0.post_norm_gamma,
        w_gate=q2_l0.w_gate,
        w_up=q2_l0.w_up,
        w_down=q2_l0.w_down,
    )
    bad_qproj_src = prod_compiler.StreamingModelSource(
        **{**q2_src.__dict__, "get_layer": lambda _idx: bad_qproj_layer}
    )
    try:
        prod_compiler.compile_streaming_model(bad_qproj_src, "TINY", shuffle_seed=0)
        raise AssertionError("Expected ValueError for transposed (16, 32) q_proj weight")
    except ValueError:
        pass

    # 2) 1-element (1,) RMSNorm gamma (must not broadcast across d_model) -> ValueError
    bad_gamma_layer = prod_compiler.DenseLayerWeights(
        in_norm_gamma=np.ones((1,), dtype=np.float64),
        w_q=q2_l0.w_q,
        w_k=q2_l0.w_k,
        w_v=q2_l0.w_v,
        w_o=q2_l0.w_o,
        b_q=q2_l0.b_q,
        b_k=q2_l0.b_k,
        b_v=q2_l0.b_v,
        post_norm_gamma=q2_l0.post_norm_gamma,
        w_gate=q2_l0.w_gate,
        w_up=q2_l0.w_up,
        w_down=q2_l0.w_down,
    )
    bad_gamma_src = prod_compiler.StreamingModelSource(
        **{**q2_src.__dict__, "get_layer": lambda _idx: bad_gamma_layer}
    )
    try:
        prod_compiler.compile_streaming_model(bad_gamma_src, "TINY", shuffle_seed=0)
        raise AssertionError("Expected ValueError for (1,) broadcast RMSNorm gamma")
    except ValueError:
        pass

    # 3) 1-element (1,) QK-Norm gamma on TINY qwen3 -> ValueError
    q3_src = prod_compiler.open_synthetic_source("qwen3", "TINY", vocab_size=48, eos_token_ids=(1,), seed=1234)
    q3_l0 = q3_src.get_layer(0)
    bad_qknorm_layer = prod_compiler.DenseLayerWeights(
        in_norm_gamma=q3_l0.in_norm_gamma,
        w_q=q3_l0.w_q,
        w_k=q3_l0.w_k,
        w_v=q3_l0.w_v,
        w_o=q3_l0.w_o,
        q_norm_gamma=np.ones((1,), dtype=np.float64),
        k_norm_gamma=q3_l0.k_norm_gamma,
        post_norm_gamma=q3_l0.post_norm_gamma,
        w_gate=q3_l0.w_gate,
        w_up=q3_l0.w_up,
        w_down=q3_l0.w_down,
    )
    bad_qknorm_src = prod_compiler.StreamingModelSource(
        **{**q3_src.__dict__, "get_layer": lambda idx: bad_qknorm_layer if idx == 0 else q3_src.get_layer(idx)}
    )
    try:
        prod_compiler.compile_streaming_model(bad_qknorm_src, "TINY", shuffle_seed=0)
        raise AssertionError("Expected ValueError for (1,) broadcast QK-Norm gamma")
    except ValueError:
        pass

    # 4) Oversized columns in linear gate_proj weight (48, 20) instead of (48, 16) -> ValueError
    bad_cols_layer = prod_compiler.DenseLayerWeights(
        in_norm_gamma=q2_l0.in_norm_gamma,
        w_q=q2_l0.w_q,
        w_k=q2_l0.w_k,
        w_v=q2_l0.w_v,
        w_o=q2_l0.w_o,
        b_q=q2_l0.b_q,
        b_k=q2_l0.b_k,
        b_v=q2_l0.b_v,
        post_norm_gamma=q2_l0.post_norm_gamma,
        w_gate=np.zeros((q2_src.d_ff, q2_src.d_model + 4), dtype=np.float64),
        w_up=q2_l0.w_up,
        w_down=q2_l0.w_down,
    )
    bad_cols_src = prod_compiler.StreamingModelSource(
        **{**q2_src.__dict__, "get_layer": lambda _idx: bad_cols_layer}
    )
    try:
        prod_compiler.compile_streaming_model(bad_cols_src, "TINY", shuffle_seed=0)
        raise AssertionError("Expected ValueError for oversized gate_proj columns")
    except ValueError:
        pass

    # 5) Short embed_tokens rows (< V_tok) -> ValueError
    bad_emb_src = prod_compiler.StreamingModelSource(
        **{**q2_src.__dict__, "get_embed_tokens": lambda: np.zeros((q2_src.vocab_size - 1, q2_src.d_model), dtype=np.float64)}
    )
    try:
        prod_compiler.compile_streaming_model(bad_emb_src, "TINY", shuffle_seed=0)
        raise AssertionError("Expected ValueError for embed_tokens rows < V_tok")
    except ValueError:
        pass

    # Round-3 polish regressions:
    # 6) HF YaRN fallback to top-level config.max_position_embeddings (omitted & None) + preserve explicit nested value
    yarn_dir = tmpdir / "hf_yarn_fallback"
    yarn_dir.mkdir(exist_ok=True)
    write_safetensors(
        yarn_dir / "model.safetensors",
        {"model.embed_tokens.weight": {"dtype": "F32", "shape": [4, 16], "data_offsets": [0, 256]}},
        b"\x00" * 256,
    )
    (yarn_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"a": 0, "b": 1, "c": 2, "d": 3}}}), encoding="utf-8"
    )
    base_hf_cfg = {
        "model_type": "llama",
        "vocab_size": 4,
        "hidden_size": 16,
        "intermediate_size": 16,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": None,  # explicit null must default to num_attention_heads
        "max_position_embeddings": 8192,
        "tie_word_embeddings": True,
        "eos_token_id": 0,
        "rope_theta": 10000.0,
    }
    # 6a) Omitted original_max_position_embeddings + num_key_value_heads: null
    cfg_omit = {**base_hf_cfg, "rope_scaling": {"rope_type": "yarn", "factor": 4.0}}
    (yarn_dir / "config.json").write_text(json.dumps(cfg_omit), encoding="utf-8")
    src_omit = prod_compiler.open_hf_checkpoint_source(yarn_dir)
    if src_omit.n_kv_heads != 2:
        raise AssertionError(f"Expected num_key_value_heads=None to default to n_q=2, got {src_omit.n_kv_heads}")
    if not src_omit.rope_scaling or float(src_omit.rope_scaling["original_max_position_embeddings"]) != 8192.0:
        raise AssertionError(f"Expected YaRN fallback original_max_position_embeddings=8192, got {src_omit.rope_scaling}")
    om_omit, amp_omit = prod_compiler.compute_static_rope_omega_and_amp(
        src_omit.head_dim, 16, src_omit.rope_theta, src_omit.rope_type, src_omit.rope_scaling
    )
    om_ref, amp_ref = prod_compiler.compute_static_rope_omega_and_amp(
        src_omit.head_dim, 16, 10000.0, "yarn", {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 8192}
    )
    if not np.array_equal(om_omit, om_ref) or amp_omit != amp_ref:
        raise AssertionError("YaRN fallback to config.max_position_embeddings did not match explicit original_max_position_embeddings")

    # 6b) Explicit null original_max_position_embeddings falls back to config.max_position_embeddings
    cfg_null = {
        **base_hf_cfg,
        "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": None},
    }
    (yarn_dir / "config.json").write_text(json.dumps(cfg_null), encoding="utf-8")
    src_null = prod_compiler.open_hf_checkpoint_source(yarn_dir)
    if not src_null.rope_scaling or float(src_null.rope_scaling["original_max_position_embeddings"]) != 8192.0:
        raise AssertionError(f"Expected YaRN null original_max_position_embeddings fallback=8192, got {src_null.rope_scaling}")

    # 6c) Explicit nested original_max_position_embeddings is preserved over top-level max_position_embeddings
    cfg_explicit = {
        **base_hf_cfg,
        "max_position_embeddings": 32768,
        "rope_scaling": {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 4096},
    }
    (yarn_dir / "config.json").write_text(json.dumps(cfg_explicit), encoding="utf-8")
    src_explicit = prod_compiler.open_hf_checkpoint_source(yarn_dir)
    if not src_explicit.rope_scaling or float(src_explicit.rope_scaling["original_max_position_embeddings"]) != 4096.0:
        raise AssertionError(
            f"Expected explicit nested original_max_position_embeddings=4096 to be preserved, got {src_explicit.rope_scaling}"
        )

    # 6d) Direct compute_static_rope_omega_and_amp max_position_embeddings fallback
    om_dir, amp_dir = prod_compiler.compute_static_rope_omega_and_amp(
        8, 16, 10000.0, "yarn", {"rope_type": "yarn", "factor": 4.0}, max_position_embeddings=8192
    )
    if not np.array_equal(om_dir, om_ref) or amp_dir != amp_ref:
        raise AssertionError("Direct compute_static_rope_omega_and_amp max_position_embeddings fallback mismatch")

    # 7) compile_hf_model.py CLI rejects --out-tok colliding with --out-model or input files
    coll_path = tmpdir / "collide.azkp"
    try:
        prod_compiler.main([
            "--synthetic", "llama", "--tier", "TINY",
            "--out-model", str(coll_path), "--out-tok", str(coll_path),
        ])
        raise AssertionError("Expected compile_hf_model.main to reject identical --out-model and --out-tok")
    except ValueError:
        pass
    try:
        prod_compiler.main([
            "--hf-dir", str(yarn_dir), "--tier", "TINY",
            "--out-model", str(yarn_dir / "config.json"), "--out-tok", str(tmpdir / "ok.tok"),
        ])
        raise AssertionError("Expected compile_hf_model.main to reject --out-model aliasing config.json")
    except ValueError:
        pass

    # 8) archzkp_serve_q12 CLI rejects output/input path aliasing
    if serve_bin is not None and valid_model is not None and valid_tok is not None:
        alias_out = tmpdir / "serve_alias.out"
        for bad_path_args in (
            ["--dump-witness-bin", str(alias_out), "--async-job-json", str(alias_out)],
            ["--async-job-json", str(valid_model)],
            ["--dump-witness-bin", str(valid_tok)],
        ):
            proc = subprocess.run(
                [
                    str(serve_bin), "--model", str(valid_model), "--tokenizer", str(valid_tok),
                    "--prompt-ids", "2,3", "--max-new-tokens", "1", "--backend", "cpu",
                    *bad_path_args,
                ],
                capture_output=True, text=True, check=False,
            )
            if proc.returncode == 0:
                raise AssertionError(f"Expected archzkp_serve_q12 to reject aliasing {bad_path_args}, got 0")

    print("[PASS] M-4 / L-2 / L-3 / OS-CSPRNG / strict tensor-shape / R3 YaRN+KV+path-collision checks", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Bit-exact differential regression against archzkp-toy")
    ap.add_argument("--toy-repo", type=str, default=None, help="Path to archived archzkp-toy repo")
    ap.add_argument("--serve-bin", type=str, default=None, help="Path to compiled archzkp_serve_q12 binary")
    ap.add_argument(
        "--compiler-only",
        action="store_true",
        help="Explicitly skip native VM comparison and verify static-table compiler parity only",
    )
    ap.add_argument("--backends", type=str, default="cpu", help="Comma-separated backends to test (cpu,cuda,imma)")
    ap.add_argument("--stories260k-bin", type=str, default=None, help="Optional path to stories260K.bin for SMALL tier")
    ap.add_argument("--max-new-tokens", type=int, default=6, help="Tokens to generate per model")
    args = ap.parse_args(argv)

    if args.compiler_only and args.serve_bin:
        ap.error("--compiler-only cannot be combined with --serve-bin")
    if not args.compiler_only and not args.serve_bin:
        ap.error("--serve-bin is required unless --compiler-only is explicitly specified")

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    if not args.compiler_only:
        if not backends:
            ap.error("--backends must specify at least one non-empty backend (cpu, cuda, imma)")
        valid_backends = {"cpu", "cuda", "imma"}
        invalid_be = [b for b in backends if b not in valid_backends]
        if invalid_be:
            ap.error(f"Unsupported backend(s) in --backends: {invalid_be} (expected subset of {sorted(valid_backends)})")

    serve_bin = Path(args.serve_bin).resolve() if args.serve_bin else None
    if serve_bin is not None and not serve_bin.is_file():
        ap.error(f"--serve-bin path does not exist or is not a file: {serve_bin}")

    toy_root = _find_toy_repo(args.toy_repo)
    sys.path.insert(0, str(toy_root))

    from arch_zkp.compiler.compiler import compile_dense_transformer  # type: ignore
    from arch_zkp.compiler.model_ir import make_toy_heterogeneous_spec  # type: ignore
    from arch_zkp.compiler.tinyllamas_io import load_tinyllamas_checkpoint_spec  # type: ignore
    from arch_zkp.vm.integer_vm import IncrementalIntegerVM, run_batch_witness_vm  # type: ignore

    stories_bin: Optional[Path] = None
    if args.stories260k_bin:
        stories_bin = Path(args.stories260k_bin)
    else:
        cand = toy_root / ".cache" / "stories260K" / "stories260K.bin"
        if cand.exists():
            stories_bin = cand

    compared_fields_summary: Optional[List[str]] = None
    native_comparisons_run = 0

    with tempfile.TemporaryDirectory(prefix="archzkp_diff_toy_") as td:
        tmpdir = Path(td)

        # 1. TINY heterogeneous models: Mini-Llama, Mini-Qwen2, Mini-Qwen3
        tiny_prompt = [2, 5, 11, 7]
        first_model: Optional[Path] = None
        first_tok: Optional[Path] = None
        for arch in ("llama", "qwen2", "qwen3"):
            label = f"TINY_{arch}"
            toy_spec = make_toy_heterogeneous_spec(arch, vocab_size=48, eos_token_ids=(1,), seed=1234)
            toy_cm = compile_dense_transformer(toy_spec, "TINY", shuffle_seed=20261209)

            prod_src = prod_compiler.open_synthetic_source(arch, "TINY", vocab_size=48, eos_token_ids=(1,), seed=1234)
            prod_bundle = prod_compiler.compile_streaming_model(prod_src, "TINY", shuffle_seed=20261209)
            _compare_static_tables(toy_cm, prod_bundle, label)
            toy_cm_zero = compile_dense_transformer(toy_spec, "TINY", shuffle_seed=0)
            prod_bundle_zero = prod_compiler.compile_streaming_model(prod_src, "TINY", shuffle_seed=0)
            _compare_static_tables(toy_cm_zero, prod_bundle_zero, f"{label}_seed0")
            print(f"[TABLE-EXACT PASS] {label}: all 44 static tables + tokenizer_digest match archzkp-toy (seeds 0 & 20261209)!", flush=True)

            toy_vm = IncrementalIntegerVM(toy_cm)
            toy_resp, _ = toy_vm.generate_greedy(tiny_prompt, args.max_new_tokens)
            toy_wit = run_batch_witness_vm(toy_cm, tiny_prompt, toy_resp, args.max_new_tokens)

            if serve_bin is not None:
                m_path = tmpdir / f"{label}.azkp_model"
                t_path = tmpdir / f"{label}.azkp_tok"
                prod_bundle.tokenizer.save(t_path)
                prod_bundle.save_model(m_path)
                if first_model is None:
                    first_model, first_tok = m_path, t_path
                for be in backends:
                    fields = _run_serve_and_compare(
                        serve_bin, m_path, t_path, tiny_prompt, args.max_new_tokens,
                        toy_resp, toy_wit, be, label, tmpdir,
                    )
                    compared_fields_summary = fields
                    native_comparisons_run += 1

        _run_compiler_negative_tests(tmpdir, serve_bin, first_model, first_tok)

        # 2. SMALL real pretrained HuggingFace karpathy/tinyllamas stories260K
        if stories_bin is not None and stories_bin.exists():
            label = "SMALL_stories260K"
            small_prompt = [1, 15, 29, 44, 12]
            toy_spec = load_tinyllamas_checkpoint_spec(stories_bin, eos_token_ids=(1, 2))
            toy_cm = compile_dense_transformer(toy_spec, "SMALL", shuffle_seed=20261209)

            prod_src = prod_compiler.open_tinyllamas_source(stories_bin, eos_token_ids=(1, 2))
            prod_bundle = prod_compiler.compile_streaming_model(prod_src, "SMALL", shuffle_seed=20261209)
            _compare_static_tables(toy_cm, prod_bundle, label)
            print(f"[TABLE-EXACT PASS] {label}: all 44 static tables + tokenizer_digest match archzkp-toy!", flush=True)

            toy_vm = IncrementalIntegerVM(toy_cm)
            toy_resp, _ = toy_vm.generate_greedy(small_prompt, args.max_new_tokens)
            toy_wit = run_batch_witness_vm(toy_cm, small_prompt, toy_resp, args.max_new_tokens)

            if serve_bin is not None:
                m_path = tmpdir / f"{label}.azkp_model"
                t_path = tmpdir / f"{label}.azkp_tok"
                prod_bundle.tokenizer.save(t_path)
                prod_bundle.save_model(m_path)
                for be in backends:
                    fields = _run_serve_and_compare(
                        serve_bin, m_path, t_path, small_prompt, args.max_new_tokens,
                        toy_resp, toy_wit, be, label, tmpdir,
                    )
                    compared_fields_summary = fields
                    native_comparisons_run += 1
        else:
            print("[INFO] stories260K.bin not found; skipped SMALL_stories260K check", flush=True)

    if args.compiler_only:
        print(
            "[ALL PASS] diff_against_toy.py: 100% static-table compiler parity verified "
            "(native VM execution skipped via --compiler-only)",
            flush=True,
        )
        return 0

    if native_comparisons_run == 0 or compared_fields_summary is None:
        raise RuntimeError("No native VM backend comparisons were executed")

    print(
        f"[ALL PASS] diff_against_toy.py: 100% bit-exact parity verified across "
        f"backends={backends} ({native_comparisons_run} runs) and "
        f"{len(compared_fields_summary)} witness fields ({', '.join(compared_fields_summary)})!",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
