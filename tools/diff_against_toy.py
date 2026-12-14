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
) -> None:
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
    checks = [
        ("X", toy_witness.X, w["X"]),
        ("Z_logit", toy_witness.Z_logit, w["Z_logit"]),
        ("delta_greedy", toy_witness.delta_greedy, w["delta_greedy"]),
        ("Y_emb", toy_witness.Y_emb.ravel(), w["Y_emb"]),
        ("Acc_lin", toy_witness.Acc_lin.ravel(), w["Acc_lin"]),
        ("Y_lin", toy_witness.Y_lin.ravel(), w["Y_lin"]),
        ("Sigma_grp", toy_witness.Sigma_grp.ravel(), w["Sigma_grp"]),
        ("r_inv", toy_witness.r_inv.ravel(), w["r_inv"]),
        ("Y_norm", toy_witness.Y_norm.ravel(), w["Y_norm"]),
        ("Y_rope", toy_witness.Y_rope.ravel(), w["Y_rope"]),
        ("S_silu", toy_witness.S_silu.ravel(), w["S_silu"]),
        ("Y_swiglu", toy_witness.Y_swiglu.ravel(), w["Y_swiglu"]),
        ("S_qk", toy_witness.S_qk.ravel(), w["S_qk"]),
        ("E_attn", toy_witness.E_attn.ravel(), w["E_attn"]),
        ("O_attn", toy_witness.O_attn.ravel(), w["O_attn"]),
    ]
    for cname, t_arr, p_arr in checks:
        if not np.array_equal(t_arr, p_arr):
            diff = np.flatnonzero(t_arr.ravel() != p_arr.ravel())
            first = int(diff[0])
            raise AssertionError(
                f"[{label}/{backend}] Witness {cname!r} mismatch at idx {first}: "
                f"prod={p_arr.ravel()[first]} vs toy={t_arr.ravel()[first]}"
            )
    print(f"  [BIT-EXACT PASS] {label:<18s} backend={backend:<4s} resp={resp_ids} ({stats_line})", flush=True)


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

    print("[PASS] M-4 / L-2 / L-3 / OS-CSPRNG compiler & CLI negative security checks", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Bit-exact differential regression against archzkp-toy")
    ap.add_argument("--toy-repo", type=str, default=None, help="Path to archived archzkp-toy repo")
    ap.add_argument("--serve-bin", type=str, default=None, help="Path to compiled archzkp_serve_q12 binary")
    ap.add_argument("--backends", type=str, default="cpu", help="Comma-separated backends to test (cpu,cuda,imma)")
    ap.add_argument("--stories260k-bin", type=str, default=None, help="Optional path to stories260K.bin for SMALL tier")
    ap.add_argument("--max-new-tokens", type=int, default=6, help="Tokens to generate per model")
    args = ap.parse_args(argv)

    toy_root = _find_toy_repo(args.toy_repo)
    sys.path.insert(0, str(toy_root))

    from arch_zkp.compiler.compiler import compile_dense_transformer  # type: ignore
    from arch_zkp.compiler.model_ir import make_toy_heterogeneous_spec  # type: ignore
    from arch_zkp.compiler.tinyllamas_io import load_tinyllamas_checkpoint_spec  # type: ignore
    from arch_zkp.vm.integer_vm import IncrementalIntegerVM, run_batch_witness_vm  # type: ignore

    serve_bin = Path(args.serve_bin).resolve() if args.serve_bin else None
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]

    stories_bin: Optional[Path] = None
    if args.stories260k_bin:
        stories_bin = Path(args.stories260k_bin)
    else:
        cand = toy_root / ".cache" / "stories260K" / "stories260K.bin"
        if cand.exists():
            stories_bin = cand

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
                    _run_serve_and_compare(
                        serve_bin, m_path, t_path, tiny_prompt, args.max_new_tokens,
                        toy_resp, toy_wit, be, label, tmpdir,
                    )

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
                    _run_serve_and_compare(
                        serve_bin, m_path, t_path, small_prompt, args.max_new_tokens,
                        toy_resp, toy_wit, be, label, tmpdir,
                    )
        else:
            print("[INFO] stories260K.bin not found; skipped SMALL_stories260K check", flush=True)

    print("[ALL PASS] diff_against_toy.py: 100% bit-exact parity verified!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
