# `archzkp` — 128-Bit Production Zero-Knowledge Architecture-Hiding LLM Inference System

Production-scale **C++20 / CUDA (H100)** prover, verifier, and decoupled `INT8 Tensor Core` (`Q12.12`) inference engine for **Blind Tile-Bus Zero-Knowledge Architecture-Hiding Dense LLM Inference**, evolving from the formally verified tiny-model reference baseline (`archzkp-toy` `v1.0-toy-archive`).

- **Master Architecture & 18-Technique Optimization Plan**: [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md)

---

## 1. Core Properties & Container Tiers

Under a shared public tokenizer, container tier (`1B` or `8B`), realized padded sequence length $T$, and padded response length $K_{\text{pad}}$, structurally distinct Dense Transformer architectures (`Llama 3.2/3.1`, `Qwen2.5`, `Qwen3`, `SmolLM2` — differing in depth $L$, hidden/FFN widths, GQA ratios, QKV biases, per-head `QK-Norm`, full causal vs. sliding-window attention $W_{\text{swa}}$, RoPE/YaRN scaling, and tied/untied LM heads) produce **byte-for-byte structurally isomorphic** commitments and proofs at **128-bit non-interactive security** with **`0-bit` overflow-refusal leakage**.

| Tier | $S_{\text{cap}}$ | $D$ | $R_{\text{cap}} = I_{\text{mm}}$ | $B_{\text{attn}}$ | Target Checkpoints | Target $\|\pi_{\text{infer}}\|$ ($T=512$, `ca` / `d3`) | Single-H100 Resident HBM ($T=1024$) |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`TINY`** | $128$ | $16$ | $2,048$ | $8$ | Regression & bit-exact parity vs. `archzkp-toy` | Sub-MiB | `< 0.1 GiB` |
| **`1B`** | $8,192$ | $128$ | $131,072$ | $512$ | `SmolLM2-135M/360M`, `Qwen2.5-0.5B`, `Qwen3-0.6B`, `Llama-3.2-1B` | **`3.24–4.13 MiB`** / `4.67–5.80 MiB` ($T=16..512$) | **`4.5 GiB`** / `80 GiB` |
| **`8B`** | $32,768$ | $128$ | $524,288$ | $2,048$ | `Qwen2.5-1.5B/3B/7B`, `Qwen3-1.7B/4B/8B`, `Llama-3.2-3B / 3.1-8B` | **`4.12–6.46 MiB`** / `6.00–8.68 MiB` ($T=16..512$) | **`26.8 GiB`** / `80 GiB` |

---

## 2. Standalone Binaries & Offline Compiler

- **`tools/compile_hf_model.py`** *(Python offline tool)*: Quantizes HuggingFace `.safetensors` checkpoints to saturating `Q12.12` (`int20` weights, `int24` biases), normalizes RoPE/GQA/SWA layouts, deterministically shuffles operator pools, and exports compact `.azkp_model` & `.azkp_tok` container files.
- **`archzkp_setup`** *(C++20 / CUDA)*: Commits the sealed master bundle $C_{M,0}$ and generates the one-time topological/DAG/SSA well-formedness proof $\pi_{\text{setup}}$.
- **`archzkp_link`** *(C++20 / CUDA)*: Generates high-quota ($Q_{\text{rep}} = 4,096$) re-blinded serving replicas $C_{M,j}$ backed by a 32-byte PRF seed vault and a lightweight zero-knowledge equivalence proof $\pi_{\text{link}}$ anchored to $C_{M,0}$.
- **`archzkp_serve_q12`** *(C++20 / H100 `IMMA` CUDA)*: Zero-latency frontend streaming inference engine using `3×3` mixed `u8/s8` PTX `IMMA` Tensor Core instructions for 100% bit-exact `Q12.12` greedy decoding.
- **`archzkp_prove`** *(C++20 / H100 Streaming CUDA + OpenMP fallback)*: On-chip pool-chunked streaming prover producing 128-bit proofs under `--regime=ca` (`[BCIKS20]` $d/2$ unique decoding, default) or `--regime=d3` (`[AHIV17]` elementary $d/3$).
- **`archzkp_verify`** *(Pure C++20 CPU)*: Millisecond-scale standalone verifier for $\pi_{\text{setup}}$, $\pi_{\text{link}}$, and $\pi_{\text{infer}}$.

---

## 3. Milestone Tracker (`M0` $\to$ `M6`)

- [x] **`M0`**: CMake (C++20 + CUDA `sm_90a` + OpenMP), Goldilocks $\mathbb{F}_P[v]/(v^3-2)$ (`dot3` 130-bit delayed reduction), SIMD/CUDA BLAKE2b + PoW grinder (`7.8 ms` median 28b on H100), and 8-coset shift-twiddle Four-Step NTT (`97.3 ms` for $2^{26}$ points on H100).
- [x] **`M1`**: Offline HF `.safetensors` compiler (`Qwen3-0.6B/1.7B`, `Llama`, `Qwen2.5`, `SmolLM2`), constant-work CUDA `Q12.12` Tile-Bus VM (`1.00x` `G8` timing invariance on H100), `3×3` `u8/s8` PTX `IMMA` frontend (`111.1 tok/s` `Qwen3-0.6B` `1B`; `72.8 tok/s` `Qwen3-1.7B` `8B`), and 100% bit-exact parity gate against `archzkp-toy`.
- [x] **`M2`**: Ultra-flat Joint Master Trees (`0.52 GiB` streaming H100 VRAM), keyed-MAC 32B PRF seed vault, `Cap-Layer` Merkle paths, periodic `mask row` (`x mod n_zk`), `BAT-sigma` batcher, and 3-round $16\times$ Recursive `Fold + Code-Switch` PCS (`ca` `513.5 KB` / `12.4 ms` 1-core verify & `d3` `640.5 KB` / `13.2 ms` 1-core verify).
- [x] **`M3`**: Delayed-extension Gruen `ZeroCheck` ($h(1)$ omission, lazy broadcast), 2-pass streaming ZK-masked `LogUp-GKR` + `LogUp*` (`0` extension inverse tables, nonzero-denominator `PSC Y` gates), 2-axis `AuthFold`, and 6-column degree-3 `SatRoundShift12` over `T_u16`.
- [x] **`M4`**: Sealed master `archzkp_setup` ($C_{M,0}, \pi_{\text{setup}}$, `1.25 MiB` / `63.7 ms` verify on `stories260K` `ca`) + re-blinded replica `archzkp_link` ($C_{M,j}, \pi_{\text{link}}$, `0.96 MiB` / `26.5 ms` verify) + atomic quota persistence & byte-identical cross-family hiding.
- [x] **`M5`**: Single-H100/H200 HBM3 pool-chunked streaming `archzkp_prove` & `archzkp_verify` end-to-end across all 6 operator pools & 14-port `BusWiring` (`q_ca = 127`, `q_d3 = 212` at 28-bit PoW, strict `>= 128.00`-bit discrete & continuous multi-domain soundness across all `pow_bits in [0..32]` and up to 32 RS domains).
- [x] **`M6`**: `1B` & `8B` single-GPU scaling up to $T_{\max} = 262,144$ (`3.22–4.13 MiB` `1B ca` @ $T=16..512$, `193 ms` 1-core verify; `4.12–6.46 MiB` `8B ca` @ $T=16..512$, `26.8 GiB` peak GPU VRAM, `51/51` `0 B`-spill `sm_90a` kernels), cross-family (`Llama` / `Qwen2.5` / `Qwen3`) byte-identical wire audit, and 4 rounds of whole-repository zero-history independent red-team audits (`0 CRITICAL, 0 HIGH, 0 MEDIUM, 0 LOW — VERDICT: PASS`).
