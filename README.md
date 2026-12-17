# `archzkp` — 128-Bit Production Zero-Knowledge Architecture-Hiding LLM Inference System (`ARCHZKP-PROD-V2`)

Production-scale **C++20 / CUDA (`sm_90a` H100)** prover, verifier, and decoupled `INT8 Tensor Core` (`Q12.12`) inference engine for **Blind Tile-Bus Zero-Knowledge Architecture-Hiding Dense LLM Inference**, evolving from the formally verified tiny-model reference baseline (`archzkp-toy` `v1.0-toy-archive`).

### Documentation Index

- **Container Preset Hyperparameters & Single-H100 Benchmarks**: [`docs/PRESETS_AND_BENCHMARKS.md`](docs/PRESETS_AND_BENCHMARKS.md)
- **Deterministic Binary Wire Format (`ARCHZKP-PROD-V2`)**: [`docs/WIRE_FORMAT.md`](docs/WIRE_FORMAT.md)
- **128-Bit Concrete ROM Soundness & Zero-Knowledge Accounting**: [`docs/SOUNDNESS_ACCOUNTING.md`](docs/SOUNDNESS_ACCOUNTING.md)
- **Master Architecture & Optimization Design**: [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md)
- **Protocol V2 Literature Survey (`II.1`, `II.3`, `II.4`, `II.6`)**: [`docs/LITERATURE_SURVEY.md`](docs/LITERATURE_SURVEY.md)

---

## 1. Core Properties & Six Container Presets (`TierConfig`)

Under a shared public tokenizer and identical public wire-shape tuple `(tier_id, B_V, T, K_pad, max_openings, regime, pow_bits)`, structurally distinct Dense Transformer architectures (`Qwen2.5`, `Qwen3`, `Llama 2/3.1/3.2`, `Mistral/Ministral`, `SmolLM2` — differing in depth $L$, hidden/FFN widths, GQA ratios, QKV biases, per-head `QK-Norm`, full causal vs. sliding-window attention $W_{\text{swa}}$, RoPE/YaRN scaling, and tied/untied LM heads) produce **byte-for-byte structurally isomorphic** commitments and proofs at **128-bit non-interactive ROM security** (`--regime=johnson` `q_pcs = 75, h = 6, ood = 1`, `--regime=ca` `q_pcs = 128, h = 7`, or `--regime=d3` `q_pcs = 214, h = 7` at `pow_bits = 28`) with **`0-bit` overflow-refusal leakage**.

### 1.1 Container Preset Hyperparameters

All pool/tile capacity dimensions (`S_cap` through `B_emb_max`) are exact powers of two (`F_max = 65536 / D`, `C_norm_max = 32768 / D`, signed `int20` static weights, saturating `int24` `Q12.12` activations/biases). Full derived `Tree 0` geometries and per-model pool occupancies are documented in [`docs/PRESETS_AND_BENCHMARKS.md`](docs/PRESETS_AND_BENCHMARKS.md).

| Preset | `S_cap` | `D` | `R_cap` = `I_mm` | `N_lin` | `B_norm` = `G_norm` | `B_swiglu` | `B_rope` | `B_attn` | `B_emb_max` | `T_max` | `Q_rep_default` (`johnson` eq.) | `.azkp_model` | Target Checkpoints |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TINY`** | `128` | `16` | `2,048` | `128` | `32` | `32` | `16` | `8` | `16` | `256` | `64` (`108`) | `1.55 MiB` | `archzkp-toy` bit-exact regression & synthetic unit fixtures |
| **`SMALL`** | `512` | `16` | `2,048` | `512` | `128` | `64` | `64` | `64` | `16` | `512` | `256` (`431`) | `1.60 MiB` | `karpathy/tinyllamas` (`stories260K.bin`) & fast E2E tests |
| **`0.5B`** | `8,192` | `128` | `65,536` | `8,192` | `2,048` | `1,024` | `1,024` | `512` | `32` | `262,144` | `4,096` (`6,899`) | `3.01 GiB` | `SmolLM2-135M/360M`, `Qwen2.5-0.5B`, `Qwen3-0.6B` |
| **`1.5B`** | `16,384` | `128` | `131,072` | `8,192` | `2,048` | `2,048` | `1,024` | `512` | `32` | `262,144` | `4,096` (`6,899`) | `6.01 GiB` | `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Qwen3-1.7B` |
| **`3B`** | `16,384` | `128` | `262,144` | `16,384` | `2,048` | `4,096` | `2,048` | `1,024` | `32` | `262,144` | `4,096` (`6,899`) | `12.01 GiB` | `Qwen2.5-3B`, `Llama-3.2-3B`, `Ministral-3-3B` |
| **`8B`** | `32,768` | `128` | `524,288` | `16,384` | `4,096` | `8,192` | `2,048` | `2,048` | `64` | `262,144` | `4,096` (`6,899`) | `24.02 GiB` | `Qwen3-4B/8B`, `Llama-2-7B / 3.1-8B`, `Mistral-7B v0.1/v0.3`, `Ministral-8B`, `Qwen2.5-7B` |

---

## 2. Single-H100 Six-Preset × Five-Stage End-to-End Benchmarks

Measured on a solo **NVIDIA H100 (`80 GiB` HBM3)** node (`48`-core Xeon Platinum 8468, `OMP_NUM_THREADS=48`, `256 GiB` host RAM, `CUDA 13.2.86 -arch=sm_90a`) at **128-bit ROM security** (`--regime johnson --pow-bits 28`). `prove_s` / `infer_ms` / `verify_ms` denote in-process core execution time (representative of a warm persistent daemon, plus `vm_ms` for online witness generation), while `wall` denotes full cold-start CLI subprocess wall-clock latency.

| Preset (Model, Bundle) | Stage / Case (`P:R`, `T`) | Core Time (`prove_s` / `infer_ms` / `verify_ms`) | Cold CLI `wall` (`vm_ms` / `tok/s`) | Output Artifact Size | Peak GPU VRAM | Peak Host RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`TINY`** (`1.55 MiB`) | `1. Setup` | **`0.52 s`** | `1.08 s` | `\|C_M\|=985 B`, `0.99 MiB` | `0.67 GiB` | `0.39 GiB` |
| | `2. Link` | **`0.32 s`** | `0.89 s` | `\|C_R\|=985 B`, `0.67 MiB` | `0.58 GiB` | `0.31 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`1.01 ms`** | `0.88 s` (`11,881 tok/s`) | `12` tokens | `0.52 GiB` | `0.14 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`0.41 s`** | `1.18 s` (`vm=13.7 ms`) | `1.05 MiB` | `0.76 GiB` | `0.54 GiB` |
| | `5. Verify` (`Setup / Link / T=16`) | **`45.6 / 6.6 / 41.7 ms`** | `488 / 323 / 448 ms` | `PASS` | `0 GiB` | `0.11 GiB` |
| **`SMALL`** (`1.60 MiB`) | `1. Setup` | **`0.53 s`** | `1.07 s` | `\|C_M\|=1,010 B`, `1.11 MiB` | `0.84 GiB` | `0.41 GiB` |
| | `2. Link` | **`0.29 s`** | `0.86 s` | `\|C_R\|=1,010 B`, `0.77 MiB` | `0.84 GiB` | `0.34 GiB` |
| | `3. Infer` (`16:48`, `T=64`) | **`3.94 ms`** | `0.70 s` (`12,183 tok/s`) | `48` tokens | `0.52 GiB` | `0.14 GiB` |
| | `4. Prove` (`16:48`, `T=64`) | **`0.54 s`** | `1.27 s` (`vm=17.1 ms`) | `1.43 MiB` | `4.68 GiB` | `0.51 GiB` |
| | `3. Infer` (`64:192`, `T=256`) | **`18.38 ms`** | `0.78 s` (`10,446 tok/s`) | `192` tokens | `0.51 GiB` | `0.14 GiB` |
| | `4. Prove` (`64:192`, `T=256`) | **`0.85 s`** | `1.69 s` (`vm=28.2 ms`) | `1.51 MiB` | `18.94 GiB` | `0.55 GiB` |
| | `5. Verify` (`Setup / Link / T=64..256`) | **`52.1 / 8.0 / 51.2–55.3 ms`** | `438 / 367 / 379–416 ms` | `PASS` | `0 GiB` | `0.11 GiB` |
| **`0.5B`** (`Qwen3-0.6B`, `3.01 GiB`) | `1. Setup` | **`6.47 s`** | `7.05 s` | `\|C_M\|=12,505 B`, `2.52 MiB` | `57.72 GiB` | `3.35 GiB` |
| | `2. Link` | **`3.19 s`** | `3.70 s` | `\|C_R\|=12,505 B`, `1.48 MiB` | `27.11 GiB` | `3.33 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`32.90 ms`** | `0.96 s` (`364.7 tok/s`) | `12` tokens | `3.78 GiB` | `3.23 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`2.09 s`** | `3.70 s` (`vm=112.6 ms`) | `2.18 MiB` | `45.49 GiB` | `4.49 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`50.20 ms`** | `0.95 s` (`318.7 tok/s`) | `16` tokens | `3.78 GiB` | `3.23 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`4.71 s`** | `6.46 s` (`vm=171.8 ms`) | `2.32 MiB` | `71.49 GiB` | `5.35 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`103.83 ms`** | `1.15 s` (`308.2 tok/s`) | `32` tokens | `4.03 GiB` | `3.23 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`11.48 s`** | `13.25 s` (`vm=227.1 ms`) | `2.68 MiB` | `77.25 GiB` | `24.36 GiB` |
| | `3. Infer` (`192:64`, `T=256`) | **`231.13 ms`** | `1.19 s` (`276.9 tok/s`) | `64` tokens | `4.53 GiB` | `3.22 GiB` |
| | `4. Prove` (`192:64`, `T=256`) | **`20.70 s`** | `22.80 s` (`vm=365.6 ms`) | `2.78 MiB` | `76.93 GiB` | `24.81 GiB` |
| | `5. Verify` (`Setup / Link / T=16..256`) | **`79.3 / 8.6 / 72.9–86.6 ms`** | `443 / 339 / 426–468 ms` | `PASS` | `0 GiB` | `0.11 GiB` |
| **`1.5B`** (`Qwen3-1.7B`, `6.01 GiB`) | `1. Setup` | **`11.29 s`** | `11.87 s` | `\|C_M\|=12,481 B`, `2.64 MiB` | `69.54 GiB` | `6.40 GiB` |
| | `2. Link` | **`6.10 s`** | `6.65 s` | `\|C_R\|=12,481 B`, `1.55 MiB` | `53.61 GiB` | `6.41 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`54.97 ms`** | `1.17 s` (`218.3 tok/s`) | `12` tokens | `7.03 GiB` | `6.25 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`2.49 s`** | `4.48 s` (`vm=115.7 ms`) | `2.27 MiB` | `48.66 GiB` | `8.19 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`82.86 ms`** | `1.16 s` (`193.1 tok/s`) | `16` tokens | `7.03 GiB` | `6.25 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`5.66 s`** | `7.79 s` (`vm=182.6 ms`) | `2.42 MiB` | `70.10 GiB` | `9.30 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`166.14 ms`** | `1.22 s` (`192.6 tok/s`) | `32` tokens | `7.53 GiB` | `6.25 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`12.92 s`** | `15.20 s` (`vm=258.1 ms`) | `2.77 MiB` | `76.18 GiB` | `27.76 GiB` |
| | `3. Infer` (`192:64`, `T=256`) | **`355.79 ms`** | `1.39 s` (`179.9 tok/s`) | `64` tokens | `8.53 GiB` | `6.25 GiB` |
| | `4. Prove` (`192:64`, `T=256`) | **`23.27 s`** | `25.89 s` (`vm=432.6 ms`) | `2.90 MiB` | `78.02 GiB` | `29.79 GiB` |
| | `5. Verify` (`Setup / Link / T=16..256`) | **`81.3 / 10.1 / 74.9–90.2 ms`** | `438 / 344 / 421–507 ms` | `PASS` | `0 GiB` | `0.11 GiB` |
| **`3B`** (`Qwen2.5-3B`, `12.01 GiB`) | `1. Setup` | **`22.53 s`** | `23.09 s` | `\|C_M\|=12,479 B`, `3.03 MiB` | `76.74 GiB` | `12.44 GiB` |
| | `2. Link` | **`11.91 s`** | `12.41 s` | `\|C_R\|=12,479 B`, `1.66 MiB` | `71.59 GiB` | `12.43 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`80.06 ms`** | `1.45 s` (`149.9 tok/s`) | `12` tokens | `13.04 GiB` | `12.23 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`4.80 s`** | `7.81 s` (`vm=134.7 ms`) | `2.51 MiB` | `73.19 GiB` | `17.94 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`122.51 ms`** | `1.40 s` (`130.6 tok/s`) | `16` tokens | `13.04 GiB` | `12.23 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`13.36 s`** | `16.47 s` (`vm=247.3 ms`) | `2.94 MiB` | `74.70 GiB` | `50.97 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`244.02 ms`** | `1.53 s` (`131.1 tok/s`) | `32` tokens | `13.54 GiB` | `12.23 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`22.78 s`** | `26.17 s` (`vm=360.8 ms`) | `3.04 MiB` | `77.27 GiB` | `52.82 GiB` |
| | `5. Verify` (`Setup / Link / T=16..128`) | **`86.2 / 10.7 / 78.3–90.7 ms`** | `502 / 316 / 419–490 ms` | `PASS` | `0 GiB` | `0.11 GiB` |
| **`8B`** (`Qwen3-8B`, `24.02 GiB`) | `1. Setup` | **`53.86 s`** | `54.42 s` | `\|C_M\|=24,767 B`, `3.97 MiB` | `75.57 GiB` | `26.37 GiB` |
| | `2. Link` | **`16.57 s`** | `17.11 s` | `\|C_R\|=24,767 B`, `2.25 MiB` | `71.60 GiB` | `24.47 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`156.81 ms`** | `2.08 s` (`76.5 tok/s`) | `12` tokens | `25.54 GiB` | `24.27 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`7.47 s`** | `12.39 s` (`vm=154.1 ms`) | `3.30 MiB` | `77.40 GiB` | `36.30 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`232.36 ms`** | `2.19 s` (`68.9 tok/s`) | `16` tokens | `25.54 GiB` | `24.27 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`18.86 s`** | `23.93 s` (`vm=309.2 ms`) | `3.35 MiB` | `77.46 GiB` | `71.15 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`467.04 ms`** | `2.32 s` (`68.5 tok/s`) | `32` tokens | `26.54 GiB` | `24.27 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`42.57 s`** | `47.86 s` (`vm=501.3 ms`) | `3.48 MiB` | `74.79 GiB` | `105.13 GiB` |
| | `5. Verify` (`Setup / Link / T=16..128`) | **`93.4 / 12.5 / 83.9–94.1 ms`** | `468 / 319 / 427–498 ms` | `PASS` | `0 GiB` | `0.11 GiB` |

---

## 3. Standalone Binaries & Offline Compiler

- **`tools/compile_hf_model.py`** *(Python + NumPy offline tool)*: Quantizes HuggingFace `.safetensors` checkpoints (`Qwen2.5`, `Qwen3`, `Llama`, `Mistral/Ministral`, `SmolLM2`) and `tinyllamas` to saturating `Q12.12` (`int20` weights, `int24` biases), normalizes RoPE/GQA/SWA layouts, deterministically shuffles operator pools, and exports compact `.azkp_model` & `.azkp_tok` container files across all 6 presets.
- **`archzkp_setup`** *(C++20 / CUDA)*: Commits the sealed master bundle $C_{M,0}$ (exporting prover-private `static_merkle.cache`) and generates the one-time topological/DAG/SSA well-formedness proof $\pi_{\text{setup}}$.
- **`archzkp_link`** *(C++20 / CUDA)*: Generates high-quota ($Q_{\text{rep}} = 4,096$ base / $6,899$ Johnson budget-equivalent) re-blinded serving replicas $C_{M,j}$ backed by a 32-byte PRF seed vault and a lightweight zero-knowledge equivalence proof $\pi_{\text{link}}$ anchored to $C_{M,0}$.
- **`archzkp_serve_q12`** *(C++20 / H100 `IMMA` CUDA)*: Zero-latency frontend streaming inference engine using `3×3` mixed `u8/s8` PTX `IMMA` Tensor Core instructions for 100% bit-exact `Q12.12` greedy decoding (`364.7 tok/s` on `0.5B`, `218.3 tok/s` on `1.5B`, `149.9 tok/s` on `3B`, `76.5 tok/s` on `8B`).
- **`archzkp_prove`** *(C++20 / H100 Streaming CUDA + OpenMP fallback)*: On-chip pool-chunked streaming prover producing 128-bit proofs under `--regime=johnson` (`[BCHKS25]` list decoding + static/masked OOD), `--regime=ca` (`[BCIKS20]` $d/2$ unique decoding), or `--regime=d3` (`[AHIV17]` elementary $d/3$).
- **`archzkp_verify`** *(Pure C++20 CPU)*: Millisecond-scale (`6.6–94.1 ms`, `0.11 GiB` RSS) standalone verifier for $\pi_{\text{setup}}$, $\pi_{\text{link}}$, and $\pi_{\text{infer}}$.

---

## 4. Milestone & Protocol V2 Summary

- [x] **`M0–M6` Core Production Stack**: Goldilocks $\mathbb{F}_P[v]/(v^3-2)$ delayed-reduction arithmetic, Hopper `sm_90a` 8-CTA distributed-SMEM Four-Step NTT & two-level GPU `ExtField` NTT up to $2^{27}$, domain-separated `BLAKE3-256` / `BLAKE3-XOF` Merkle & PoW kernels (`II.6`), constant-capacity `G8`-invariant `Q12.12` `IMMA` VM, Public-Shape `Jagged PCS` (`II.3`), unified `T_u16` + `LogUp*` pushforward `lu_fn` (`II.4`), and `[BCHKS25]` `--regime=johnson` + static OOD anchor (`II.1`).
- [x] **Six-Preset Container Ladder**: Monotone architecture-hiding container ladder (`TINY`, `SMALL`, `0.5B`, `1.5B`, `3B`, `8B`) verified across 16 `Qwen2.5`, `Qwen3`, `Llama`, and `Mistral/Ministral` models ([`tools/test_preset_fit.py`](tools/test_preset_fit.py)).
- [x] **Hopper H100 Single-80GB Proving Optimization & Independent Audit Closure**: Native-width device-resident `CompactFpRowSource` (`int20`/`U8`/`U16`/`U32`/`I32_MOD_P`), async vault `static_merkle.cache`, alias-packed `Setup` `AUX_W_LO/HI` views (`8B Setup` RSS `192.68 -> 26.37 GiB`), retained compact `b0` Merkle + direct 75-leaf GPU Step-4 evaluation, `0 B` register spills across 100% of `sm_90a` kernels, and multi-round independent red-team audits with `0` remaining defects.
