# `archzkp` Container Preset Hyperparameters & Single-H100 End-to-End Benchmarks (`ARCHZKP-PROD-V2`)

This document specifies:
1. All **container capacity, arithmetic, and PCS security hyperparameters** for the six `ARCHZKP-PROD-V2` presets (`TINY`, `SMALL`, `0.5B`, `1.5B`, `3B`, `8B`), matching [`include/archzkp/common/tier_config.hpp`](../include/archzkp/common/tier_config.hpp) and [`tools/compile_hf_model.py`](../tools/compile_hf_model.py) bit-for-bit.
2. The **verified target model catalog and exact pool occupancy** across `Qwen2.5`, `Qwen3`, `Llama 2/3.1/3.2`, `Mistral/Ministral`, `SmolLM2`, and `tinyllamas` ([`tools/test_preset_fit.py`](../tools/test_preset_fit.py)).
3. The **definitive single-GPU NVIDIA H100 (`80 GiB` HBM3) 6-Preset × 5-Stage end-to-end measured benchmarks** (`1. Setup`, `2. Link`, `3. Infer`, `4. Prove`, `5. Verify` — latency, throughput, wire size, peak GPU VRAM, and peak Host RAM).

---

## 1. Six Container Presets — Complete Hyperparameters (`TierConfig`)

Under a shared public tuple `(tier_id, V_tok, T, K_pad, max_openings, regime, pow_bits)`, every model compiled into the same container preset produces **byte-for-byte identical commitment and proof wire shapes**, hiding private layer depth $L$, hidden dimension $d_{\text{model}}$, FFN width $d_{\text{ff}}$, GQA head counts $(n_q, n_{kv})$, QKV bias presence, per-head `QK-Norm`, full-causal vs. sliding-window attention $W_{\text{swa}}$, RoPE/YaRN scaling, and tied vs. untied LM heads.

### 1.1 Primary `TierConfig` Capacity Hyperparameters

All eleven pool/tile capacity dimensions (`S_cap` through `B_emb_max`) are exact powers of two satisfying $S_{\text{cap}}, N_{\text{lin}}, G_{\text{norm}} \le 2^{16}$, $G_{\text{norm}} \ge B_{\text{norm}}$, and $R_{\text{cap}}, T_{\max} < 2^{24}$.

| Hyperparameter | `TINY` | `SMALL` | `0.5B` | `1.5B` | `3B` | `8B` | Meaning & Circuit Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`S_cap`** | `128` ($2^7$) | `512` ($2^9$) | `8,192` ($2^{13}$) | `16,384` ($2^{14}$) | `16,384` ($2^{14}$) | `32,768` ($2^{15}$) | Total activation bus drawers ($X \in \text{int24}^{(S_{\text{cap}}+1) \times T \times D}$, drawer `0` = all-zero sink) |
| **`D`** | `16` ($2^4$) | `16` ($2^4$) | `128` ($2^7$) | `128` ($2^7$) | `128` ($2^7$) | `128` ($2^7$) | Tile column width (elements per drawer slice and weight block edge) |
| **`R_cap`** | `2,048` ($2^{11}$) | `2,048` ($2^{11}$) | `65,536` ($2^{16}$) | `131,072` ($2^{17}$) | `262,144` ($2^{18}$) | `524,288` ($2^{19}$) | Static $D \times D$ signed `int20` weight tile capacity ($W \in \text{int20}^{R_{\text{cap}} \times D \times D}$, block `0` = zero) |
| **`I_mm`** | `2,048` ($2^{11}$) | `2,048` ($2^{11}$) | `65,536` ($2^{16}$) | `131,072` ($2^{17}$) | `262,144` ($2^{18}$) | `524,288` ($2^{19}$) | `LinearPool` $D \times D$ tile-GEMM micro-op capacity |
| **`N_lin`** | `128` ($2^7$) | `512` ($2^9$) | `8,192` ($2^{13}$) | `8,192` ($2^{13}$) | `16,384` ($2^{14}$) | `16,384` ($2^{14}$) | `LinearPool` output drawer slot capacity (projections + FFN + LM head) |
| **`B_norm`** | `32` ($2^5$) | `128` ($2^7$) | `2,048` ($2^{11}$) | `2,048` ($2^{11}$) | `2,048` ($2^{11}$) | `4,096` ($2^{12}$) | `PointwisePool` `RMSNorm` tile slot capacity (hidden norms + optional per-head `QK-Norm`) |
| **`G_norm`** | `32` ($2^5$) | `128` ($2^7$) | `2,048` ($2^{11}$) | `2,048` ($2^{11}$) | `2,048` ($2^{11}$) | `4,096` ($2^{12}$) | `PointwisePool` `RMSNorm` reduction group capacity ($G_{\text{norm}} \ge B_{\text{norm}}$, slot `0` = idle sink) |
| **`B_swiglu`** | `32` ($2^5$) | `64` ($2^6$) | `1,024` ($2^{10}$) | `2,048` ($2^{11}$) | `4,096` ($2^{12}$) | `8,192` ($2^{13}$) | `PointwisePool` gated `SwiGLU` tile slot capacity |
| **`B_rope`** | `16` ($2^4$) | `64` ($2^6$) | `1,024` ($2^{10}$) | `1,024` ($2^{10}$) | `2,048` ($2^{11}$) | `2,048` ($2^{11}$) | `PointwisePool` rotary position embedding (`RoPE`) head-tile slot capacity |
| **`B_attn`** | `8` ($2^3$) | `64` ($2^6$) | `512` ($2^9$) | `512` ($2^9$) | `1,024` ($2^{10}$) | `2,048` ($2^{11}$) | `AttentionPool` query-head slot capacity ($\sum_{\ell} n_{q,\ell} \le B_{\text{attn}}$) |
| **`B_emb_max`** | `16` ($2^4$) | `16` ($2^4$) | `32` ($2^5$) | `32` ($2^5$) | `32` ($2^5$) | `64` ($2^6$) | `EmbedPool` max output drawer width ($\lceil d_{\text{model}} / D \rceil \le B_{\text{emb,max}}$) |
| **`T_max`** | `256` | `512` | `262,144` ($2^{18}$) | `262,144` ($2^{18}$) | `262,144` ($2^{18}$) | `262,144` ($2^{18}$) | Max public context window (`prompt_len + response_len <= T_max`) |
| **`Q_rep_default`** | `64` | `256` | `4,096` | `4,096` | `4,096` | `4,096` | Default base online query quota per re-blinded serving replica $C_{M,j}$ |

### 1.2 Derived Structural Bounds, Bundle Sizes & Static `Tree 0` PCS Geometry

| Derived Property | `TINY` | `SMALL` | `0.5B` | `1.5B` | `3B` | `8B` | Formula / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`F_max`** (max linear fan-in tiles) | `4,096` | `4,096` | `512` | `512` | `512` | `512` | $65{,}536 / D$ ($\implies d_{\text{in}} \le 65{,}536$) |
| **`C_norm_max`** (max norm tiles/group) | `2,048` | `2,048` | `256` | `256` | `256` | `256` | $32{,}768 / D$ ($\implies d_{\text{norm}} \le 32{,}768$) |
| **Max hidden width $d_{\text{model},\max}$** | `256` | `256` | `4,096` | `4,096` | `4,096` | `8,192` | $B_{\text{emb,max}} \cdot D$ |
| **Weight elements ($R_{\text{cap}} D^2$)** | `524,288` ($2^{19}$) | `524,288` ($2^{19}$) | `1.074B` ($2^{30}$) | `2.147B` ($2^{31}$) | `4.295B` ($2^{32}$) | `8.590B` ($2^{33}$) | Total `int20` static weight entries in `ST_W` |
| **Compiled `.azkp_model` size** | `1.55 MiB` | `1.60 MiB` | `3.01 GiB` | `6.01 GiB` | `12.01 GiB` | `24.02 GiB` | 3-byte packed `int20` `ST_W` + 43 static routing/param tables |
| **Static `Tree 0` rows $M_{\text{stat}}$** | `35` | `36` | `515` | `514` | `514` | `1,026` | 44 aligned static tables stacked into `Tree 0` |
| **Static `Tree 0` data width $K_{\text{data}}$** | $2^{14}$ (`16,384`) | $2^{14}$ (`16,384`) | $2^{21}$ (`2,097,152`) | $2^{22}$ (`4,194,304`) | $2^{23}$ (`8,388,608`) | $2^{23}$ (`8,388,608`) | `static_master_target_k_data(total_elems)` |
| **Static `Tree 0` message width $K_{\text{msg}}$** | $2^{15}$ (`32,768`) | $2^{15}$ (`32,768`) | $2^{22}$ (`4,194,304`) | $2^{23}$ (`8,388,608`) | $2^{24}$ (`16,777,216`) | $2^{24}$ (`16,777,216`) | $\text{next\_pow2}(K_{\text{data}} + B_{\text{tail}})$ at default quota |
| **Static `Tree 0` codeword $n_{\text{code}}$** | $2^{18}$ (`262,144`) | $2^{18}$ (`262,144`) | $2^{25}$ (`33.55M`) | $2^{26}$ (`67.11M`) | $2^{27}$ (`134.22M`) | $2^{27}$ (`134.22M`) | $8 \cdot K_{\text{msg}}$ ($\rho = 1/8$ Reed–Solomon blowup) |
| **Commitment size $\|C_{M,0}\| = \|C_{M,j}\|$** | `985 B` | `1,010 B` | `12,505 B` | `12,481 B` | `12,479 B` | `24,767 B` | Under `--regime=johnson` (includes $24 \cdot M_{\text{stat}}$ B static OOD anchor) |
| **Johnson budget-matched $Q_{\text{rep}}$** | `108` | `431` | `6,899` | `6,899` | `6,899` | `6,899` | `RegimeParams::effective_q_rep_for_budget` (`76` vs `128` slots/opening) |

---

## 2. Global Arithmetic, Quantization & PCS Security Hyperparameters

### 2.1 Fixed-Point `Q12.12` Arithmetic & Lookup Table Constants

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Protocol Version** | `"ARCHZKP-PROD-V2"` | Domain tags `AZKP_PROD_{SU2,LK2,IN2,CMDIG2}`, leaf tags `AZKPLF2` / `AZKPAX2` |
| **Base / Extension Field** | $P = 2^{64} - 2^{32} + 1$, $\mathbb{E} = \mathbb{F}_P[v]/(v^3 - 2)$ | 64-bit Goldilocks prime; cubic challenge extension ($|\mathbb{E}| \approx 2^{192}$) |
| **Merkle & Transcript Hash** | `BLAKE3-256` (`32 B`) / `BLAKE3-XOF` (`64 B`) | Disjoint 1-byte prefixes `0x00` (leaf), `0x01` (node), `0x02` (transcript), `0x03` (PoW), `0x41` (`C_M` digest) |
| **Static Weight Precision** | Signed `int20` $\in [-524{,}288, +524{,}287]$ | `Q12.12` ($\text{round\_half\_floor}(w \cdot 4096)$ clipped to $[-256, 256)$); stored as 3-byte LE in `.azkp_model` |
| **Activation & Bias Precision** | Signed `int24` $\in [-8{,}388{,}608, +8{,}388{,}607]$ | Saturating `Q12.12` (`SatRoundShift12` over $[-4096, +4096)$) with `0-bit` overflow-refusal leakage |
| **Unified Range/Function LUTs** | `T_u16` ($2^{16}$), `T_fn` ($3 \cdot 2^{16} = 196{,}608$) | `T_u16` covers all 16-bit limb range checks; `T_fn` packs `exp` (`[0, 2^16)`), `silu` (`[2^16, 3·2^16)`) via `LogUp*` pushforward |
| **Dynamic Session Dimensions** | `L_seq = P + R - 1`, `T = next_pow2(max(L_seq, 2))` | `K_pad = next_pow2(R)` (output-only LM head / greedy argmax), `T_tri = next_pow2(T(T+1)/2)` |

### 2.2 Tri-Regime 128-Bit ROM PCS Hyperparameters (`RegimeParams`)

All three production regimes share `target_security_bits = 128`, Reed–Solomon rate $\rho = 1/8$ (`rs_rate_inv = 8`), default Fiat–Shamir PoW `pow_bits = 28`, periodic mask minimum width `periodic_mask_n_zk = 8,192` ($n_{\text{zk,code}} \ge 65{,}536$), recursive folding factor `code_switch_fold = 16`, and base-case stopping threshold `code_switch_base_limit = 4,096`.

| CLI Flag (`--regime`) | Decoding Bound | Proximity $\delta$ | Bits / Query | `q_pcs` (`pow=28`) | `cap_depth` ($h$) | `num_ood_samples` | Blinding Slots / Opening | 46-Domain Concrete ROM Soundness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`johnson`** *(V2 primary)* | `[BCHKS25]` Johnson list decoding ($\eta = \sqrt{\rho}/20, L \le 80$) + static/masked OOD | $1 - 1.05\sqrt{1/8} \approx 0.62877$ | `1.4287` | **`75`** | **`6`** ($64$ cap nodes) | **`1`** | `76` (`+3` static rank slots) | **$\ge 128.4$ bits** |
| **`ca`** | `[BCIKS20]` unique-decoding Correlated Agreement | $(1 - \rho)/2 = 7/16 = 0.43750$ | `0.8292` | **`128`** | **`7`** ($128$ cap nodes) | **`0`** | `128` | **$\ge 128.6$ bits** |
| **`d3`** | `[AHIV17]` / `Ligerito` elementary $d/3$ unique decoding | $(1 - \rho)/3 = 7/24 \approx 0.29167$ | `0.4969` | **`214`** | **`7`** ($128$ cap nodes) | **`0`** | `214` | **$\ge 128.8$ bits** |

---

## 3. Verified Target Model Catalog & Exact Pool Occupancy

Every model below is verified by [`tools/test_preset_fit.py`](../tools/test_preset_fit.py) to fit its designated smallest preset with strict power-of-two capacity bounds (and monotonically fit every larger preset when expanding the anonymity set):

- **`TINY`** ($D = 16$): Exact bit-parity regression against `archzkp-toy` (`v1.0-toy-archive`) and synthetic multi-family (`llama`, `qwen2`, `qwen3`, `mistral`) unit fixtures.
- **`SMALL`** ($D = 16$): `karpathy/tinyllamas` (`stories260K.bin` + `tok512.bin`, $L=5, d_m=64, d_{\text{ff}}=172, n_q=8, n_{kv}=4, V_{\text{tok}}=512$) and sub-2-second end-to-end multi-token integration tests up to $T = 512$.
- **`0.5B` / `1.5B` / `3B` / `8B`** ($D = 128$): Production Dense Transformer checkpoints across `Qwen2.5`, `Qwen3`, `Llama`, `Mistral/Ministral`, and `SmolLM2`:

| Model Checkpoint | Smallest Preset | Architecture $(L, d_m, d_{\text{ff}}, n_q, n_{kv}, d_h, V_{\text{tok}}, \text{QK-Norm})$ | `S_cap` Used | `R_cap` Used | `I_mm` Used | `N_lin` Used | `B_norm` / `G_norm` | `B_swiglu` | `B_rope` | `B_attn` | `B_emb` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-0.5B` | **`0.5B`** | $(24, 896, 4864, 14, 2, 64, 151936, \text{no})$ | `6,623` | `41,147` | `32,837` | `4,640` | `343 / 49` | `912` | `384` | `336` | `7` |
| `Qwen3-0.6B` | **`0.5B`** | $(28, 1024, 3072, 16, 8, 128, 151936, \text{yes})$ | `7,665` | `45,873` | `36,376` | `4,736` | `1,128 / 729` | `672` | `672` | `448` | `8` |
| `Llama-3.2-1B` | **`1.5B`** | $(16, 2048, 8192, 32, 8, 64, 128256, \text{no})$ | `7,073` | `101,697` | `85,664` | `4,352` | `528 / 33` | `1,024` | `640` | `512` | `16` |
| `Qwen2.5-1.5B` | **`1.5B`** | $(28, 1536, 8960, 12, 2, 128, 151936, \text{no})$ | `10,473` | `108,457` | `94,212` | `7,088` | `684 / 57` | `1,960` | `392` | `336` | `12` |
| `Qwen3-1.7B` | **`1.5B`** | $(28, 2048, 6144, 16, 8, 128, 151936, \text{yes})$ | `10,593` | `124,001` | `105,008` | `6,528` | `1,584 / 729` | `1,344` | `672` | `448` | `16` |
| `Qwen2.5-3B` | **`3B`** | $(36, 2048, 11008, 16, 2, 128, 151936, \text{no})$ | `15,617` | `207,329` | `188,336` | `10,112` | `1,168 / 73` | `3,096` | `648` | `576` | `16` |
| `Llama-3.2-3B` | **`3B`** | $(28, 3072, 8192, 24, 8, 128, 128256, \text{no})$ | `11,825` | `220,129` | `196,080` | `7,072` | `1,368 / 57` | `1,792` | `896` | `672` | `24` |
| `Ministral-3-3B` | **`3B`** | $(26, 3072, 9216, 32, 8, 128, 131072, \text{no})$ | `12,305` | `233,857` | `209,280` | `7,264` | `1,272 / 53` | `1,872` | `1,040` | `832` | `24` |
| `Qwen3-4B` | **`8B`** | $(36, 2560, 9728, 32, 8, 128, 151936, \text{yes})$ | `18,937` | `269,241` | `245,500` | `10,688` | `2,900 / 1,513` | `2,736` | `1,440` | `1,152` | `20` |
| `Llama-2-7B` | **`8B`** | $(32, 4096, 11008, 32, 32, 128, 32000, \text{no})$ | `18,817` | `411,265` | `403,264` | `10,880` | `2,080 / 65` | `2,752` | `2,048` | `1,024` | `32` |
| `Mistral-7B-v0.1` | **`8B`** | $(32, 4096, 14336, 32, 8, 128, 32000, \text{no})$ | `19,009` | `441,985` | `433,984` | `11,008` | `2,080 / 65` | `3,584` | `1,280` | `1,024` | `32` |
| `Mistral-7B-v0.3` | **`8B`** | $(32, 4096, 14336, 32, 8, 128, 32768, \text{no})$ | `19,009` | `442,369` | `434,176` | `11,008` | `2,080 / 65` | `3,584` | `1,280` | `1,024` | `32` |
| `Qwen2.5-7B` | **`8B`** | $(28, 3584, 18944, 28, 4, 128, 152064, \text{no})$ | `20,361` | `464,801` | `431,536` | `12,912` | `1,596 / 57` | `4,144` | `896` | `784` | `28` |
| `Llama-3.1-8B` | **`8B`** | $(32, 4096, 14336, 32, 8, 128, 128256, \text{no})$ | `19,777` | `490,113` | `458,048` | `11,776` | `2,080 / 65` | `3,584` | `1,280` | `1,024` | `32` |
| `Ministral-8B` | **`8B`** | $(36, 4096, 12288, 32, 8, 128, 131072, \text{no})$ | `20,385` | `489,473` | `456,704` | `11,968` | `2,336 / 73` | `3,456` | `1,440` | `1,152` | `32` |
| `Qwen3-8B` | **`8B`** | $(36, 4096, 12288, 32, 8, 128, 151936, \text{yes})$ | `22,849` | `499,905` | `461,920` | `12,992` | `3,776 / 1,513` | `3,456` | `1,440` | `1,152` | `32` |

*(Additionally, `SmolLM2-135M` and `SmolLM2-360M` fit comfortably inside `0.5B`.)*

---

## 4. Six-Preset × Five-Stage Single-H100 End-to-End Benchmarks

### 4.1 Hardware, Toolchain & Measurement Definitions

- **Hardware**: Single **NVIDIA H100 (`80 GiB` HBM3)**, `48`-core Intel Xeon Platinum 8468 CPU (`OMP_NUM_THREADS=48`), `256 GiB` host DDR5 RAM (solo node allocation).
- **Build & Security Preset**: `GCC` + `nvcc 13.2.86` (`-O3 -DNDEBUG -arch=sm_90a`, `0 B` register spills across all kernels), **`--regime johnson --pow-bits 28`** (128-bit concrete ROM soundness, `q_pcs = 75`, `cap_depth = 6`, `num_ood_samples = 1`).
- **Benchmark Checkpoints**:
  - `TINY`: Compiled synthetic multi-layer reference (`1.55 MiB`, $V_{\text{tok}} = 256$)
  - `SMALL`: Compiled `tinyllamas` / multi-layer reference (`1.60 MiB`, $V_{\text{tok}} = 512$)
  - `0.5B`: Real `Qwen3-0.6B` (`3.01 GiB`, $V_{\text{tok}} = 151{,}936$)
  - `1.5B`: Real `Qwen3-1.7B` (`6.01 GiB`, $V_{\text{tok}} = 151{,}936$)
  - `3B`: Exact-architecture 36-layer `Qwen2.5-3B` (`12.01 GiB`, $V_{\text{tok}} = 151{,}936$)
  - `8B`: Real `Qwen3-8B` (`24.02 GiB`, $V_{\text{tok}} = 151{,}936$)
- **Five Lifecycle Stages & Timing Metrics**:
  1. **`1. Setup` (`archzkp_setup`)** — One-time master model registration producing sealed master commitment $C_{M,0}$ and DAG/SSA/range proof $\pi_{\text{setup}}$.
  2. **`2. Link` (`archzkp_link`)** — Re-blinded serving replica commitment $C_{M,j}$ + zero-knowledge equivalence proof $\pi_{\text{link}}$ anchored to $C_{M,0}$.
  3. **`3. Infer` (`archzkp_serve_q12`)** — Bit-exact `Q12.12` greedy token generation using `3×3` `u8/s8` PTX `IMMA` Tensor Cores (`infer_ms` = internal decode time, `tok/s` = `R / (infer_ms / 1000)`).
  4. **`4. Prove` (`archzkp_prove`)** — Online zero-knowledge inference proof $\pi_{\text{infer}}$ for prompt length $P$ and generated response length $R$ ($T = \text{next\_pow2}(\max(P + R - 1, 2))$):
     - **`prove_s`** *(core proving time)*: In-process cryptographic proving latency (`Transcript` + 4-Pool `Tree 1..3` commitments + `ZeroCheck` / `LogUp-GKR` / `LogUp*` / `Jagged` SumCheck + 4-Tree `BAT-sigma` PCS opening). Represents warm persistent-server proving speed (`+ vm_ms` for `BatchWitness` generation).
     - **`wall_s`** *(cold-start CLI process wall time)*: Full OS subprocess lifetime from `fork/exec` to exit, additionally including CUDA context creation, full `.azkp_model` BLAKE3 validation, `CudaVmEngine` cold PCIe weight upload + `vm_ms`, `replica_vault/static_merkle.cache` loading, `fsync` quota persistence, and page-table teardown.
  5. **`5. Verify` (`archzkp_verify`)** — Standalone pure-CPU verification (`verify_ms` = internal verification latency; `verify_wall_ms` = cold subprocess lifetime; verifier uses `0 GiB` GPU VRAM and `0.11 GiB` Host RSS across all tiers).

### 4.2 Master Six-Preset × Five-Stage Benchmark Table

| Preset (Model, Bundle Size) | Stage / Case (`P:R`, `T`) | Core Time (`prove_s` / `infer_ms` / `verify_ms`) | Cold CLI `wall` (`vm_ms` / `tok/s`) | Output Artifact Size | Peak GPU VRAM | Peak Host RAM (RSS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`TINY`**<br>(`1.55 MiB`) | `1. Setup` ($C_{M,0}, \pi_{\text{setup}}$) | **`0.52 s`** | `1.08 s` | `\|C_M\| = 985 B`, `\|\pi\| = 0.99 MiB` (`1,041,008 B`) | `0.67 GiB` | `0.39 GiB` |
| | `2. Link` ($C_{M,j}, \pi_{\text{link}}$) | **`0.32 s`** | `0.89 s` | `\|C_R\| = 985 B`, `\|\pi\| = 0.67 MiB` (`697,584 B`) | `0.58 GiB` | `0.31 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`1.01 ms`** | `0.88 s` (`11,881 tok/s`) | `12` tokens | `0.52 GiB` | `0.14 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`0.41 s`** | `1.18 s` (`vm = 13.7 ms`) | `\|\pi\| = 1.05 MiB` (`1,097,836 B`) | `0.76 GiB` | `0.54 GiB` |
| | `5. Verify` (`Setup / Link / T=16`) | **`45.6 / 6.6 / 41.7 ms`** | `488 / 323 / 448 ms` | `PASS` | `0 GiB` (CPU) | `0.11 GiB` |
| **`SMALL`**<br>(`1.60 MiB`) | `1. Setup` ($C_{M,0}, \pi_{\text{setup}}$) | **`0.53 s`** | `1.07 s` | `\|C_M\| = 1,010 B`, `\|\pi\| = 1.11 MiB` (`1,167,152 B`) | `0.84 GiB` | `0.41 GiB` |
| | `2. Link` ($C_{M,j}, \pi_{\text{link}}$) | **`0.29 s`** | `0.86 s` | `\|C_R\| = 1,010 B`, `\|\pi\| = 0.77 MiB` (`811,488 B`) | `0.84 GiB` | `0.34 GiB` |
| | `3. Infer` (`16:48`, `T=64`) | **`3.94 ms`** | `0.70 s` (`12,183 tok/s`) | `48` tokens | `0.52 GiB` | `0.14 GiB` |
| | `4. Prove` (`16:48`, `T=64`) | **`0.54 s`** | `1.27 s` (`vm = 17.1 ms`) | `\|\pi\| = 1.43 MiB` (`1,499,709 B`) | `4.68 GiB` | `0.51 GiB` |
| | `3. Infer` (`64:192`, `T=256`) | **`18.38 ms`** | `0.78 s` (`10,446 tok/s`) | `192` tokens | `0.51 GiB` | `0.14 GiB` |
| | `4. Prove` (`64:192`, `T=256`) | **`0.85 s`** | `1.69 s` (`vm = 28.2 ms`) | `\|\pi\| = 1.51 MiB` (`1,579,549 B`) | `18.94 GiB` | `0.55 GiB` |
| | `5. Verify` (`Setup / Link / T=64..256`) | **`52.1 / 8.0 / 51.2–55.3 ms`** | `438 / 367 / 379–416 ms` | `PASS` | `0 GiB` (CPU) | `0.11 GiB` |
| **`0.5B`**<br>(`Qwen3-0.6B`,<br>`3.01 GiB`) | `1. Setup` ($C_{M,0}, \pi_{\text{setup}}$) | **`6.47 s`** | `7.05 s` | `\|C_M\| = 12,505 B`, `\|\pi\| = 2.52 MiB` (`2,645,400 B`) | `57.72 GiB` | `3.35 GiB` |
| | `2. Link` ($C_{M,j}, \pi_{\text{link}}$) | **`3.19 s`** | `3.70 s` | `\|C_R\| = 12,505 B`, `\|\pi\| = 1.48 MiB` (`1,548,400 B`) | `27.11 GiB` | `3.33 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`32.90 ms`** | `0.96 s` (`364.7 tok/s`) | `12` tokens | `3.78 GiB` | `3.23 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`2.09 s`** | `3.70 s` (`vm = 112.6 ms`) | `\|\pi\| = 2.18 MiB` (`2,282,644 B`) | `45.49 GiB` | `4.49 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`50.20 ms`** | `0.95 s` (`318.7 tok/s`) | `16` tokens | `3.78 GiB` | `3.23 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`4.71 s`** | `6.46 s` (`vm = 171.8 ms`) | `\|\pi\| = 2.32 MiB` (`2,432,476 B`) | `71.49 GiB` | `5.35 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`103.83 ms`** | `1.15 s` (`308.2 tok/s`) | `32` tokens | `4.03 GiB` | `3.23 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`11.48 s`** | `13.25 s` (`vm = 227.1 ms`) | `\|\pi\| = 2.68 MiB` (`2,811,140 B`) | `77.25 GiB` | `24.36 GiB` |
| | `3. Infer` (`192:64`, `T=256`) | **`231.13 ms`** | `1.19 s` (`276.9 tok/s`) | `64` tokens | `4.53 GiB` | `3.22 GiB` |
| | `4. Prove` (`192:64`, `T=256`) | **`20.70 s`** | `22.80 s` (`vm = 365.6 ms`) | `\|\pi\| = 2.78 MiB` (`2,917,460 B`) | `76.93 GiB` | `24.81 GiB` |
| | `5. Verify` (`Setup / Link / T=16..256`) | **`79.3 / 8.6 / 72.9–86.6 ms`** | `443 / 339 / 426–468 ms` | `PASS` | `0 GiB` (CPU) | `0.11 GiB` |
| **`1.5B`**<br>(`Qwen3-1.7B`,<br>`6.01 GiB`) | `1. Setup` ($C_{M,0}, \pi_{\text{setup}}$) | **`11.29 s`** | `11.87 s` | `\|C_M\| = 12,481 B`, `\|\pi\| = 2.64 MiB` (`2,764,584 B`) | `69.54 GiB` | `6.40 GiB` |
| | `2. Link` ($C_{M,j}, \pi_{\text{link}}$) | **`6.10 s`** | `6.65 s` | `\|C_R\| = 12,481 B`, `\|\pi\| = 1.55 MiB` (`1,620,352 B`) | `53.61 GiB` | `6.41 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`54.97 ms`** | `1.17 s` (`218.3 tok/s`) | `12` tokens | `7.03 GiB` | `6.25 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`2.49 s`** | `4.48 s` (`vm = 115.7 ms`) | `\|\pi\| = 2.27 MiB` (`2,382,124 B`) | `48.66 GiB` | `8.19 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`82.86 ms`** | `1.16 s` (`193.1 tok/s`) | `16` tokens | `7.03 GiB` | `6.25 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`5.66 s`** | `7.79 s` (`vm = 182.6 ms`) | `\|\pi\| = 2.42 MiB` (`2,538,748 B`) | `70.10 GiB` | `9.30 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`166.14 ms`** | `1.22 s` (`192.6 tok/s`) | `32` tokens | `7.53 GiB` | `6.25 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`12.92 s`** | `15.20 s` (`vm = 258.1 ms`) | `\|\pi\| = 2.77 MiB` (`2,909,708 B`) | `76.18 GiB` | `27.76 GiB` |
| | `3. Infer` (`192:64`, `T=256`) | **`355.79 ms`** | `1.39 s` (`179.9 tok/s`) | `64` tokens | `8.53 GiB` | `6.25 GiB` |
| | `4. Prove` (`192:64`, `T=256`) | **`23.27 s`** | `25.89 s` (`vm = 432.6 ms`) | `\|\pi\| = 2.90 MiB` (`3,040,484 B`) | `78.02 GiB` | `29.79 GiB` |
| | `5. Verify` (`Setup / Link / T=16..256`) | **`81.3 / 10.1 / 74.9–90.2 ms`** | `438 / 344 / 421–507 ms` | `PASS` | `0 GiB` (CPU) | `0.11 GiB` |
| **`3B`**<br>(`Qwen2.5-3B`,<br>`12.01 GiB`) | `1. Setup` ($C_{M,0}, \pi_{\text{setup}}$) | **`22.53 s`** | `23.09 s` | `\|C_M\| = 12,479 B`, `\|\pi\| = 3.03 MiB` (`3,181,776 B`) | `76.74 GiB` | `12.44 GiB` |
| | `2. Link` ($C_{M,j}, \pi_{\text{link}}$) | **`11.91 s`** | `12.41 s` | `\|C_R\| = 12,479 B`, `\|\pi\| = 1.66 MiB` (`1,742,656 B`) | `71.59 GiB` | `12.43 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`80.06 ms`** | `1.45 s` (`149.9 tok/s`) | `12` tokens | `13.04 GiB` | `12.23 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`4.80 s`** | `7.81 s` (`vm = 134.7 ms`) | `\|\pi\| = 2.51 MiB` (`2,630,738 B`) | `73.19 GiB` | `17.94 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`122.51 ms`** | `1.40 s` (`130.6 tok/s`) | `16` tokens | `13.04 GiB` | `12.23 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`13.36 s`** | `16.47 s` (`vm = 247.3 ms`) | `\|\pi\| = 2.94 MiB` (`3,080,226 B`) | `74.70 GiB` | `50.97 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`244.02 ms`** | `1.53 s` (`131.1 tok/s`) | `32` tokens | `13.54 GiB` | `12.23 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`22.78 s`** | `26.17 s` (`vm = 360.8 ms`) | `\|\pi\| = 3.04 MiB` (`3,182,850 B`) | `77.27 GiB` | `52.82 GiB` |
| | `5. Verify` (`Setup / Link / T=16..128`) | **`86.2 / 10.7 / 78.3–90.7 ms`** | `502 / 316 / 419–490 ms` | `PASS` | `0 GiB` (CPU) | `0.11 GiB` |
| **`8B`**<br>(`Qwen3-8B`,<br>`24.02 GiB`) | `1. Setup` ($C_{M,0}, \pi_{\text{setup}}$) | **`53.86 s`** | `54.42 s` | `\|C_M\| = 24,767 B`, `\|\pi\| = 3.97 MiB` (`4,161,960 B`) | `75.57 GiB` | `26.37 GiB` |
| | `2. Link` ($C_{M,j}, \pi_{\text{link}}$) | **`16.57 s`** | `17.11 s` | `\|C_R\| = 24,767 B`, `\|\pi\| = 2.25 MiB` (`2,357,152 B`) | `71.60 GiB` | `24.47 GiB` |
| | `3. Infer` (`4:12`, `T=16`) | **`156.81 ms`** | `2.08 s` (`76.5 tok/s`) | `12` tokens | `25.54 GiB` | `24.27 GiB` |
| | `4. Prove` (`4:12`, `T=16`) | **`7.47 s`** | `12.39 s` (`vm = 154.1 ms`) | `\|\pi\| = 3.30 MiB` (`3,460,058 B`) | `77.40 GiB` | `36.30 GiB` |
| | `3. Infer` (`48:16`, `T=64`) | **`232.36 ms`** | `2.19 s` (`68.9 tok/s`) | `16` tokens | `25.54 GiB` | `24.27 GiB` |
| | `4. Prove` (`48:16`, `T=64`) | **`18.86 s`** | `23.93 s` (`vm = 309.2 ms`) | `\|\pi\| = 3.35 MiB` (`3,517,842 B`) | `77.46 GiB` | `71.15 GiB` |
| | `3. Infer` (`96:32`, `T=128`) | **`467.04 ms`** | `2.32 s` (`68.5 tok/s`) | `32` tokens | `26.54 GiB` | `24.27 GiB` |
| | `4. Prove` (`96:32`, `T=128`) | **`42.57 s`** | `47.86 s` (`vm = 501.3 ms`) | `\|\pi\| = 3.48 MiB` (`3,648,258 B`) | `74.79 GiB` | `105.13 GiB` |
| | `5. Verify` (`Setup / Link / T=16..128`) | **`93.4 / 12.5 / 83.9–94.1 ms`** | `468 / 319 / 427–498 ms` | `PASS` | `0 GiB` (CPU) | `0.11 GiB` |

### 4.3 Zero-Protocol-Change Optimization Gains (`v2.0-audited-baseline` $\to$ Final)

All speedups and host-RAM reductions below were achieved with **zero protocol, transcript, soundness, or wire-byte changes** (100% cross-verified by the frozen `v2.0-audited-baseline` `archzkp_verify --mode full` binary):

| Preset & Workload | `v2.0-audited-baseline` `prove_s` (`wall_s`) | Final `prove_s` (`wall_s`) | Speedup (`prove` / `wall`) | Peak Host RAM Reduction |
| :--- | :---: | :---: | :---: | :---: |
| **`0.5B` `1. Setup`** | `9.77 s` (`10.48 s`) | **`6.47 s`** (`7.05 s`) | **`1.51×`** / **`1.49×`** | `24.45 GiB -> 3.35 GiB` (**`-86.3%`**) |
| **`0.5B` `4. Prove` (`T=256`)** | `29.58 s` (`32.74 s`) | **`20.70 s`** (`22.80 s`) | **`1.43×`** / **`1.44×`** | `97.49 GiB -> 24.81 GiB` (**`-74.6%`**) |
| **`1.5B` `1. Setup`** | `21.50 s` (`22.33 s`) | **`11.29 s`** (`11.87 s`) | **`1.90×`** / **`1.88×`** | `48.54 GiB -> 6.40 GiB` (**`-86.8%`**) |
| **`1.5B` `4. Prove` (`T=256`)** | `42.25 s` (`46.71 s`) | **`23.27 s`** (`25.89 s`) | **`1.82×`** / **`1.80×`** | `113.24 GiB -> 29.79 GiB` (**`-73.7%`**) |
| **`3B` `1. Setup`** | `47.04 s` (`47.95 s`) | **`22.53 s`** (`23.09 s`) | **`2.09×`** / **`2.08×`** | `96.62 GiB -> 12.44 GiB` (**`-87.1%`**) |
| **`3B` `2. Link`** | `17.58 s` (`19.03 s`) | **`11.91 s`** (`12.41 s`) | **`1.48×`** / **`1.53×`** | `44.11 GiB -> 12.43 GiB` (**`-71.8%`**) |
| **`3B` `4. Prove` (`T=16 / 64 / 128`)** | `7.71 / 21.54 / 34.64 s` | **`4.80 / 13.36 / 22.78 s`** | **`1.61× / 1.61× / 1.52×`** | `123.00 -> 52.82 GiB` at `T=128` (**`-57.1%`**) |
| **`8B` `1. Setup`** | `93.18 s` (`94.14 s`) | **`53.86 s`** (`54.42 s`) | **`1.73×`** / **`1.73×`** | `192.68 GiB -> 26.37 GiB` (**`-86.3%`**) |
| **`8B` `2. Link`** | `33.15 s` (`35.36 s`) | **`16.57 s`** (`17.11 s`) | **`2.00×`** / **`2.07×`** | `88.12 GiB -> 24.47 GiB` (**`-72.2%`**) |
| **`8B` `4. Prove` (`T=16`)** | `12.55 s` (`26.44 s`) | **`7.47 s`** (`12.39 s`) | **`1.68×`** / **`2.13×`** | `90.08 GiB -> 36.30 GiB` (**`-59.7%`**) |
| **`8B` `4. Prove` (`T=64`)** | `30.60 s` (`45.23 s`) | **`18.86 s`** (`23.93 s`) | **`1.62×`** / **`1.89×`** | `139.96 GiB -> 71.15 GiB` (**`-49.2%`**) |
| **`8B` `4. Prove` (`T=128`)** | `66.76 s` (`81.41 s`) | **`42.57 s`** (`47.86 s`) | **`1.57×`** / **`1.70×`** | `209.29 GiB -> 105.13 GiB` (**`-49.8%`**) |
