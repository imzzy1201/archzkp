# `archzkp` Production System — Architecture & Optimization Master Plan

> [!IMPORTANT]
> **Locked-In Design Baseline**
> - **Model Scope & Tiers**: Mainstream Dense Transformer families (`Llama 3.2/3.1`, `Qwen2.5`, `Qwen3`, `SmolLM2`) across **`1B`** ($S_{\text{cap}} = 8,192, D = 128$) and **`8B`** ($S_{\text{cap}} = 32,768, D = 128$) production tiers on single 80GB H100 GPUs, plus **`TINY`** ($S_{\text{cap}} = 128, D = 16$) for sub-second differential regression against frozen `archzkp-toy` (`v1.0-toy-archive`).
> - **Execution Stack**: Standalone **C++20 / CUDA (`sm_90a` H100 + OpenMP CPU backend)** native binaries for `setup`, `link`, `prove`, `verify`, and `serve_q12`; **Python is strictly an offline compiler** converting HuggingFace `.safetensors` & tokenizers into deterministic binary container bundles.
> - **Recursive PCS & 128-Bit Soundness**: **OOD-free Unique-Decoding Recursive `Fold + Code-Switch` PCS** ($\rho = 1/8$, 24/28-bit Fiat–Shamir PoW grinding, ultra-flat joint wide trees, shared periodic `mask row`), supporting two runtime presets in **one identical wire/code engine**:
>   - `--regime=ca` *(default)*: `[BCIKS20]` $d/2$ Unique-Decoding Correlated Agreement ($q = 128, h = 7$ at 28-bit PoW, 6-bit 46-domain union/discrete slack $\to$ **`3.2–4.2 MiB` on `1B`**, **`4.1–6.7 MiB` on `8B`**);
>   - `--regime=d3` *(strict zero-external-theorem)*: `[AHIV17]` / `Ligerito` elementary $d/3$ bound ($q = 214, h = 7$ at 28-bit PoW $\to$ **`4.7–5.8 MiB` on `1B`**, **`6.1–9.3 MiB` on `8B`**).
> - **Lifecycle & Serving**: Sealed Master Commitment $C_{M,0}$ + Re-Blinded Replicas $C_{M,j}$ with zero-knowledge **`Link Proof` ($\pi_{\text{link}}$)** + decoupled frontend **`INT8 Tensor Core` (`IMMA`) bit-exact `Q12.12` engine** (cross-request `Batch IOP` reserved as an optional post-core extension).

---

## 1. Non-Negotiable Security & Architecture-Hiding Red Lines

Every optimization in `archzkp` must preserve four core invariants:

1. **100% Public-Parameter-Determined Shapes**: Every matrix dimension, joint tree layout, Merkle `Cap-Layer` depth, recursive `Code-Switch` round count, and `LogUp-GKR` binary tree depth is a deterministic function of **only** the public tuple `(tier_id, B_V, T, K_pad, max_openings, regime, pow_bits)` — never of active drawer occupancy `is_real == 1`, layer count $L$, or weight-fitted `scale` files.
2. **Full Saturating `Q12.12` Arithmetic (`0-bit` Refusal Leakage)**: Maintain exact signed `int20` static weights, saturating `int24` activations, exact greedy tie-breaking ($\Delta \ge 0$), exact sliding-window causal inequalities, and `RMSNorm` `isqrt` sandwich checks. Non-saturating `CanServe` aborts, random-projection range tests, and `Clipped-Gap` logit relaxations are excluded.
3. **Cross-Layer Pool Shuffling (No Public Layer `Segments`)**: Preserve the four layer-erased operator pools (`EmbedPool`, `LinearPool`, `PointwisePool`, `AttentionPool`) and unordered `BusWiring` multiset reconciliation. H100 80GB HBM capacity is achieved via **prover-internal pool-chunked on-chip streaming**, never public layer-by-layer segmentation.
4. **128-Bit Non-Interactive ROM Security & Constant-Capacity GPU Witness Scope (`G8`)**: All algebraic challenges live in the ~192-bit cubic extension $\mathbb{E}$ over Goldilocks $P = 2^{64} - 2^{32} + 1$. Inside `run_batch_witness`, the CUDA VM executes branchless full-causal `[0..t]` attention scans (independent of private `W_swa`), race-free `atomicAdd`-sunk tier-capacity GEMM & attention idle-complement padding (writing to a dedicated 2 MiB `d_idle_sink` without touching `d_X`), and dense full-container pool witness extraction across all `is_real = 0` and `1` slots alike. Sequential DAG wave count follows compiled DAG depth, active non-padded light elementwise wave launches (`Embed`/`Norm`/`RoPE`/`SwiGLU`) and data-dependent LUT indices execute on the prover's private GPU, and `archzkp_serve_q12` / autoregressive generation runs unpadded active waves for low-latency serving.

---

## 2. Quantitative Baseline vs. Production Targets

| Metric ($T = 512, K_{\text{pad}} = 64$, 128-bit Security) | `archzkp-toy` Extrapolated to `1B` | `archzkp` Production (`1B` Tier) | `archzkp` Production (`8B` Tier) | Primary Enablers |
| :--- | :---: | :---: | :---: | :--- |
| **Online Proof Size $\|\pi_{\text{infer}}\|$** | `37.0 GiB` | **`1.8–3.0 MiB`** (`ca`)<br>`2.9–4.9 MiB` (`d3`) | **`3.1–5.5 MiB`** (`ca`)<br>`5.0–9.0 MiB` (`d3`) | Flat joint trees + shared `mask row` + variable `3–5`-round `Code-Switch` + `LogUp-GKR` + PoW |
| **Merkle Trees per Online Proof** | `5,343` trees | **`2` master trees** + **`3` fold trees** | **`2` master trees** + **`3` fold trees** | Joint base-field stacking + periodic `mask row` + `LogUp-GKR` |
| **Static Commitment Quota Lifetime** | Hard cliff at `16` queries | **Unlimited** (`4,096+` queries/replica $\times$ $\infty$ linked replicas) | **Unlimited** (`4,096+` queries/replica $\times$ $\infty$ linked replicas) | Sealed master $C_{M,0}$ + re-blinded $C_{M,j}$ + `Link Proof` $\pi_{\text{link}}$ |
| **Resident H100 HBM3 Footprint** ($T=1024$) | `> 250 GiB` (OOM) | **`10.0 GiB` / `80 GiB`** (`6 GiB` $W$ + `4 GiB` $X$) | **`40.0 GiB` / `80 GiB`** (`24 GiB` $W$ + `16 GiB` $X$) | On-chip pool-chunked streaming + virtual polynomials + `LogUp-GKR` |
| **CPU Single-Core Verify Time** | `~25–30 min` | **`~8–18 ms`** (`ca`) / `~15–30 ms` (`d3`) | **`~12–25 ms`** (`ca`) / `~20–40 ms` (`d3`) | $O(q \log^2 S)$ openings + `Cap-Layer` + `v^3 - 2` `dot3` arithmetic |
| **Frontend Token Streaming Latency** | CPU reference VM only | **`0%` ZKP overhead** (native GPU decode speed) | **`0%` ZKP overhead** (native GPU decode speed) | `3×3` mixed `u8/s8` PTX `IMMA` bit-exact `Q12.12` frontend |

---

## 3. System Architecture & Repository Layout

```mermaid
flowchart LR
  subgraph Offline["1. Offline Python Compiler & Master Setup"]
    HF["HF Checkpoint (.safetensors + tokenizer)"] --> PY["tools/compile_hf_model.py"]
    PY --> BND[".azkp_model (44 shuffled tables, Q12.12)"]
    BND --> SU["archzkp_setup (CUDA/CPU)"]
    SU --> CM0["Sealed Master C_{M,0} + pi_setup"]
    CM0 --> LK["archzkp_link (CUDA)"]
    LK --> CMJ["Active Replica C_{M,j} + pi_link + 32B PRF Seed"]
  end

  subgraph Online["2. Decoupled Online Serving & Proving"]
    REQ["Client Prompt + 32B Nonce"] --> FE["archzkp_serve_q12 (H100 INT8 Tensor Core IMMA)"]
    FE -->|"0% latency bit-exact Q12.12 stream"| RESP["Response Tokens"]
    FE -->|"async job (prompt, response)"| PRV["archzkp_prove (H100 Streaming CUDA)"]
    CMJ --> PRV
    PRV --> PI["pi_infer (1.8 - 5.5 MiB) + pi_link"]
  end

  subgraph Client["3. Lightweight Verification"]
    CM0 -->|"verify once -> verified_master_digest"| VF["archzkp_verify (Pure C++20 CPU, ~10-25 ms)"]
    RESP --> VF
    PI --> VF
  end
```

### Target Directory Tree

```text
archzkp/
├── CMakeLists.txt                      # C++20 + CUDA (sm_90a H100) + OpenMP build system
├── README.md
├── docs/
│   ├── PRODUCTION_PLAN.md              # Master architecture, 18-technique optimization stack & M0-M6 roadmap
│   ├── WIRE_FORMAT.md                  # Deterministic byte-exact wire spec (C_M, pi_setup, pi_link, pi_infer)
│   └── SOUNDNESS_ACCOUNTING.md         # Exact 128-bit error ledger for --regime=ca and --regime=d3
├── include/archzkp/
│   ├── common/                         # TierConfig (TINY/1B/8B), binary endianness IO, public LUTs (T_u16, T_fn)
│   ├── field/                          # Goldilocks F_p, ExtField F_p[v]/(v^3 - 2), dot3 130-bit delayed reduction
│   ├── crypto/                         # BLAKE2b-256 SIMD/CUDA, Fiat-Shamir Transcript, PoW grinder, PRF seed vault
│   ├── ntt/                            # 8-coset radix-8/64 shift-twiddle NTT (CPU OpenMP + CUDA SM Four-Step)
│   ├── pcs/                            # Joint flat-wide Merkle + Cap-Layer + periodic mask row + Recursive Code-Switch
│   ├── iop/                            # Delayed-extension Gruen ZeroCheck, BAT-sigma batcher, ZK-masked LogUp-GKR, AuthFold
│   ├── vm/                             # Bit-exact Q12.12 Tile-Bus VM (CPU reference + CUDA dense + INT8 IMMA frontend)
│   ├── pools/                          # Setup DAG/SSA pool, LinkProof, Embed/Greedy(K_pad)/Linear, Pointwise, Causal-Attn, Bus
│   └── protocol/                       # Top-level Prover & Verifier state machines + symbolic byte-manifest calculator
├── src/
│   ├── cpu/                            # C++20 OpenMP implementations (100% bit-identical to CUDA kernels; powers Verifier)
│   ├── cuda/                           # H100 sm_90a kernels (Four-Step NTT, BLAKE2b/PoW, streaming SumCheck, IMMA Q12.12)
│   └── cli/                            # Standalone binaries: archzkp_setup, archzkp_link, archzkp_prove, archzkp_verify, archzkp_serve_q12
├── tools/
│   ├── compile_hf_model.py             # Offline HF (.safetensors / SentencePiece / tiktoken) -> .azkp_model & .azkp_tok exporter
│   └── diff_against_toy.py             # Cross-repo bit-exact regression driver against archived archzkp-toy on TINY
└── tests/
    ├── cpp/                            # Field/NTT/PCS/LogUp-GKR/Gadget/Tamper-rejection CTest suites (CPU & CUDA parity)
    └── e2e/                            # Heterogeneous hiding tests (SmolLM2-135M/360M, Qwen2.5-0.5B/7B, Qwen3-0.6B/8B, Llama-3.2-1B/3.1-8B)
```

---

## 4. Complete 18-Technique Optimization Stack

### Layer A — PCS & Proof-Size Compression (`37 GiB` $\to$ `1.8–5.5 MiB`)

> [!NOTE]
> **Coupled Three-Way PCS Upgrade**
> On `1B` ($T = 128$, `18.43 GiB` total in `archzkp-toy` layout), `93.7%` (`17.25 GiB`) came from Pass-0 vertical column cells across tall $\sqrt{S}\times\sqrt{S}$ matrices, and `503.6 MiB` came from inline `m_prime` row vectors inside 611 `ZK_ZeroCheck` calls. Replacing only `TestInterleavedGroup`'s final row with recursion could never reach MiB proofs; **Techniques #1, #2, and #3 operate as one coupled unit**.

1. **Ultra-Flat Wide-Matrix Geometry & Joint Master Commitment Trees (`Jagged / Stacked Layout`)**
   - Stack all 44 static tables into **1 Joint Static Master Tree** ($M_{\text{stat}} = 512$ rows $\times K_{\text{stat}} = 2^{23}$ cols on `1B`; $M_{\text{stat}} = 1,024 \times 2^{24}$ on `8B`, codeword length $n_{\text{code}} = 8 K_{\text{stat}} \le 2^{27} \ll 2^{32}$ Goldilocks radix-2 limit).
   - Stack all online pool witness tables (in deterministic public-container order) into **1 Joint Online Master Tree** ($M_{\text{onl}} \approx 768\text{–}1,536$ rows on `1B`, $1,536\text{–}3,072$ rows on `8B` at $T = 512$, $n_{\text{code}} \le 2^{27}$). Column leaf hashes bind the full vertical slice across stacked rows in a single salted BLAKE2b hash, eliminating 5,300+ redundant Merkle trees.
2. **Shared Periodic `Mask Row` (`x mod n_zk`) + `24B` Scalar Claim Batching (`BAT-sigma`)**
   - Replace per-`ZeroCheck` 1-row mask trees (`4,617` trees in `SMALL`) and inline `m_prime` vectors (`~500 MiB`) with **1 shared mask row** attached to the Online Master Tree.
   - **Short-Code Periodic Folding**: Encode the mask polynomial over a compact domain $n_{\text{zk}} = 8 k_{\text{zk}} \ll n_{\text{code}}$ (with minimum message width `periodic_mask_n_zk` = $k_{\text{zk,min}} = 2^{13} \implies n_{\text{zk}} \ge 2^{16}$, algebraically $M(X^{n_{\text{code}} / n_{\text{zk}}})$) and hash $M[x \bmod n_{\text{zk}}]$ into master leaf $x$, shrinking mask NTT cost by **$1,000\times$**.
   - Every `ZeroCheck`, `LogUp-GKR` leaf claim, and `OpenPublic` outputs **only a 24-byte masked scalar** (consuming 1 blinding slot in the shared mask row); at phase end, a fresh challenge $\chi$ combines all point-evaluation claims via powers $\chi^i$ (`BAT-sigma`) into **one** linear row-folding vector for the PCS.
3. **Variable Recursive $16\times$ `Fold + Code-Switch` PCS (`3–5` Rounds) with Dual OOD-Free Regimes (`ca` & `d3`)**
   - Instead of transmitting the folded wide extension vector $\mathbf{u}^{(0)} \in \mathbb{E}^{K}$ (`128–384 MiB`), reshape $\mathbf{u}^{(r)}$ into $16$ rows $\times (K / 16)$ columns (+ 1 short periodic blinding mask row), RS-encode at rate $\rho = 1/8$, commit its Merkle root, verify consistency with the previous tree at $q$ sampled columns, and fold the 16 rows with a fresh challenge.
   - Follow the deterministic public schedule `k_{r+1} = k_r / 16` while `k_r > 4096` and `k_r / 16 >= q_pcs + 2`: **3 rounds** ($16^3 = 4,096\times$ width compression) for standard geometries and **up to 5 rounds** at $K_{\text{msg}} = 2^{29}$ ($n_{\text{code}} = 2^{32}$), transmitting the tiny base-case polynomial ($\le 4,096$ extension elements $\approx 96\text{ KiB}$) directly.
   - **Unified Dual Preset (`0` OOD machinery)**: Both `--regime=ca` ($\delta = (1-\rho)/2 = 7/16 \implies q = 128$ at 28b PoW) and `--regime=d3` ($\delta = (1-\rho)/3 = 7/24 \implies q = 214$ at 28b PoW) stay strictly within unique decoding (with 6-bit union + discrete slack `134 - pow_bits` clearing $> 128$-bit soundness across all 33 `pow_bits in [0..32]` and all $\le 46$ joint RS domains: `Setup: 6 + 5 = 11`, `Link: 6 + 6 + 3 = 15`, `Online: 6 + 6 + 5 + 3 = 20`), sharing 100% identical C++20/CUDA code and wire parser.
4. **GPU Fiat–Shamir PoW Challenge Grinding (`24–28 bits`)**
   - Before sampling column indices, require a 64-bit `pow_nonce` in the transcript whose domain-separated 41-byte BLAKE2b digest (`0x03 || pow_seed || LE64(pow_nonce)`) has $w_{\text{pow}} \in \{24, 28\}$ leading zero bits. An H100 evaluates $2^{28}$ 1-block BLAKE2b hashes in **`< 8 ms`**, contributing `24–28 bits` of concrete ROM work factor at **8 bytes of proof size and 0 blinding-tail consumption**.
5. **Fixed-Depth Merkle `Cap-Layer` Caching**
   - For any tree of depth $D_{\text{tree}}$, transmit all $2^h$ internal hashes at fixed depth $h = \lfloor \log_2 q \rfloor$ ($h = 7$ for $q = 128$ and $q = 214$ at 28b PoW) once, and emit only the bottom $D_{\text{tree}} - h$ sibling hashes per opened column. Cuts Merkle path bytes by **~42%** while keeping total proof byte size **100% deterministic and collision-invariant** across heterogeneous architectures.
6. **Sum-Check $h(1)$ Omission**
   - In every degree-$d$ ($d \in \{2, 3\}$) Sum-Check round with running sum `claim`, omit $h(1)$ from the wire and reconstruct $h(1) := \text{claim} - h(0)$ in the verifier, shrinking all Sum-Check round payloads by **25%–33%** (`72 B` instead of `96 B` for cubic rounds; `48 B` for quadratic rounds).

---

### Layer B — Lookup & Arithmetization Slimming (`~3.5×` Smaller Online Witness, Zero Leakage)

7. **ZK-Masked `LogUp-GKR` (Papini–Haböck 2023) + `LogUp*` Indexed Small-Table Batches**
   - Replace all 282 committed 24-byte cubic-extension reciprocal tables $(\gamma + Q^*)^{-1}$ with a binary GKR fraction-addition tree reducing $\frac{a_{2i}}{b_{2i}} + \frac{a_{2i+1}}{b_{2i+1}} = \frac{a_{2i} b_{2i+1} + a_{2i+1} b_{2i}}{b_{2i} b_{2i+1}}$ layer-by-layer via quadratic/cubic Sum-Checks blinded through the shared scalar mask row (plus a random zero-sum fraction pair masking the total sum).
   - Binary tree depth depends solely on public container sizes $\log_2 L$; Phase-2 extension-field table NTTs and commitments drop to **0** (eliminating **~60%+ of online NTT & Merkle work**). Consolidate all `T_u16` range checks per pool into one batched `LogUp-GKR` reduction against a single multiplicity vector $m_{\text{u16}}[0..65535]$.
8. **Single-Pass Two-Axis `(1, 2)` `AuthFold` on `W` and `X` (Eliminating `W_bar` & `X_bar`)**
   - After committing `u_bar` and `w_bar` in `LinearPool` and drawing column challenge $\boldsymbol{\alpha}_k$, fold static weights $\mathbf{W}[R_{\text{cap}}, D, D]$ directly along both tile axes `(1, 2)` with $\mathrm{eq}(\mathbf{r}_j) \otimes \mathrm{eq}(\boldsymbol{\alpha}_k)$ in a **single** `AuthFold` pass to `wb_tilde` (and similarly fold $\mathbf{X}[S_{\text{cap}}, T, D]$ along `(1, 2)` directly to `x_tilde`), deleting the massive 24B intermediate extension table `W_bar` (`384 MiB` on `1B`, `1.5 GiB` on `8B`) and halving static-weight Sum-Check passes.
9. **Degree-3 Single-Slack `SatRoundShift12` over 16-Bit `T_u16` (`23` Tables $\to$ `6` Columns)**
   - Replace `T_u12` (4,096 rows) with **`T_u16` (65,536 rows)** and compress every saturating `Q12.12` round-shift-clamp from 23 auxiliary tables down to **6 base-field columns**:
     - `y_lo` $\in T_{\text{u16}}$, `y_hi` $\in [0, 2^8)$ (checked via $2^8 y_{\text{hi}} \in T_{\text{u16}}$), defining virtual clamped output $y := y_{\text{lo}} + 2^{16} y_{\text{hi}} - 2^{23} \in [-2^{23}, 2^{23}-1]$;
     - `r` $\in [0, 2^{12})$ (checked via $16 r \in T_{\text{u16}}$ and $r \in T_{\text{u16}}$);
     - `s` $\in \{0, 1\}$ (overflow sign bit) and 3 limbs `d_0, d_1, d_2` $\in T_{\text{u16}}$ defining unsigned overflow slack $d := d_0 + 2^{16} d_1 + 2^{32} d_2 \in [0, 2^{48})$.
   - Enforce three degree-$\le 3$ `ZeroCheck` identities (where $|4096(y + (1-2s)d) + r - 2048| < 2^{60.01} \ll P/2$, impossible to wrap mod $P$ even at $F_{\max}=512, D=128$):
     $$s(1 - s) = 0, \qquad \text{acc} + 2048 - \bigl(4096\bigl(y + (1 - 2s)d\bigr) + r\bigr) = 0$$
     $$(1 - s)\cdot d \cdot (2^{23} - 1 - y) = 0, \qquad s \cdot d \cdot (y + 2^{23}) = 0$$
10. **Causal Lower-Triangular `AttentionPool` Packing + Virtual Polynomials**
    - Because causal masking ($j > t \implies \text{mask} = 0$) is a public architectural constant across all target decoders regardless of private sliding window $W_{\text{swa}}[h]$, materialize attention score/probability witnesses **only over the causal lower triangle** $\{(t, j) : 0 \le j \le t\}$ (length $T_{\Delta} = 2^{\lceil \log_2(T(T+1)/2) \rceil} = T^2 / 2$ for $T \ge 2$, using a public index-unpacking MLE), immediately halving all $O(T^2)$ tables.
    - Keep derived linear/boolean columns ($b_{\text{out}} = 1 - M_{\text{win}}$, $m_{\text{keep}} = M_{\text{win}}(1 - b_{\text{big}})$, window distance differences) as **virtual polynomials** evaluated inline inside Sum-Check rather than NTT-committed columns, cutting `AttentionPool` HBM and cell count by **60%+**.
11. **LSB-First MLE Parity Evaluation in `RoPE`**
    - Under LSB-first channel indexing, bit 0 of the channel coordinate naturally selects even vs. odd RoPE pairs: $U_{\text{rope}}(0, \mathbf{r}) = u_{\text{even}}(\mathbf{r})$ and $U_{\text{rope}}(1, \mathbf{r}) = u_{\text{odd}}(\mathbf{r})$. Open $(0, \mathbf{r})$ and $(1, \mathbf{r})$ directly on `U_rope` and `Y_rope`, eliminating **4 half-width tables (`u_even, u_odd, y_even, y_odd`) and 1 `ZeroCheck`**.
12. **Output-Only `LM Head` & `Greedy` Materialization over Public $K_{\text{pad}}$**
    - Because prompt length $P_{\text{len}}$ and response length $R_{\text{len}}$ are public statement inputs, define $K_{\text{pad}} := 2^{\lceil \log_2 \max(R_{\text{len}}, 1) \rceil}$ and route only the $K_{\text{pad}}$ active prediction rows `[P_len - 1 .. P_len + R_len - 2]` into `Z_logit` and `delta_greedy` ($K_{\text{pad}} \times V_{\text{pad}}$ instead of $T \times V_{\text{pad}}$), shrinking vocab-wide tables by **10×–64×** on long-prompt workloads with zero architecture leakage.

---

### Layer C — Field, NTT, Sum-Check & H100 Streaming CUDA Engine

13. **Goldilocks $\mathbb{F}_P[v]/(v^3 - 2)$ + 130-Bit `dot3` Delayed Reduction + 6-Mul Karatsuba**
    - Since $2^{(P-1)/3} \equiv 2^{32} - 1 \neq 1 \pmod P$, $v^3 - 2$ is irreducible over $\mathbb{F}_P$ and replaces `×7` modular multiplications with single `add(a, a)` operations.
    - Accumulate 3-term inner products $\sum_{i=0}^2 a_i b_i$ in unreduced 130-bit `(uint64_t lo, hi, uint32_t carry)` registers (`PTX mad.lo.cc.u64 / madc.hi.cc.u64` on CUDA; `__uint128_t` on CPU) using $2^{128} \equiv -2^{32} \pmod P$ to invoke branchless Goldilocks reduction **only 3 times per $\mathbb{E}$-multiplication** instead of 11.
14. **8-Coset Compact NTT + Radix-8/64 Bit-Shift Twiddles + Shared-Memory Four-Step CUDA NTT**
    - Compute rate-$\rho = 1/8$ RS codewords as **8 independent length-$K$ coset NTTs** (multiplying input coefficients by $\omega^{c \cdot i}$ for $c \in [0..7]$, avoiding zero-padded $8K$ buffers and their dead top 3 butterfly layers).
    - Exploit $2^3 = 8$ being a primitive 64th root of unity modulo $P$ ($2^{96} \equiv -1 \pmod P$) to replace 64-bit modular multiplications in the bottom 6 butterfly stages with register bit-shifts, fused inside H100 228KB SM Shared Memory via a Four-Step ($\sqrt{K} \times \sqrt{K}$) matrix-transpose NTT pipeline.
15. **Small-Value Delayed-Extension Sum-Check + Gruen `ZeroCheck` + Lazy Broadcast**
    - **Delayed Extension Lifting (Bagad–Dao–Domb–Thaler 2025/2026)**: Execute early Sum-Check rounds over base-field / `int64` columns directly in $\mathbb{F}_P$ (accumulating univariate evaluations against folded $\mathbb{E}$ eq-weights without lifting the entire multi-billion-element witness table to 24B $\mathbb{E}$), materializing $\mathbb{E}$ arrays only after several rounds of $2\times$ table halving.
    - **Gruen's Factorization (`ePrint 2024/108`)**: Factor $\mathrm{eq}(\boldsymbol{\tau}, \mathbf{x})$ dynamically round-by-round instead of allocating a full-size $24\text{B} \times L$ `eq` table.
    - **Lazy Broadcast & Indicator Slicing**: Skip folding on any broadcast column whose `bit_dependency_mask` is `0` on the current axis, and short-circuit `1[c == 0]` indicator sums via stride-slices.
16. **Single-H100/H200 On-Chip Pool-Chunked Streaming Engine & Single-GPU Context Envelope**
    - Keep only compact 3-byte `W` (`6.0 GiB` on `1B`, `24.0 GiB` on `8B`) and `int32` activation bus `X` permanently resident in Hopper HBM (supporting single-GPU CUDA VM contexts up to **`T = 8,192` on `1B`** and **`T = 2,048` on `8B`** within 80–141 GiB Hopper HBM, with `d_X = 32 GiB` at `8B, T = 2,048` and `1B, T = 8,192`).
    - Process pools sequentially (`Embed/Greedy` $\to$ `Linear` $\to$ `Pointwise` $\to$ `Causal-Attn` $\to$ `BusWiring`) in HBM row-chunks (measured **`26.84 GiB` peak GPU VRAM** on `8B` at $T = 16$, column-striped `< 2 GiB` CUDA leaf hashing, subtree-tiled `<= 2 GiB` GPU Merkle construction, Pool 4 head-tiling using `max(256 MiB, 1 head)` = **`281 MiB` at `T = 2,048`**, and automatic CPU fallback in `prove_inference` whenever $T$ exceeds free GPU VRAM up to protocol limit $T_{\max} = 262{,}144$).

---

### Layer D — Unlimited Commitment Lifecycle & Zero-Latency Serving

17. **Sealed Master Commitment $C_{M,0}$ + Re-Blinded Replicas $C_{M,j}$ + `Link Proof` ($\pi_{\text{link}}$) + 32B PRF Seed Vault**
    - **One-Time Master Setup**: `archzkp_setup` builds $C_{M,0}$ and proves full 44-table range, DAG acyclicity, `RMSNorm` pivot barriers, and SSA unique-writer invariants in $\pi_{\text{setup}}$ **once**. $C_{M,0}$'s private vault is then permanently sealed (`0` online queries ever opened against $C_{M,0}$).
    - **High-Quota Replicas & Lightweight `Link Proof`**: Each active serving replica $C_{M,j}$ re-encodes the exact same 44 static tables using a fresh 32-byte CSPRNG master seed with tail budget $B_{\text{tail}} = (Q_{\text{rep}} + 1) \cdot q_{\text{pcs}}$ for **$Q_{\text{rep}} = 4,096$** online sessions ($\approx 5.1\times 10^5$ blinders $\ll K_{\text{stat}} = 2^{23}$), accompanied by a compact zero-knowledge **`Link Proof` $\pi_{\text{link}}$** (`~2–4 MiB`, proving via `AuthFold` at a Fiat–Shamir random point that $C_{M,j}$ and $C_{M,0}$ agree on the unblinded data slice of all 44 tables without re-running DAG/SSA checks).
    - **32-Byte PRF Seed Vault**: Disk persistence stores only `(32B hedged prf_seed, atomic used_queries counter, Merkle cap layer)` protected by interprocess file locking on both POSIX (`flock`) and Windows (`CreateFileW` + `LockFileEx`), keyed BLAKE2b MACs, existing-vault overwrite rejection, and hedged per-link / per-query / per-PCS-session seeds (`AZKP_REPLICA_SEED_HEDGE_V1`, `AZKP_ONLINE_{PRF,SESS}_HEDGE_V1`, `AZKP_PCS_SESS_HEDGE_V1`) preventing concurrent or accidental quota/seed reuse within a local host vault (multi-host clusters assign distinct linked replicas $C_{M,j}$ per worker).
18. **Decoupled Frontend `3×3` Mixed `u8/s8` PTX `IMMA` (`INT8 Tensor Core`) `Q12.12` Engine**
    - Split every `int20` weight exact-bijectively into 3 bytes $w = v_0 + 2^8 v_1 + 2^{16} t_2$ ($v_0, v_1 \in [0, 255]$ `u8`, $t_2 \in [-8, 7]$ `s8`) and every `int24` activation into 3 bytes $x = u_0 + 2^8 u_1 + 2^{16} s_2$ ($u_0, u_1 \in [0, 255]$ `u8`, $s_2 \in [-128, 127]$ `s8`).
    - Execute 9 H100 `mma.sync.aligned.m16n8k32.row.col.s32.{u8,s8}.{u8,s8}.s32` instructions per $D = 128$ tile (max `s32` partial sum $128 \times 255^2 = 8,323,200 \ll 2^{31}-1$, zero accumulator overflow) and shift-accumulate into `int64` before `SatRoundShift12`.
    - Delivers **~440 effective TFLOPS** of bit-exact `Q12.12` arithmetic on H100 — streaming tokens to the user at native GPU decode speed (`0%` ZKP latency tax) with **100.00% bit-for-bit token agreement** with `archzkp_prove`, dispatching `(prompt_ids, response_ids, client_nonce)` asynchronously to background H100 prover workers.

---

## 5. Phased Implementation Plan & Verification Gates (`M0` $\to$ `M6`)

All heavy builds, CUDA kernel benchmarks, and multi-checkpoint hiding tests execute on the course Slurm cluster (`llm-node01..08`, 8×H100 80GB + 192 CPUs per node; pure-CPU builds/tests submit without `--gres=gpu`, GPU runs allocate 1 H100 via `--gres=gpu:1`).

| Milestone | Scope & Key Deliverables | Concrete Acceptance & Anti-Bug Gate |
| :---: | :--- | :--- |
| **`M0`**<br>*Repo & Field/NTT Core* | Initialize `CMakeLists.txt` (C++20 + CUDA `sm_90a` + OpenMP); implement `Fp`, `ExtField` ($v^3 - 2$, `dot3` 130-bit delayed reduction, 6-mul Karatsuba), SIMD/CUDA `BLAKE2b-256`, `Transcript`, GPU `PoW` grinder, and 8-coset shift-twiddle CPU + Four-Step CUDA NTT. | `100%` bit-exact CPU == CUDA parity across $2^{10}\dots 2^{27}$ NTTs; randomized field/polynomial identities; H100 28-bit PoW `< 10 ms` & $2^{26}$-point NTT throughput benchmarked. |
| **`M1`**<br>*Offline Compiler & `IMMA` VM* | Build `tools/compile_hf_model.py` supporting real HF `Llama-3.2-1B`, `Llama-3.1-8B`, `Qwen2.5-0.5B/7B`, `Qwen3-0.6B/8B`, `SmolLM2-135M/360M` + `TINY` models; implement CPU reference `Q12.12` Tile-Bus VM + CUDA dense VM + `3×3` `u8/s8` PTX `IMMA` frontend `archzkp_serve_q12`. | Cross-repo differential gate (`tools/diff_against_toy.py`) achieves **100% bit-exact bus & greedy token match** against archived `archzkp-toy` on `TINY`, and **100% bit-exact match** across CPU VM == CUDA dense VM == H100 `IMMA` frontend on real `1B`/`8B` checkpoints. |
| **`M2`**<br>*Flat Joint PCS & Recursive Code-Switch* | Implement Joint Master Tree packer, 32B PRF seed `ModelVault`, `Cap-Layer` Merkle proofs, short-code periodic `mask row` (`x mod n_zk`), `BAT-sigma` scalar batcher, and variable `3–5`-round $16\times$ Recursive `Fold + Code-Switch` PCS supporting `--regime=ca` ($q=128, h=7$) and `--regime=d3` ($q=214, h=7$). | Standalone C++20 `Verifier` accepts honest openings in `< 15 ms` (`1B`), rejects 100% of tampered leaves/caps/masks/PoW/degree attacks, and empirically passes bounded-query rank/independence blinding audit. |
| **`M3`**<br>*Fast IOPs (`Gruen` + `LogUp-GKR` + `T_u16`)* | Implement delayed-extension Gruen `ZeroCheck` (with $h(1)$ omission & lazy broadcast), ZK-masked `LogUp-GKR` + `LogUp*` (zero extension inverse tables), single-pass 2-axis `AuthFold`, and 6-column degree-3 `SatRoundShift12` over `T_u16`. | Exhaustive positive + adversarial soundness unit tests (boundary values $\pm 2^{23}$, overflow/underflow saturation, bad multiplicities, pole handling) with bit-identical CPU Prover == CUDA Prover transcripts. |
| **`M4`**<br>*Offline Setup & `Link Proof`* | Implement `archzkp_setup` (proving 44-table range, DAG acyclicity, `RMSNorm` pivot barriers, SSA uniqueness on sealed master $C_{M,0}$) and `archzkp_link` (generating re-blinded $C_{M,j}$ with $Q_{\text{rep}} = 4,096$ + $\pi_{\text{link}}$ equivalence proof) + rollback-safe atomic quota enforcement. | `archzkp_verify` validates $(C_{M,0}, \pi_{\text{setup}}) \to (C_{M,j}, \pi_{\text{link}})$, rejects any 1-bit weight/wiring mutation between $C_{M,0}$ and $C_{M,j}$, and enforces hard sealing of $C_{M,0}$. |
| **`M5`**<br>*Streaming Online Prover & All 4 Pools* | Implement HBM3 pool-chunked streaming `archzkp_prove` & CPU `archzkp_verify` across `EmbedPool`, `K_pad` `Greedy`, 2-axis `LinearPool`, `PointwisePool` (`RMSNorm` + LSB-parity `RoPE` + `SwiGLU`), lower-triangular virtual-poly `AttentionPool`, and `BusWiring`. | End-to-end `setup -> link -> serve_q12 -> prove -> verify` closed loop on `TINY` and `1B` real checkpoints (`SmolLM2-135M`, `Qwen2.5-0.5B`, `Qwen3-0.6B`, `Llama-3.2-1B`); `0` OOM, all negative tamper suites rejected. |
| **`M6`**<br>*`8B` Scaling, Byte-Identical Hiding Audit & Benchmarks* | Scale streaming tuning to `8B` tier ($S_{\text{cap}} = 32,768, T \le 2,048$) on single 80GB H100; run cross-family structural isomorphism audit (shared tokenizer, comparing `Llama` vs. `Qwen2.5` vs. `Qwen3` wire skeletons & exact byte lengths) and publish full H100 latency/throughput/size report. | **Byte-for-byte identical** $\|C_M\|$, $\|\pi_{\text{setup}}\|$, $\|\pi_{\text{link}}\|$, $\|\pi_{\text{infer}}\|$ and binary proof skeleton across heterogeneous `Llama` / `Qwen2.5` / `Qwen3` models in the same tier; `1B` proof **`< 3.5 MiB`**, `8B` proof **`< 6.0 MiB`** (`ca`), single-H100 memory **`< 60 GiB`**. |

> [!TIP]
> **Optional Post-Core Extension (`M7`)**
> Once `M0`–`M6` are verified, the Joint Static Master Tree's `BAT-sigma` linear claim interface naturally supports **Cross-Request `Batch IOP`** (merging static-tree `AuthFold` and Pass-0 column openings across $R \in [16, 64]$ concurrent requests while exporting per-request sub-proofs) without touching any pool constraint equation.
