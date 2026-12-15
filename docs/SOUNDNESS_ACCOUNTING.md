# `archzkp` 128-Bit ROM Soundness & Computational Zero-Knowledge Accounting (`ARCHZKP-PROD-V2`)

This document gives the concrete non-interactive Random Oracle Model (ROM) soundness theorems, 46-domain Reed–Solomon proximity ledger, algebraic $\mathbb{F}_{P^3}$ error ledger, and computational zero-knowledge hybrid proofs for all three production presets in **`ARCHZKP-PROD-V2`** (`II.1` + `II.3` + `II.4` + `II.6`):
- **`--regime=johnson`** *(V2 list-decoding preset)*: `[BCHKS25]` Theorem 4.6 / `[BCIKS20]` Theorem 4.1 Johnson list-decoding proximity gap + 1 masked Out-Of-Domain (OOD) sample + commitment-time static OOD anchor on reusable static trees ($\delta = 1 - \sqrt{\rho} - \eta = 1 - 1.05\sqrt{\rho} \approx 0.62877$, $q = 75$, $h = 6$, `num_ood_samples = 1`, $w_{\text{pow}} = 28$, **`76` blinding slots/opening + `3` static-anchor $\mathbb{F}_P$-rank slots** — preserving **`1.68×` quota headroom (`Q_rep = 6,899`)** and `+24B` on `|\pi_infer|`).
- **`--regime=ca`** *(OOD-free unique decoding)*: `[BCIKS20]` unique-decoding Correlated Agreement ($\delta = \frac{1-\rho}{2} = \frac{7}{16}$, $q = 128$, $h = 7$, `num_ood_samples = 0`, $w_{\text{pow}} = 28$).
- **`--regime=d3`** *(OOD-free elementary bound)*: `[AHIV17]` / `Ligerito` elementary distance bound ($\delta = \frac{1-\rho}{3} = \frac{7}{24}$, $q = 214$, $h = 7$, `num_ood_samples = 0`, $w_{\text{pow}} = 28$).

---

## 1. Field, `BLAKE3-256` Hash Domain Separation (`II.6`) & Code Parameters

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Protocol version & transcript tags | `ARCHZKP-PROD-V2`, `AZKP_PROD_{SU2,LK2,IN2,CMDIG2}` | Strict V1/V2 cross-version transcript separation |
| Base prime field $\mathbb{F}_P$ | $P = 2^{64} - 2^{32} + 1$ | 64-bit Goldilocks prime, $2^{32} \mid (P - 1)$ |
| Challenge extension field $\mathbb{E}$ | $\mathbb{F}_P[v]/(v^3 - 2)$ | $|\mathbb{E}| = P^3 \approx 2^{192.00} - 3 \cdot 2^{160}$, $|\mathbb{E}^*| = P^3 - 1$ |
| Merkle & ROM Hash $H$ (`II.6`) | **`BLAKE3-256` (32B) / `BLAKE3-XOF` (64B)** | Collision error $\le Q_{\text{RO}}^2 / 2^{257}$; preimage $\le Q_{\text{RO}} / 2^{256}$; 512-bit XOF mod $P$ bias $< 2^{-448}$; `squeeze_u64` exact `0` bias |
| Disjoint 1-byte unkeyed hash prefixes | `0x00`, `0x01`, `0x02`, `0x03`, `0x41` | `0x00` Merkle leaf (`AZKPLF2`/`AZKPAX2`), `0x01` Merkle internal node, `0x02` `Transcript`, `0x03` 41B PoW work hash, `0x41` (`'A'`) ASCII object commitment header (`AZKP_PROD_CMDIG2`) |
| Reed–Solomon rate $\rho$ | $\rho = 1 / 8$ (`rate_inv = 8`) | Unique radius $\delta_{\text{UD}} = 7/16 = 0.4375$; Johnson radius $\delta_J = 1 - 1.05\sqrt{1/8} = 0.62876894$ |
| Max message / codeword length | $K_{\text{msg}} \le 2^{29}$, $n_{\text{code}} = 8 K_{\text{msg}} \le 2^{32}$ | Strictly within the $2^{32}$ Goldilocks radix-2 subgroup across all tiers and $T \le 262{,}144$ |
| Column-query target budget | `needed_col_bits = max(134 - pow_bits, 16)` | 128-bit target + 6-bit union/discrete slack covering all $\le 46$ joint RS domains + $1/n_{\min}$ discrete gap |

### 1.1 `BLAKE3-256` Merkle & ROM Ledger (`II.6`)

`ARCHZKP-PROD-V2` adopts `BLAKE3-256` (7-round ChaCha-like compression with internal Merkle CV tree and native 32-bit AVX2/AVX-512/CUDA SIMD lanes) for all Merkle leaf/internal hashes and unkeyed/keyed ROM primitives (`32B` digests, `64B` XOF for bias-free mod-$P$ limb extraction, keyed `BLAKE3` PRF mode with 32-byte key):
1. **Strict Leaf vs. Internal Node Domain Separation**: Every Merkle leaf preimage begins with `0x00 || "AZKPLF2"` (joint master tree) or `0x00 || "AZKPAX2"` (auxiliary `B_0/B_1` or recursive code-switch tree), while every internal node hashes `0x01 || L (32B) || R (32B)`. Because every leaf preimage has byte 0 `== 0x00` and every internal node has byte 0 `== 0x01` (and exact 65-byte length), no leaf preimage can collide with an internal node or with any `Transcript` (`0x02`), PoW (`0x03`), or commitment digest (`0x41`) call.
2. **ROM Collision & Preimage Bounds**: Modeling `BLAKE3-256` (256-bit output, 256-bit internal CV) as a random oracle over $Q_{\text{RO}}$ total queries:
   - **Collision resistance**: $\varepsilon_{\text{coll}} \le \frac{Q_{\text{RO}}(Q_{\text{RO}} - 1)}{2 \cdot 2^{256}} \le \frac{Q_{\text{RO}}^2}{2^{257}}$ (128-bit birthday security).
   - **Second-preimage / target-preimage resistance**: $\varepsilon_{\text{pre}} \le \frac{Q_{\text{RO}}}{2^{256}}$.
   - **Salted unopened-leaf hiding (128-bit `Salt128`)**: $\varepsilon_{\text{salt}} \le \frac{N_{\text{trees}} \cdot Q_{\text{RO}}}{2^{128}}$ (unchanged from V1; `(tree_id, col_idx)` is fixed in the leaf header).
   - **512-bit XOF mod-$P$ statistical distance**: $\le 2^{-448}$ per limb (indistinguishable from uniform on $\mathbb{F}_P$).

---

## 2. Concrete Random Oracle Model (ROM) Security Theorem

Following the Fiat–Shamir + Proof-of-Work ROM methodology of `[BCS16]` / `EthSTARK` / `WHIR`, every PCS opening binds the complete pre-opening transcript (all Merkle roots, IOP round messages, OOD evaluations when `num_ood_samples == 1`, folded base polynomials, and masked scalars) into `pow_seed = Transcript::derive_pow_seed("pcs/open_pow", w_pow)` (domain prefix `0x02`) and requires a 64-bit `pow_nonce` satisfying:
$$\mathrm{leading\_zero\_bits}\bigl(\mathrm{BLAKE3\text{-}256}(\texttt{0x03} \;\|\; \text{pow\_seed}_{32\text{B}} \;\|\; \mathrm{LE64}(\text{pow\_nonce}))\bigr) \ge w_{\text{pow}}$$
(with canonical `pow_nonce == 0` enforced when $w_{\text{pow}} = 0$) before absorbing `(w_pow, pow_nonce)` and squeezing column indices.

**Theorem 1 (Concrete Multi-Proof ROM Knowledge Soundness — Tri-Regime V2)**:
Consider the joint 3-proof verification chain (`verify_setup` + `verify_replica_link` + `verify_inference`) across all $\le 46$ Reed–Solomon domains (`Setup`: $11$, `Link`: $15$, `Online`: $20$) with minimum codeword size $n_{\min} \ge 4096$. Under `RegimeParams::make_production(reg, pow_bits)` across all 33 valid `pow_bits in [0..32]` and all three regimes (`johnson`, `ca`, `d3`), for any adversary $\mathcal{A}$ making at most $Q_{\text{RO}}$ queries to the domain-separated `BLAKE3` random oracle:
$$\mathrm{Adv}_{\text{ROM}}(\mathcal{A}) \;\le\; Q_{\text{RO}} \cdot \bigl(\varepsilon_{\text{query,46}} + \varepsilon_{\text{alg}}\bigr) \;+\; \frac{Q_{\text{RO}}^2}{2^{257}}$$
At default `pow_bits = 28` (all lower-bound exponents rounded downward):
1. **`--regime=johnson`** (`q = 75`, `h = 6`, `num_ood_samples = 1`):
   - Continuous 46-domain query + PoW bound: $28 + 75 \cdot 1.4296107 - \log_2(46) = \mathbf{129.70\text{ bits}}$.
   - Discrete $1/4096$-adjusted 46-domain query + PoW bound: $28 + 75 \cdot 1.4286622 - \log_2(46) = \mathbf{129.62\text{ bits}}$ ($\varepsilon_{\text{query,46}} \le 2^{-129.62}$).
   - Algebraic Johnson MCA + OOD + static-anchor + IOP error: $\varepsilon_{\text{alg}}^{\text{johnson}} < 2^{-129.4}$ across all concrete `TINY`/`SMALL`/`1B`/`8B` geometries (strictly $< 2^{-128}$ even summing every binary Row-Merge fold, $B_0 + \lambda_{\text{init}}$, and every $16\times$ Code-Switch round across all 9 trees!).
   - Cross-proof static commitment binding (`Theorem 2b`): $\varepsilon_{\text{bind}}^{\text{johnson}} \le 2^{-151.35} + 2^{-179.35} + 2^{-187.35} + 2^{-129.62} \implies \ge \mathbf{129.62\text{ bits}}$!
   - Combined concrete ROM work factor: **$\ge 128.4\text{ bits} > 128\text{ bits}$**!
2. **`--regime=ca`** (`q = 128`, `h = 7`, `num_ood_samples = 0`):
   - Discrete 46-domain query + PoW bound: **$\ge 128.64\text{ bits}$** ($\varepsilon_{\text{alg}}^{\text{ca}} < 2^{-151.7}$).
3. **`--regime=d3`** (`q = 214`, `h = 7`, `num_ood_samples = 0`):
   - Discrete 46-domain query + PoW bound: **$\ge 128.83\text{ bits}$** ($\varepsilon_{\text{alg}}^{\text{d3}} < 2^{-151.7}$).
4. **All 33 `pow_bits in [0..32]`**: Every valid `(regime, pow_bits)` tuple clears strictly **`> 128.00` discrete 46-domain ROM bits** (minimum `128.77` bits for `johnson` at `pow_bits = 0, q = 94`; `128.38` bits for `ca` at `pow_bits = 7`; `128.66` bits for `d3` at `pow_bits = 0`).

---

## 3. Exact PCS Proximity, `[BCHKS25]` Johnson + Masked OOD (`II.1`) & 46-Domain RS Ledger

For any Joint Master Tree $t$ with $M_t$ rows ($M_t \le 2^{\ell_{R,t}}$, $\ell_{R,t} \le 25$), message width $K_{0,t} \le 2^{29}$, codeword length $n_{0,t} = 8 K_{0,t} \le 2^{32}$, optional periodic mask row of length $K_{\text{zk}} \le K_{0,t}$ ($n_{\text{zk}} = 8 K_{\text{zk}} \mid n_{0,t}$), and variable recursive $16\times$ `Fold + Code-Switch` schedule ($R_t \le 5$) terminating at $K_{R_t, t} \le 4096$ ($n_{R_t, t} \ge 4096$):

### 3.1 Theorem 2 — `[BCHKS25]` Johnson List-Decoding Proximity Gap + 1 Masked OOD Sample (`II.1`)

Under `--regime=johnson` at rate $\rho = 1/8$:
1. **Proximity Parameterization** (matching `whir/src/decoding.rs` and `RegimeParams::proximity_delta`):
   $$\sqrt{\rho} = \frac{1}{2\sqrt{2}} \approx 0.35355339, \qquad \eta := \frac{\sqrt{\rho}}{20} \approx 0.01767767, \qquad \delta_J := 1 - \sqrt{\rho} - \eta = 1 - 1.05\sqrt{\rho} \approx 0.62876894$$
   giving per-query soundness $-\log_2(1 - \delta_J) = -\log_2(1.05\sqrt{1/8}) = \mathbf{1.42961067\text{ bits/query}}$ (discrete $1/4096$-adjusted: $\delta_{J,\text{disc}} = \delta_J - 1/4096 = 0.62852480 \implies \mathbf{1.42866219\text{ bits/query}}$).
2. **Johnson List-Size Bound (Guruswami–Sudan / `[BCIKS20]` / `[BCHKS25]`)**:
   Any oracle $u : \mathcal{D} \to \mathbb{E}$ within Hamming distance $\delta_J$ of $\mathrm{RS}[\mathbb{E}, \mathcal{D}, K]$ has at most
   $$L \;\le\; \left\lceil \frac{1}{2 \eta \sqrt{\rho}} \right\rceil \;=\; \left\lceil \frac{10}{\rho} \right\rceil \;=\; \mathbf{80}$$
   distinct codewords in its $\delta_J$-ball.
3. **Mutual Correlated Agreement (MCA) Error (`[BCIKS20]` Theorem 4.1 / `[BCHKS25]` Theorem 4.6 over $|\mathbb{E}| = P^3 \approx 2^{192}$)**:
   For any domain size $n \le 2^{32}$ and proximity parameter $\delta_J = 1 - \sqrt{\rho} - \eta$ with $\eta = \frac{\sqrt{\rho}}{2m} = \frac{\sqrt{\rho}}{20}$ ($m = 10 \ge 3$), the algebraic list-decoding correlated-agreement error per binary folding step at RS domain size $n$ is bounded by:
   $$\varepsilon_{\text{MCA}}(n) \;\le\; \frac{(m + 1/2)^7}{3 \cdot \rho^{3/2}} \cdot \frac{n}{|\mathbb{E}|} \;=\; \frac{10.5^7}{3} \cdot \frac{n \cdot \rho^{-1.5}}{P^3} \;\approx\; 2^{26.66 - 192.00} \cdot n \;=\; 2^{-165.34} \cdot n$$
   (at $n = 2^{32}$: $\varepsilon_{\text{MCA}}(2^{32}) \approx \mathbf{2^{-133.34}}$). Counting the exact per-tree folding-step multiplicity for tree $t$ with initial codeword length $n_{0,t}$ and row-merge depth $\ell_{R,t}$ — namely $\ell_{R,t}$ binary Row-Merge folds at $n_{0,t}$, plus $1$ fold for $B_{0,t} + \lambda_{\text{init}}(w_{R,t}^T A_t)$ at $n_{0,t}$, plus $4$ binary folds per recursive $16\times$ Code-Switch round $r \ge 1$ at $n_{r,t} = n_{0,t} / 16^r$ (geometric sum $4 \sum_{r \ge 1} 16^{-r} \le \frac{4}{15}$) — gives per-tree MCA error $(\ell_{R,t} + 1 + \frac{4}{15}) \cdot \varepsilon_{\text{MCA}}(n_{0,t})$. Across all concrete `TINY`/`SMALL`/`1B`/`8B` geometries (`Tree 0` has $n_{0,0} \le 2^{27}$ with $\ell_{R,0} \le 25$, `Tree 1` has $n_{0,1} \le 2^{32}$ with $\ell_{R,1} \le 12$, and all remaining `Setup`/`Link`/online trees have $n_{0,t} \le 2^{29}$), summing over all 9 committed master trees (`Setup: 2, Link: 3, Online: 4`) yields exact summed algebraic MCA error:
   $$\varepsilon_{\text{MCA, total}} \;=\; \sum_{t=0}^{8} \Bigl(\ell_{R,t} + 1 + \frac{4}{15}\Bigr) \cdot \varepsilon_{\text{MCA}}(n_{0,t}) \;<\; \mathbf{2^{-129.4} \ll 2^{-128}}$$
   which combined with $\varepsilon_{\text{query,46}} \le 2^{-129.62}$ preserves **$\ge 128.4+$ bits** total concrete ROM soundness.
4. **1 Masked Out-Of-Domain (OOD) Sample Uniqueness Pinning (Per-Proof Ephemeral & Online Trees)**:
   Because $L \le 80 > 1$ codewords may reside in the $\delta_J$-ball of a committed interleaved matrix $A_t$, after absorbing the master-tree Merkle root (and `b0_root`), the verifier squeezes **1 random OOD point** $z_{\text{ood}, t} \leftarrow \mathbb{E} \setminus (\mathcal{D}_t \cup \{z_{\text{static}, t}\})$ (`Transcript::squeeze_ext`). The prover sends the masked OOD evaluation of the Pass-0 folded row polynomial $u_t^{(0)}(z_{\text{ood}, t}) = B_{0,t}(z_{\text{ood}, t}) + \lambda_{\text{init}} (\mathbf{w}_{R,t}^T A_t)(z_{\text{ood}, t})$ (`+24B` per tree) and folds $(z_{\text{ood}, t}, u_t^{(0)}(z_{\text{ood}, t}))$ as one additional linear claim inside `BAT-sigma` / Code-Switch.
   - **Pairwise List-Collision Bound**: Two distinct degree-$< K_{0,t}$ polynomials agree at a uniformly random $z_{\text{ood}, t} \in \mathbb{E} \setminus \mathcal{D}_t$ with probability $\le \frac{K_{0,t} - 1}{|\mathbb{E}| - n_{0,t}}$. By a union bound over all $\binom{L}{2} < L^2 / 2$ codeword pairs in the Johnson list ($L \le 80$, $K_{0,t} \le 2^{29}$):
     $$\varepsilon_{\text{OOD}}^{(t)} \;\le\; \frac{L^2 \cdot K_{0,t}}{2 (|\mathbb{E}| - n_{0,t})} \;\le\; \frac{6400 \cdot 2^{29}}{2 \cdot (P^3 - 2^{32})} \;\approx\; \mathbf{2^{-151.35} < 2^{-150}}$$
   - Across all 9 trees: $\varepsilon_{\text{OOD, total}} \le 9 \cdot 2^{-151.35} < 2^{-148.18}$.

### 3.1a Theorem 2b — Cross-Proof Static Commitment Binding via Commitment-Time Static OOD Anchor (`--regime=johnson`)

Because $\delta_J = 0.6288 > 0.5$, a bare Merkle root $R$ under `--regime=johnson` ($q_{\text{pcs}} = 75$) is NOT uniquely binding across separate proofs: a malicious prover could commit a split-brain Merkle tree placing model $M^{(1)}$ on half of $\mathcal{D}_0$ and a distinct model $M^{(2)} \neq M^{(1)}$ on the complementary half (or sharing $K-1$ vanishing columns for $|S_1| = |S_2| = \frac{9}{16}n_0$), opening $M^{(1)}$ in `Setup` and $M^{(2)}$ in `Link`/`Inference` at only $2^{90.26}$–$2^{103}$ work if only fresh per-proof OOD points were checked.

**Remediation (Commitment-Time Static OOD Anchor, `+24B` on `|\pi_infer|`, Keeping `q_pcs = 75` & `Q_rep = 6,899`)**:
1. **Commitment-Time Anchor Derivation (`PublicStaticCommitment`)**: For every reusable static tree (`C_{M,0}`, `C_{M,j}`) with `has_static_ood_anchor == true`, immediately after the Merkle root $R$ is computed, `derive_static_ood_point(layout, R)` deterministically squeezes $z_{\text{static}} \in \mathbb{F}_{P^3} \setminus \mathbb{F}_P$ from `Transcript("AZKP_STATIC_OOD_V2")` (after absorbing `layout` and `R`). `PublicStaticCommitment` publishes and binds into `commitment_digest()` and all transcripts the exact $m_{\text{rows}}$ anchored row evaluations:
   $$\text{static\_ood\_evals}[r] := A_0[r](z_{\text{static}}) \in \mathbb{F}_{P^3}, \qquad r \in [0, m_{\text{rows}})$$
2. **Pre-$\lambda_{\text{init}}$ Fiat–Shamir Ordering (Prevents $\lambda_{\text{init}}$ Cancellation)**:
   - In **Step 2** of every PCS opening on an anchored tree (`Setup`, `Link`, and `Inference`), immediately after committing `b0_root` and **strictly BEFORE absorbing `tau_init` and BEFORE squeezing $\lambda_{\text{init}}$**, the prover sends $b_{0,\text{static}} := B_{0,t}(z_{\text{static}}) \in \mathbb{F}_{P^3}$ (`TreeOpeningProof::b0_static_ood`, `+24B`) and absorbs it into the transcript.
   - In **Step 3** (after $\lambda_{\text{init}}$ is squeezed), both prover and verifier compute the verifier-pinned target
     $$y_{\text{static}} := \sum_{r=0}^{m_{\text{rows}}-1} w_{R,t}[r] \cdot \text{static\_ood\_evals}_t[r], \qquad u_{\text{req}} := b_{0,\text{static}} + \lambda_{\text{init}} \cdot y_{\text{static}}$$
     squeeze $\alpha_{\text{static}} \leftarrow \mathbb{E}^*$, and fold $(z_{\text{static}}, u_{\text{req}})$ into $(q_{\text{cur}}, v_{\text{cur}})$ before Code-Switch.
3. **Proof of $\ge 129.62$-Bit Cross-Proof Binding**:
   - **Step A (Unique Codeword Selection at Commitment Time)**: Fixing $R$ fixes the Johnson list $\mathcal{L}(R) = \{A^{(1)}, \dots, A^{(L)}\}$ ($L \le 80$) BEFORE the random oracle yields $z_{\text{static}} \in \mathbb{F}_{P^3} \setminus \mathbb{F}_P$ ($|\mathbb{F}_{P^3} \setminus \mathbb{F}_P| = P^3 - P$). Any two distinct matrices $A^{(a)} \neq A^{(b)} \in \mathcal{L}(R)$ differ in at least one degree-$< K_{\text{msg}}$ row, so by Schwartz–Zippel + union bound over $\binom{L}{2} < L^2 / 2$ pairs:
     $$\varepsilon_{\text{static-coll}} \;\le\; \frac{L^2 \cdot K_{\text{msg}}}{2(P^3 - P)} \;\le\; \frac{6400 \cdot 2^{29}}{2(P^3 - P)} \;\approx\; \mathbf{2^{-151.35}}$$
     Hence at most **one** codeword $A^* \in \mathcal{L}(R)$ satisfies $A^*(z_{\text{static}}) = \text{static\_ood\_evals}$ across ALL proofs referencing `PublicStaticCommitment`!
   - **Step B (Row-Merge Non-Cancellation)**: If a malicious prover attempts in any subsequent proof to open any other $A^{(2)} \in \mathcal{L}(R)$ with $A^{(2)} \neq A^*$, the difference vector $\boldsymbol{\delta} := A^{(2)}(z_{\text{static}}) - \text{static\_ood\_evals} \neq \mathbf{0}$ satisfies $\Delta := \langle w_{R,t}, \boldsymbol{\delta} \rangle = (w_{R,t}^T A^{(2)})(z_{\text{static}}) - y_{\text{static}} = 0$ with probability $\le \frac{\ell_R}{P^3} \le \frac{25}{P^3} < \mathbf{2^{-187.35}}$.
   - **Step C (Pre-$\lambda_{\text{init}}$ Non-Cancellation)**: Because both `b0_root` (fixing $\mathcal{L}(B_0)$ of size $\le L = 80$) AND $b_{0,\text{static}}$ are absorbed BEFORE $\lambda_{\text{init}} \leftarrow \mathbb{E}^*$ is squeezed, for every pair $(A^{(2)}, B_0^{(\ell)}) \in \mathcal{L}(R) \times \mathcal{L}(B_0)$ with $\Delta \neq 0$, the required identity $B_0^{(\ell)}(z_{\text{static}}) + \lambda_{\text{init}}(w_{R,t}^T A^{(2)})(z_{\text{static}}) = b_{0,\text{static}} + \lambda_{\text{init}} y_{\text{static}}$ determines at most **one** $\lambda_{\text{init}} \in \mathbb{E}^*$. By union bound over $L^2 \le 6400$ pairs:
     $$\varepsilon_{\lambda\text{-cancel}} \;\le\; \frac{L^2}{P^3 - 1} \;\le\; \frac{6400}{P^3 - 1} \;\approx\; \mathbf{2^{-179.35}}$$
   - **Step D (Code-Switch Folding & Proximity)**: Cheating $\alpha_{\text{static}}$ folding succeeds w.p. $\le \frac{1}{P^3 - 1} \approx 2^{-192}$, and opening any non-list polynomial outside the $\delta_J$-ball of $R$ or `b0_root` fails the 75 lifted queries + 28-bit PoW w.p. $\ge 1 - 2^{-129.62}$.
   - **Combined Algebraic Error for `--regime=johnson`**: $\varepsilon_{\text{alg}}^{\text{johnson}} = \varepsilon_{\text{IOP}} + \varepsilon_{\text{MCA, total}} + \varepsilon_{\text{OOD, total}} + \varepsilon_{\text{static-coll}} + \varepsilon_{\lambda\text{-cancel}} < 2^{-154} + 2^{-129.4} + 2^{-148.18} + 2^{-150.3} + 2^{-178.3} < \mathbf{2^{-129.4} \ll 2^{-128}}$ ($\ge 128.4+$ bits combined with $\varepsilon_{\text{query,46}} \le 2^{-129.62}$).

### 3.2 OOD-Free Unique-Decoding Regimes (`--regime=ca` & `--regime=d3`)

- **`--regime=ca`** (`[BCIKS20]` Theorems 1.2 & 1.6, $\delta = 7/16$, $L = 1$, `num_ood_samples = 0`): $\varepsilon_{\text{CA, fold}}^{(t)} \le \frac{32 \cdot 2^{32}}{P^3 - 1} < 2^{-154.9}$; 9-tree total $\varepsilon_{\text{fold}} < 2^{-151.8}$.
- **`--regime=d3`** (`[AHIV17]` Lemma 4.3 / `Ligerito`, $\delta = 7/24$, $L = 1$, `num_ood_samples = 0`): $\varepsilon_{\text{d3, fold}}^{(t)} < 2^{-154.9}$; 9-tree total $\varepsilon_{\text{fold}} < 2^{-151.8}$.

### 3.3 Zero-Bias Lifted Coset Queries & 46-Domain RS Table

By Maclaurin's inequality over $q$ distinct base coset indices $u_1, \dots, u_q \in [0, n_{\min})$ lifted via zero-bias `squeeze_u64` into $j_k^{(0)} = u_k + s_k n_{\min} \in [0, n_{0,t})$, every RS domain $n_d \ge 4096$ satisfies $\Pr[\text{all } q \text{ queries miss } S_d] \le (1 - \delta_{\text{disc}})^q$.

| Preset (`rate_inv = 8`, `needed = 134 - pow_bits`) | $\delta$ | $q_{\text{pcs}}$ (`h`, `ood`) | Blinding Slots / Opening | Discrete Query Bits ($n_{\min}=4096$, floored) | $+ w_{\text{pow}}$ | Single Online ($\le 20$ dom, $-4.32$b) | Joint 3-Proof ($\le 46$ dom, $-5.52$b) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--regime=johnson`** (`pow_bits = 28`) | `0.6288` | **`75`** (`h=6`, `ood=1`) | **`76`** (`1.68×` vs `ca`) | `107.14` bits | `135.14` bits | **`130.82 bits > 128`** | **`129.62 bits > 128`** (`129.70` cont.) |
| **`--regime=ca`** (`pow_bits = 28`) | `0.4375` | **`128`** (`h=7`, `ood=0`) | `128` | `106.16` bits | `134.16` bits | **`129.84 bits > 128`** | **`128.64 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 28`) | `0.2917` | **`214`** (`h=7`, `ood=0`) | `214` | `106.35` bits | `134.35` bits | **`130.03 bits > 128`** | **`128.83 bits > 128`** |
| **`--regime=johnson`** (`pow_bits = 24`) | `0.6288` | **`77`** (`h=6`, `ood=1`) | **`78`** | `110.00` bits | `134.00` bits | **`129.68 bits > 128`** | **`128.48 bits > 128`** |
| **`--regime=johnson`** (`pow_bits = 0`) | `0.6288` | **`94`** (`h=6`, `ood=1`) | **`95`** | `134.29` bits | `134.29` bits | **`129.97 bits > 128`** | **`128.77 bits > 128`** |
| **`--regime=ca`** (`pow_bits = 0`) | `0.4375` | **`162`** (`h=7`, `ood=0`) | `162` | `134.37` bits | `134.37` bits | **`130.04 bits > 128`** | **`128.84 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 0`) | `0.2917` | **`270`** (`h=8`, `ood=0`) | `270` | `134.19` bits | `134.19` bits | **`129.86 bits > 128`** | **`128.66 bits > 128`** |

---

## 4. Public-Shape `Jagged PCS` Soundness & Red-Line-1 Invariance (`II.3`)

In `ARCHZKP-PROD-V2`, heterogeneous-height public tables $\{f_t\}_{t=0}^{T_{\text{tbl}}-1}$ with exact public lengths $L_t \ge 1$ (not required to be powers of 2) are stacked contiguously into a single dense master-tree vector $D \in \mathbb{F}_P^{N_{\text{dense}}}$ ($N_{\text{dense}} = M_{\text{pow2}} \cdot k_{\text{data}} = 2^{\ell_{\text{dense}}}$) over intervals $[s_t, s_t + L_t)$ (`include/archzkp/common/jagged_layout.hpp`).

### 4.1 Theorem 3 — Public-Shape `Jagged PCS` Algebraic Soundness (`ePrint 2025/917`)

For a batch of $C$ multilinear evaluation claims $\{(t_c, \mathbf{r}_{t_c}, v_c)\}_{c=0}^{C-1}$ combined with verifier challenge $\gamma \leftarrow \mathbb{E}$:
$$\sum_{c=0}^{C-1} \gamma^c v_c \;=\; \sum_{x \in \{0, 1\}^{\ell_{\text{dense}}}} D[x] \cdot W_{\text{dense}}(x), \qquad W_{\text{dense}}(x) := \sum_{c=0}^{C-1} \gamma^c \,\widetilde{\mathrm{idx}}_{s_{t_c}, L_{t_c}}(x, \mathbf{r}_{t_c})$$
where $\mathrm{idx}_{s, L}(x, y) = \mathbf{1}[x = s + y \land y < L]$. Running a single degree-2 ZK Sum-Check over $x \in \{0, 1\}^{\ell_{\text{dense}}}$ reduces the entire batch to:
1. One dense master-tree tensor evaluation $\tilde{D}(\mathbf{r}_{\text{dense}}) = \mathrm{eq}(\mathbf{r}_{\text{row}})^T A_{\text{data}} \mathrm{eq}(\mathbf{r}_{\text{col}})$ proved inside `BAT-sigma`; and
2. Verifier-computed $\widetilde{W}_{\text{dense}}(\mathbf{r}_{\text{dense}}) = \sum_{c=0}^{C-1} \gamma^c \widetilde{\mathrm{idx}}_{s_{t_c}, L_{t_c}}(\mathbf{r}_{\text{dense}}, \mathbf{r}_{t_c})$, evaluated deterministically in $O(C \cdot \ell_{\text{dense}})$ `ExtField` ops (`< 0.05 ms` CPU) via the exact 4-state LSB-to-MSB carry/comparison multilinear DP `eval_jagged_interval_eq`.

**Soundness Error**:
- Claim batching ($\gamma \in \mathbb{E}$): $(C - 1)/P^3$ (already accounted in `BAT-sigma` when folded together, or at most $C/P^3$ standalone).
- Degree-2 $\ell_{\text{dense}}$-round Sum-Check over $x \in \{0, 1\}^{\ell_{\text{dense}}}$ (plus `PSC Y` degree-2 hiding check):
  $$\varepsilon_{\text{jagged}} \;\le\; \frac{2 \ell_{\text{dense}} + 2}{P^3}$$
  For all `1B`/`8B` geometries ($\ell_{\text{dense}} \le 36$, $N_{\text{dense}} \le 2^{36}$), $\varepsilon_{\text{jagged}} \le \frac{74}{P^3} < \mathbf{2^{-185.7}}$ (for standard $\ell_{\text{dense}} \le 32$: $\frac{66}{P^3} < 2^{-186.0}$), adding negligible algebraic error to $\varepsilon_{\text{IOP}}$.
- Exactness of `eval_jagged_interval_eq`: Each variable $r_{\text{dense}}[k]$ and $r_{\text{table}}[k]$ enters the 4-state DP linearly at step $k$ and nowhere else, and on every boolean pair $(x, y) \in \{0, 1\}^{\ell_{\text{dense}}} \times \{0, 1\}^{\ell_{\text{table}}}$ the DP transitions deterministically along the exact binary addition $s + y$ and unsigned comparison $y < L$, outputting $\mathbf{1}[x = s + y \land y < L]$. By uniqueness of multilinear extensions over $\mathbb{E}$, the evaluator is **exact** everywhere on $\mathbb{E}^{\ell_{\text{dense}}} \times \mathbb{E}^{\ell_{\text{table}}}$.

### 4.2 Red-Line-1 Architecture-Hiding Proof for Public-Shape Jagged Packing

Every interval length $L_t$ in `build_public_jagged_tree1_specs` and `build_public_jagged_static_vocab_specs` is a deterministic function **exclusively** of the public tuple `(TierConfig, TokenizerDims::V_tok, SessionDims::T, SessionDims::K_pad)`:
- Public vocabulary tables (`Z_logit_k`, `greedy_dg_l0`, `greedy_dg_l1`, static `E_tok`, `valid_vocab`, `is_eos`) use exact public `V_tok` (eliminating Qwen3's `151,669 -> 262,144` = `42.14%` vocab padding waste).
- Every architectural pool (`X`, `LinearPool`, `RMSNorm`, `RoPE`, `SwiGLU`, `AttentionPool`) retains its **full tier-capacity** public dimension (`S_cap`, `N_lin`, `B_norm`, `B_rope`, `B_swiglu`, `B_attn`) with **zero skipping of private `is_real == 0` drawers**.
- Consequently, any two distinct private models (e.g., `Llama-3.2-1B` vs `Qwen3-1.7B`) sharing `(tier_id, V_tok, T, K_pad)` produce **byte-for-byte identical** `JaggedPackPlan`s, `m_rows_packed`, `k_data`, `k_msg`, and wire proof sizes — preserving Red Line 1 with 0-bit architectural leakage.

---

## 5. Unified `T_u16` Range Folding & `LogUp*` Indexed Lookup Soundness (`II.4`)

### 5.1 Unified `T_u16` Range Table (`LU[10..12]` $\to$ Single `T_u16` Tree)

`ARCHZKP-PROD-V2` eliminates the separate `T_u12` (`LU[10]`, 4,096 rows) and `T_u8` (`LU[11]`, 256 rows) GKR trees and their multiplicity columns (`m_u12`, `m_u8`) by folding all `u8` and `u12` range queries directly into the unified 65,536-row `T_u16` lookup (`LU[12]`):
- **`u8` membership ($x \in [0, 255]$)**: Proven by checking **BOTH** $x \in T_{u16}$ **AND** $256 \cdot x \in T_{u16}$.
  - *Anti-Wrap Proof*: First, $x \in T_{u16}$ forces $x \in [0, 65535]$ over $\mathbb{Z}$. Hence $256 \cdot x \in [0, 16{,}776{,}960] \subset [0, P)$ **cannot wrap modulo $P$** (defeating modular-inverse attacks like $x = (P + c)/256 \bmod P$). Second, $256 \cdot x \in [0, 65535]$ over $\mathbb{Z}$ forces $x \le \lfloor 65535 / 256 \rfloor = 255$.
- **`u12` membership ($x \in [0, 4095]$)**: Proven by checking **BOTH** $x \in T_{u16}$ **AND** $16 \cdot x \in T_{u16}$.
  - *Anti-Wrap Proof*: First, $x \in T_{u16}$ forces $x \in [0, 65535]$ over $\mathbb{Z}$, so $16 \cdot x \le 1{,}048{,}560 \ll P$ cannot wrap modulo $P$. Second, $16 \cdot x \in [0, 65535]$ forces $x \le \lfloor 65535 / 16 \rfloor = 4095$.
- **Soundness Impact**: Eliminates 2 entire GKR table trees and 2 multiplicity columns while strictly preserving integer range soundness over $\mathbb{Z}$ (zero new algebraic error terms; completeness pole bound remains $\le (D_{\text{distinct}} + 1)/P^3 < 2^{-158}$).

### 5.2 Theorem 4 — `LogUp*` Pushforward Multiplicity Evaluation (`ePrint 2025/946`) for `LU[9]` (`lu_fn`)

For indexed unary function lookups `T_fn[0 .. N_fn - 1]` ($N_{\text{fn}} = 524{,}288 = 2^{19}$ across `SiLU`, `exp18`, `cos`, `sin`), V1 committed **both** `fn_idx` and `fn_val` columns in `Tree 1`. `ARCHZKP-PROD-V2` replaces the committed `fn_val` duplication with **`LogUp*`** (`ePrint 2025/946`):
- Let the query index column be $\mathrm{idx} : \{0, 1\}^{\ell_q} \to \{0, \dots, N_{\text{fn}} - 1\}$, and let a verifier evaluation claim ask for the multilinear evaluation $\widetilde{f_{\text{val}}}(\mathbf{r}_q) = \sum_{j \in \{0, 1\}^{\ell_q}} T_{\text{fn}}[\mathrm{idx}(j)] \cdot \mathrm{eq}(\mathbf{r}_q, j)$ at point $\mathbf{r}_q \in \mathbb{E}^{\ell_q}$.
- Define the **pushforward multiplicity vector** $M_{\mathbf{r}_q} : \{0, \dots, N_{\text{fn}} - 1\} \to \mathbb{E}$:
  $$M_{\mathbf{r}_q}[k] \;:=\; \sum_{j \in \{0, 1\}^{\ell_q} :\, \mathrm{idx}(j) = k} \mathrm{eq}(\mathbf{r}_q, j)$$
  Notice $M_{\mathbf{r}_q}$ has fixed public size $N_{\text{fn}} = 2^{19}$ (`12 MiB` total regardless of $T$!) and satisfies the exact identity:
  $$\widetilde{f_{\text{val}}}(\mathbf{r}_q) \;=\; \sum_{k=0}^{N_{\text{fn}}-1} M_{\mathbf{r}_q}[k] \cdot T_{\text{fn}}[k]$$
- Proving the pushforward relation via rational-function fractional equality at random challenge $\gamma \leftarrow \mathbb{E}$:
  $$\sum_{j \in \{0, 1\}^{\ell_q}} \frac{\mathrm{eq}(\mathbf{r}_q, j)}{\gamma - \mathrm{idx}(j)} \;=\; \sum_{k=0}^{N_{\text{fn}}-1} \frac{M_{\mathbf{r}_q}[k]}{\gamma - k}$$
  is verified by `LogUp-GKR` (query numerator $\mathrm{eq}(\mathbf{r}_q, j)$ on the left, pushforward multiplicity $M_{\mathbf{r}_q}[k]$ on the right) plus one $\ell_{\text{fn}} = 19$-round degree-2 Sum-Check for $\langle M_{\mathbf{r}_q}, T_{\text{fn}} \rangle = \widetilde{f_{\text{val}}}(\mathbf{r}_q)$.
- **Soundness Error**:
  - By partial-fraction uniqueness of rational functions in $\mathbb{E}(\gamma)$ over the distinct poles $\{0, \dots, N_{\text{fn}} - 1\} \subset \mathbb{F}_P$: if $\exists k$ with $M_{\mathbf{r}_q}[k] \neq \sum_{j : \mathrm{idx}(j) = k} \mathrm{eq}(\mathbf{r}_q, j)$ (or $\exists j$ with $\mathrm{idx}(j) \notin [0, N_{\text{fn}})$), the numerator polynomial of degree $\le N_q + N_{\text{fn}}$ is non-identically zero, so a random $\gamma \leftarrow \mathbb{E}$ hits a root with probability $\le \frac{N_q + N_{\text{fn}}}{P^3}$ (for $N_q \le 2^{35}$: $< 2^{-156}$).
  - Combining with the GKR layers and the 19-round degree-2 inner-product Sum-Check ($\frac{38}{P^3}$):
    $$\varepsilon_{\text{LogUp*}} \;\le\; \frac{N_q + N_{\text{fn}} + \sum_s (2\ell_s^2 + 6\ell_s) + 40}{P^3} \;<\; \mathbf{2^{-155}}$$
- **Eliminates**: 100% of committed `fn_val` columns (`~10%–15%` of `Tree 1` online cells at $T \ge 512$) with zero loss of soundness or Red-Line hiding (`M_{\mathbf{r}_q}` has fixed public size $2^{19}$ independent of private model architecture).

---

## 6. Complete Algebraic IOP Soundness Ledger over $\mathbb{E} = \mathbb{F}_{P^3}$ ($v^3 = 2$, $P^3 \approx 2^{192}$)

| Subprotocol / Step | Exact Algebraic Error Term | Worst-Case Bound (`8B`, $T \le 262{,}144$) |
| :--- | :--- | :---: |
| Setup Rule 1A `W[0, :, :] == 0` random MLE check | $2 \log_2 D / P^3$ | $14 / P^3 < 2^{-188}$ |
| Replica Link 44-table MLE equivalence | $\sum_{t=0}^{43} \log_2 L_t / P^3$ | $< 900 / P^3 < 2^{-182}$ |
| `BAT-sigma` linear claim batching ($\chi \in \mathbb{E}$, $C \le 10^5$) | $(C - 1) / P^3$ | $< 2^{-175}$ |
| Cross-tree Row-Merge & blinding scalar combinations ($\rho_{\text{merge}}, \lambda \in \mathbb{E}^*$) | $(2 T_{\text{trees}} + \sum_t R_t) / (P^3 - 1)$ | $\le 28 / (P^3 - 1) < 2^{-187}$ |
| Row-Merge & `16x` Code-Switch ZK Sum-Checks | $(\sum_t 2\ell_{R,t} + 8\sum_t R_t) / P^3$ | $\le 360 / P^3 < 2^{-183}$ |
| **`II.3` Public-Shape `Jagged PCS` Sum-Check** ($\ell_{\text{dense}} \le 36$) | $(2\ell_{\text{dense}} + 2) / P^3$ | $\le 74 / P^3 < 2^{-185.7}$ |
| Delayed-Extension Gruen `ZeroCheck` ($\ell \le 53$, $d \le 3$) | $(d\ell + d_Y + 1 + \ell) / P^3$ per call | $< 2^{-184}$ per call |
| ZK-Masked `LogUp-GKR` (Unified `T_u16`) + **`II.4` `LogUp*` (`lu_fn`)** | $(N_q + N_{\text{fn}} + \sum_s (2\ell_s^2 + 6\ell_s) + 10K + 52) / P^3$ | $< 2^{-155}$ |
| Single-Pass 1/2-Axis `AuthFold`, `ZK_SumBridge`, `SatRoundShift12` | $\ell_{\text{kept}} / P^3$, $(d_1\ell_1 + d_2\ell_2 + 8)/P^3$, $3/P^3$ | $< 2^{-183}$ each |
| **Subtotal A — Joint 3-Proof IOP Algebraic Error $\varepsilon_{\text{IOP}}$** | Sum of all Setup + Link + Online IOP terms | **`< 2^{-154}`** |
| **Subtotal B1 — PCS Folding Error (`ca` / `d3`)** | $9 \cdot 32 \cdot 2^{32} / (P^3 - 1)$ | **`< 2^{-151.8}`** |
| **Subtotal B2 — PCS `[BCIKS20]`/`[BCHKS25]` MCA + OOD + Static Anchor (`johnson`)** | $\sum_{t=0}^{8}(\ell_{R,t} + 1 + \frac{4}{15})\frac{10.5^7 \cdot n_{0,t} \cdot 8^{1.5}}{3 P^3} + 11 \cdot \frac{80^2 \cdot 2^{29}}{2(P^3 - P)} + 2 \cdot \frac{80^2}{P^3 - 1}$ (`Tree 0` $n_0 \le 2^{27}$, `Tree 1` $n_0 \le 2^{32}, \ell_R \le 12$) | **`< 2^{-129.4}`** |
| **Combined Algebraic Error $\varepsilon_{\text{alg}}$ (`ca`/`d3` vs `johnson`)** | $\varepsilon_{\text{IOP}} + \varepsilon_{\text{PCS}}$ | **`< 2^{-151.6}` (`ca`/`d3`) / `< 2^{-129.4}` (`johnson`) $\ll 2^{-128}$** |

*(Exact integer non-wrapping and anti-wrap proof for 6-column `SatRoundShift12` carries over verbatim from V1 via Unified `T_u16`: $y_{\text{lo}}, y_{\text{hi}}, 256 y_{\text{hi}}, r, 16r, d_0, d_1, d_2 \in T_{u16}$ enforce $y \in [-2^{23}, 2^{23}-1], r \in [0, 4095], d \in [0, 2^{48}-1]$ over $\mathbb{Z}$ with $|\text{acc} + 2048 - (4096(y + (1-2s)d) + r)| < 2^{61} \ll P$.)*

---

## 7. Computational Zero-Knowledge Proof (Including `II.1` Masked OOD Blinding Accounting)

Zero-knowledge in `ARCHZKP-PROD-V2` is proved in the same three computational hybrids (keyed `BLAKE3` PRF + 128-bit salted Merkle RO + Ideal-PRF Simulator), extended for `--regime=johnson`'s 1 masked OOD evaluation:

1. **Hybrid 0 $\to$ Hybrid 1 (Hedged Keyed-`BLAKE3` PRF Replacement)**:
   - Identical hedged seed derivation (`master`, `replica`, `online`, `online_tree`, `pcs_session`) using keyed `BLAKE3-256` / `BLAKE3-XOF` with `V2` domain tags (`AZKP_*_HEDGE_V2`). Replacing each distinct 256-bit keyed-PRF instance with an independent truly random function changes any PPT/ROM distinguisher's advantage by $\le \mathrm{Adv}_{\text{PRF}}(\mathcal{A}) + N_{\text{limbs}} \cdot 2^{-448}$.
2. **Hybrid 1 $\to$ Hybrid 2 (128-Bit Salted `BLAKE3` Merkle RO Hiding)**:
   - Unopened leaf preimage guessing across $N_{\text{trees}} \le 9$ trees is bounded by $\le N_{\text{trees}} \cdot Q_{\text{RO}} / 2^{128}$.
3. **Hybrid 2 $\to$ Simulator (Exact Rank-$(N + 3)$ $\mathbb{F}_P$-Vandermonde + Irreducible-Cubic Blinding Proof)**:
   - **Ephemeral Single-Opening Trees (`has_static_ood_anchor == false`, `B_tail = q_pcs + num_ood_samples`)**:
     - Each ephemeral tree (`Tree 1/2/3`, `Setup aux_tree`, `Link mask_tree`) is opened once. Its online OOD evaluation $u_t^{(0)}(z_{\text{ood}, t}) = B_{0,t}(z_{\text{ood}, t}) + \lambda_{\text{init}}(w_{R,t}^T A_t)(z_{\text{ood}, t})$ is one-time-padded by the fresh `ExtField` polynomial $B_{0,t}$ (degree $< K_{\text{msg}} \ge 4096$, which reveals at most $q_{\text{pcs}} + 2 \ll K_{\text{msg}}$ evaluations), while the $q_{\text{pcs}}$ base-field column queries are masked by $B_{\text{tail}} \ge q_{\text{pcs}} + 1 > q_{\text{pcs}}$ independent blinders.
   - **Reusable Static Trees (`has_static_ood_anchor == true`, `B_tail = max_openings * (q_pcs + 1) + 3`)**:
     - Across at most `max_openings` openings (enforced by atomic `ModelVault::consume_query_quota()`), an $\mathbb{F}_P$-row polynomial $A_0[r](X) = A_{\text{data}}[r](X) + X^{K_{\text{data}}} B_r(X)$ ($B_r \in \mathbb{F}_P[X]$, $\deg B_r < B_{\text{tail}}$) exposes at most $N \le \text{max\_openings} \cdot q_{\text{pcs}}$ distinct base-field evaluations $A_0[r](x_1), \dots, A_0[r](x_N) \in \mathbb{F}_P$ at $x_i \in \mathcal{D}_0 \subset \mathbb{F}_P^*$ **PLUS** $1$ commitment-time static OOD evaluation $A_0[r](z_{\text{static}}) \in \mathbb{F}_{P^3}$ at $z_{\text{static}} \in \mathbb{F}_{P^3} \setminus \mathbb{F}_P$ (which is $3$ $\mathbb{F}_P$-linear equations — $N + 3$ $\mathbb{F}_P$-linear equations in total!).
     - **Theorem (Exact Full Rank $N + 3$ over $\mathbb{F}_P$)**: Since $[\mathbb{F}_{P^3} : \mathbb{F}_P] = 3$ is prime and $z_{\text{static}} \notin \mathbb{F}_P$, the minimal polynomial $m_{z_{\text{static}}}(X) \in \mathbb{F}_P[X]$ has **exact degree $3$** and is **irreducible over $\mathbb{F}_P$**, hence strictly coprime to both $X^{K_{\text{data}}}$ and $\prod_{i=1}^N (X - x_i)$ for **every** choice of distinct $x_1, \dots, x_N \in \mathbb{F}_P^*$. By the Chinese Remainder Theorem over $\mathbb{F}_P[X]$, the $\mathbb{F}_P$-linear evaluation map
       $$B_r \;\longmapsto\; \Bigl(x_1^{K_{\text{data}}} B_r(x_1), \dots, x_N^{K_{\text{data}}} B_r(x_N),\; z_{\text{static}}^{K_{\text{data}}} B_r(z_{\text{static}})\Bigr) \;\in\; \mathbb{F}_P^N \times \mathbb{F}_{P^3} \cong \mathbb{F}_P^{N + 3}$$
       factors through the surjection $\mathbb{F}_P[X]_{< B_{\text{tail}}} \twoheadrightarrow \mathbb{F}_P[X] / \bigl(m_{z_{\text{static}}}(X) \prod_{i=1}^N (X - x_i)\bigr)$ and therefore has **exact full row rank $N + 3$ over $\mathbb{F}_P$** unconditionally whenever $B_{\text{tail}} \ge N + 3$!
     - Setting $B_{\text{tail}} = \text{max\_openings} \cdot (q_{\text{pcs}} + \text{num\_ood\_samples}) + 3 \cdot \text{num\_ood\_samples}$ satisfies $B_{\text{tail}} \ge N + 3$ for every `max_openings >= 1` (`1 -> 79 >= 78`, `2 -> 155 >= 153`, `4097 -> 311,375 >= 307,278`, `6900 -> 524,403 >= 517,503`), while keeping **`Q_rep = 6,899`** (`6900 * 76 + 3 = 524,403 <= 4097 * 128 = 524,416` — `1.68×` replica lifetime vs `ca`!).
     - Consequently, in the ideal-PRF hybrid, the joint distribution of `(static_ood_evals, all N opened base-field columns)` is **uniformly random and statistically independent** of all static model weights $A_{\text{data}}$, and every per-proof $b_{0,\text{static}} = B_{0,t}(z_{\text{static}})$ and $y_{\text{ood}, t} = B_{0,t}(z_{\text{ood}, t}) + \lambda_{\text{init}}(w_{R,t}^T A_t)(z_{\text{ood}, t})$ is independently one-time-padded by fresh $B_{0,t}$ (distinct $z_{\text{ood}, t} \neq z_{\text{static}}$ enforced deterministically).
   - **Periodic Mask Row (`K_zk - N_slots >= q_pcs + num_ood_samples`)**: Reserving $\ge q_{\text{pcs}} + \text{num\_ood\_samples}$ (`76` for `johnson`) unused top coefficients of $M_{\text{short}}(Y)$ keeps all opened periodic evaluations + OOD mask evaluation conditionally independent of the $N_{\text{slots}}$ scalar masks.
   - **Simulator Advantage**: In the ideal-PRF hybrid, the simulator samples `static_ood_evals`, every opened master cell, periodic mask cell, $b_{0,\text{static}}$, $y_{\text{ood}, t}$, blinding evaluation, and masked Sum-Check scalar uniformly from $\mathbb{F}_P$ / $\mathbb{E}$ (subject only to public verifier equations), yielding total distinguishing advantage $\le \mathrm{Adv}_{\text{PRF}}(\mathcal{A}) + N_{\text{trees}} \cdot Q_{\text{RO}} / 2^{128} + N_{\text{limbs}} \cdot 2^{-448}$.
