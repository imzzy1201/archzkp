# `archzkp` 128-Bit ROM Soundness & Computational Zero-Knowledge Accounting

This document gives the concrete non-interactive Random Oracle Model (ROM) soundness theorem, 46-domain Reed–Solomon proximity ledger, algebraic $\mathbb{F}_{P^3}$ error ledger, and computational zero-knowledge hybrid proof for both OOD-free unique-decoding presets in `archzkp`:
- **`--regime=ca`** *(default)*: `[BCIKS20]` unique-decoding Correlated Agreement ($\delta = \frac{1-\rho}{2} = \frac{7}{16}$, $q = 128$, $h = 7$, $w_{\text{pow}} = 28$).
- **`--regime=d3`** *(zero-external-theorem)*: `[AHIV17]` / `Ligerito` elementary distance bound ($\delta = \frac{1-\rho}{3} = \frac{7}{24}$, $q = 214$, $h = 7$, $w_{\text{pow}} = 28$).

---

## 1. Field, Hash Domain Separation & Code Parameters

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Base prime field $\mathbb{F}_P$ | $P = 2^{64} - 2^{32} + 1$ | 64-bit Goldilocks prime, $2^{32} \mid (P - 1)$ |
| Challenge extension field $\mathbb{E}$ | $\mathbb{F}_P[v]/(v^3 - 2)$ | $|\mathbb{E}| = P^3 \approx 2^{192.00} - 3 \cdot 2^{160}$, $|\mathbb{E}^*| = P^3 - 1$ |
| Hash / Random Oracle $H$ | RFC 7693 BLAKE2b-256 / 512 | Collision error $\le Q_{\text{RO}}^2 / 2^{257}$; 512-bit mod $P$ bias $< 2^{-448}$; `squeeze_u64` coset lift exact `0` bias |
| Disjoint 1-byte unkeyed BLAKE2b prefixes | `0x00`, `0x01`, `0x02`, `0x03`, `0x41` | `0x00` Merkle leaf, `0x01` Merkle internal node, `0x02` `Transcript`, `0x03` 41B PoW work hash, `0x41` (`'A'`) ASCII object commitment header (`AZKP_PROD_CMDIG1`) |
| Reed–Solomon rate $\rho$ | $\rho = 1 / 8$ (`rate_inv = 8`) | Unique-decoding radius $\delta_{\text{UD}} = (1-\rho)/2 = 7/16 = 0.4375$ |
| Max message / codeword length | $K_{\text{msg}} \le 2^{29}$, $n_{\text{code}} = 8 K_{\text{msg}} \le 2^{32}$ | Strictly within the $2^{32}$ Goldilocks radix-2 subgroup across all tiers and $T \le 262{,}144$ |
| Column-query target budget | `needed_col_bits = max(134 - pow_bits, 16)` | 128-bit target + 6-bit union/discrete slack covering all $\le 46$ joint RS domains + $1/n_{\min}$ discrete gap |

---

## 2. Concrete Random Oracle Model (ROM) Security Theorem

Following the Fiat–Shamir + Proof-of-Work ROM methodology of `[BCS16]` / `EthSTARK` / `WHIR`, every PCS opening binds the complete pre-opening transcript (all Merkle roots, IOP round messages, folded base polynomials, and masked scalars) into `pow_seed = Transcript::derive_pow_seed("pcs/open_pow", w_pow)` (domain prefix `0x02`) and requires a 64-bit `pow_nonce` satisfying:
$$\mathrm{leading\_zero\_bits}\bigl(\mathrm{BLAKE2b\text{-}256}(\texttt{0x03} \;\|\; \text{pow\_seed}_{32\text{B}} \;\|\; \mathrm{LE64}(\text{pow\_nonce}))\bigr) \ge w_{\text{pow}}$$
(with canonical `pow_nonce == 0` enforced when $w_{\text{pow}} = 0$) before absorbing `(w_pow, pow_nonce)` and squeezing column indices.

**Theorem (Concrete Multi-Proof ROM Knowledge Soundness)**:
Consider the joint 3-proof verification chain (`verify_setup` + `verify_replica_link` + `verify_inference`) across all $\le 46$ Reed–Solomon domains (`Setup`: $6 + 5 = 11$, `Link`: $6 + 6 + 3 = 15$, `Online`: $6 + 6 + 5 + 3 = 20$) with minimum codeword size $n_{\min} \ge 4096$. Under `RegimeParams::make_production(reg, pow_bits)` across all 33 valid `pow_bits in [0..32]` (default `pow_bits = 28`: `q_ca = 128, h = 7` or `q_d3 = 214, h = 7`), for any adversary $\mathcal{A}$ making at most $Q_{\text{RO}}$ queries to the strictly domain-separated BLAKE2b random oracle (`0x00` leaf, `0x01` internal node, `0x02` transcript, `0x03` PoW, `0x41` commitment header):
$$\mathrm{Adv}_{\text{ROM}}(\mathcal{A}) \;\le\; Q_{\text{RO}} \cdot \bigl(2^{-128.382} + \varepsilon_{\text{alg}}\bigr) \;+\; \frac{Q_{\text{RO}}^2}{2^{257}} \;<\; Q_{\text{RO}} \cdot 2^{-128.38} \;+\; \frac{Q_{\text{RO}}^2}{2^{257}}$$
(and $\le Q_{\text{RO}} \cdot (2^{-128.645} + \varepsilon_{\text{alg}}) + Q_{\text{RO}}^2 / 2^{257} < Q_{\text{RO}} \cdot 2^{-128.64} + Q_{\text{RO}}^2 / 2^{257}$ for `ca`, resp. $\le Q_{\text{RO}} \cdot (2^{-128.834} + \varepsilon_{\text{alg}}) + Q_{\text{RO}}^2 / 2^{257} < Q_{\text{RO}} \cdot 2^{-128.83} + Q_{\text{RO}}^2 / 2^{257}$ for `d3` at default `pow_bits = 28`), where the combined algebraic error separates into IOP Schwartz–Zippel error $\varepsilon_{\text{IOP}} < 2^{-172}$ plus 9-tree PCS folding / correlated-agreement error $\varepsilon_{\text{fold}} < 2^{-151.8}$, giving $\varepsilon_{\text{alg}} = \varepsilon_{\text{IOP}} + \varepsilon_{\text{fold}} < 2^{-151.7} \ll 2^{-128}$ (more than $2^{23}\times$ below the $2^{-128}$ column/PoW budget). Rounding all guaranteed lower-bound security exponents downward:
1. Every forgery attempt across all 33 `pow_bits in [0..32]` incurs a **$\ge 128.38$-bit concrete computational work factor** (**$\ge 128.64$-bit** for `ca` and **$\ge 128.83$-bit** for `d3` at default `pow_bits = 28`).
2. Running with `--pow-bits 0` (`q_ca = 162, h = 7`; `q_d3 = 270, h = 8`) achieves pure **query-independent** $\le 2^{-128.66}$ ($2^{-128.84}$ for `ca`) 46-domain discrete column-opening error without PoW grinding.

---

## 3. Exact PCS Proximity, Lifted Coset Queries & 46-Domain RS Ledger

For any Joint Master Tree $t$ with $M_t$ rows ($M_t \le 2^{\ell_{R,t}}$, $\ell_{R,t} \le 25$), message width $K_{0,t} \le 2^{29}$, codeword length $n_{0,t} = 8 K_{0,t} \le 2^{32}$, optional periodic mask row of length $K_{\text{zk}} \le K_{0,t}$ ($n_{\text{zk}} = 8 K_{\text{zk}} \mid n_{0,t}$), and variable recursive $16\times$ `Fold + Code-Switch` schedule (`k_{r+1} = k_r / 16` while `k_r > 4096` and `k_r / 16 >= q_pcs + 2`: $R_t = 3$ rounds for standard geometries, up to $R_t = 5$ rounds at $K_{0,t} = 2^{29}$) terminating at base polynomial width $K_{R_t, t} \le 4096$ ($n_{R_t, t} = 8 K_{R_t, t} \ge 4096$):

### 3.1 Algebraic Folding / Proximity Error (Correlated Agreement)
At Pass 0, matrix $A_t$ is folded by $\mathbf{w}_{R,t} = \mathrm{eq}(r_0, \dots, r_{\ell_{R,t}-1})$ ($\ell_{R,t}$ binary folds) and combined with blinding polynomial $B_{0,t}$ via nonzero $\lambda_{\text{init}} \in \mathbb{E}^*$. At each recursive round $r \in \{0, \dots, R_t - 1\}$, the 16 stride-16 rows $U_0, \dots, U_{15}$ are folded via $\mathbf{w}_r = \mathrm{eq}(\gamma_{r,0}, \dots, \gamma_{r,3})$ (4 binary folds) and combined with blinding row $B^{(r)}$ via nonzero $\lambda_{t,r} \in \mathbb{E}^*$.

- **Under `--regime=ca` (`[BCIKS20]` Theorems 1.2 & 1.6, $\delta = \frac{1-\rho}{2} = \frac{7}{16}$, $\delta_{\text{disc}} = \frac{7}{16} - \frac{1}{n_r}$)**:
  Each binary fold $(1 - z) u + z v$ over $\mathbb{E}$ or nonzero scalar combination $b + \lambda u$ ($\lambda \in \mathbb{E}^*$) has unique-decoding correlated-agreement error $\le \frac{n_r}{P^3}$ (resp. $\le \frac{n_r}{P^3 - 1}$), giving per-tree folding + scalar combination allowance across up to $n_{\text{code}} = 2^{32}$:
  $$\varepsilon_{\text{CA, fold}}^{(t)} \le \frac{(\ell_{R,t} + 2) n_{0,t} + \sum_{r=0}^{R_t - 1} 5 n_{r+1, t}}{P^3 - 1} \le \frac{32 \cdot 2^{32}}{P^3 - 1} < 2^{-154.9}$$
- **Under `--regime=d3` (`[AHIV17]` Lemma 4.3 / `Ligerito` elementary $d/3$ bound, $\delta = \frac{1-\rho}{3} = \frac{7}{24}$, $\delta_{\text{disc}} = \frac{7}{24} - \frac{1}{n_r}$)**:
  Every fold is decomposed into 2-row affine combinations, so the elementary triangle-inequality distance bound (requiring zero list-decoding or Johnson-bound machinery) gives the same per-tree algebraic bound $\varepsilon_{\text{d3, fold}}^{(t)} \le \frac{32 \cdot 2^{32}}{P^3 - 1} < 2^{-154.9}$.
- **Joint Multi-Tree PCS Folding Total**: Conservatively summing the per-tree $n_0 = 2^{32}$ worst-case bound over all $9$ committed master trees across the full 3-proof chain (`Setup`: 2, `Link`: 3, `Online`: 4) yields $\varepsilon_{\text{fold}} \le \frac{9 \cdot 32 \cdot 2^{32}}{P^3 - 1} < 2^{-151.8}$.

### 3.2 Exact Zero-Bias Lifted Coset Query Bound (Maclaurin's Inequality)
Let $n_{\min} := \min(n_{R_t, t}, n_{\text{zk}})$ (or $n_{R_t, t}$ if no periodic mask row is attached). The verifier samples $q$ **distinct** base indices $u_1, \dots, u_q \in [0, n_{\min})$ without replacement via zero-bias rejection sampling (`squeeze_distinct_indices`), and independently lifts each $u_k$ to:
$$j^{(0)}_k = u_k + s_k \cdot n_{\min} \in [0, n_{0,t}), \qquad s_k = \texttt{tr.squeeze\_u64}(\text{label}_k) \mathbin{\&} \left(\frac{n_{0,t}}{n_{\min}} - 1\right)$$
Because $n_{0,t} / n_{\min}$ is an exact power of 2 and `squeeze_u64` extracts 64 uniform bits from a fresh domain-separated 256-bit BLAKE2b block (`0x02` prefix, `OP_SQUEEZE_U64`), every coset lift $s_k$ has **exact `0` modulo bias** with zero rejection loops.

At every domain $n_d \in \{n_{\text{zk}}, n_{R_t, t}, \dots, n_{0,t}\}$, the projections $j^{(d)}_k = j^{(0)}_k \bmod n_d$ fall in $q$ distinct cosets modulo $n_{\min}$. For any bad set $S_d \subseteq [0, n_d)$ of size $|S_d| \ge \delta_{\text{disc}} n_d$ ($p_u := |S_d \cap C_u| / (n_d / n_{\min})$, $\frac{1}{n_{\min}} \sum_u (1 - p_u) \le 1 - \delta_{\text{disc}}$), Maclaurin's inequality gives:
$$\Pr[\text{all } q \text{ lifted queries miss } S_d] = \frac{1}{\binom{n_{\min}}{q}} \sum_{0 \le u_1 < \dots < u_q < n_{\min}} \prod_{k=1}^{q} (1 - p_{u_k}) \;\le\; \left(\frac{1}{n_{\min}} \sum_{u=0}^{n_{\min}-1} (1 - p_u)\right)^q \;\le\; (1 - \delta_{\text{disc}})^q$$

### 3.3 Worst-Case Geometric RS Domain Count Ledger (`K_msg <= 2^29`, `T <= 262,144`)

Under the variable recursive code-switch schedule (`k_{r+1} = k_r / 16` while `k_r > 4096` and `k_r / 16 >= q_pcs + 2`: 3 rounds for standard geometries, up to 5 rounds at $K_{\text{msg}} = 2^{29}$), each tree contributes $1 + R_t$ RS domains plus $1_{n_{\text{zk}}}$ if a periodic mask row is attached:

| Proof Phase | Registered Master Trees | Worst-Case RS Domains (`1 + R_t` + `n_zk`) | Phase Max Domains |
| :--- | :--- | :--- | :---: |
| **Phase 1: `SetupProof`** | Tree 0 (Static Master, $K_0 \le 2^{29}$, $R_0 \le 5$) + Tree 1 (Setup Aux + Periodic Mask, $K_0 \le 2^{24}$, $R_1 \le 3$) | $6 \text{ (Tree 0)} + 5 \text{ (Tree 1: } 1 + 3 + 1_{n_{\text{zk}}}\text{)}$ | **$\le 11$** |
| **Phase 2: `ReplicaLinkProof`** | Tree 0 (Master $C_{M,0}$, $K_0 \le 2^{29}$, $R_0 \le 5$) + Tree 1 (Replica $C_{M,j}$, $K_0 \le 2^{29}$, $R_1 \le 5$) + Tree 2 (1-elem Link Mask Carrier + $n_{\text{zk}}$, $R_2 \le 1$) | $6 \text{ (Tree 0)} + 6 \text{ (Tree 1)} + 3 \text{ (Tree 2: } 1 + 1 + 1_{n_{\text{zk}}}\text{)}$ | **$\le 15$** |
| **Phase 3: `InferenceProof`** | Tree 0 (Replica Static, $R_0 \le 5$) + Tree 1 (Primary Online + Periodic Mask, $R_1 \le 4$) + Tree 2 (Round-1 Folded, $R_2 \le 4$) + Tree 3 (Round-2 Multiplicity, $R_3 \le 2$) | $6 + 6 + 5 + 3$ across $T \in [2, 262{,}144]$ | **$\le 20$** |
| **Joint 3-Proof Total** | Full chain `Setup + Link + Online` | $11 + 15 + 20 = 46$ RS domains ($\log_2 46 = 5.5236$ bits) | **$\le 46$** |

| Preset (`rate_inv = 8`, `needed_col_bits = 134 - pow_bits`) | $\delta$ | $q_{\text{pcs}}$ (`cap_depth` $h$) | Discrete Query Bits ($n_{\min}=4096$, floored) | $+ w_{\text{pow}}$ | Single Online ($\le 20$ dom, $-4.32$b) | Joint 3-Proof ($\le 46$ dom, $-5.52$b) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--regime=ca`** (`pow_bits = 28`) | $7/16$ | **`128`** (`h = 7`) | `106.16` bits | `134.16` bits | **`129.84 bits > 128`** | **`128.64 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 28`) | $7/24$ | **`214`** (`h = 7`) | `106.35` bits | `134.35` bits | **`130.03 bits > 128`** | **`128.83 bits > 128`** |
| **`--regime=ca`** (`pow_bits = 24`) | $7/16$ | **`133`** (`h = 7`) | `110.31` bits | `134.31` bits | **`129.99 bits > 128`** | **`128.79 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 24`) | $7/24$ | **`222`** (`h = 7`) | `110.33` bits | `134.33` bits | **`130.01 bits > 128`** | **`128.81 bits > 128`** |
| **`--regime=ca`** (`pow_bits = 0`) | $7/16$ | **`162`** (`h = 7`) | `134.37` bits | `134.37` bits | **`130.04 bits > 128`** | **`128.84 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 0`) | $7/24$ | **`270`** (`h = 8`) | `134.19` bits | `134.19` bits | **`129.86 bits > 128`** | **`128.66 bits > 128`** |

Across **all 33 valid `pow_bits in [0..32]`**, both `--regime=ca` (minimum `128.38` bits at `pow_bits = 7`) and `--regime=d3` (minimum `128.66` bits at `pow_bits = 0`) strictly exceed $128.00$ bits under the 46-domain discrete $1/4096$-adjusted union bound (with all lower-bound exponents rounded downward).

---

## 4. Complete Algebraic IOP Soundness Ledger over $\mathbb{E} = \mathbb{F}_{P^3}$ ($v^3 = 2$, $P^3 \approx 2^{192}$)

Every interactive IOP challenge is drawn from $\mathbb{E}$ ($|\mathbb{E}| = P^3 \approx 2^{192}$, nonzero challenges from $\mathbb{E}^*$ of size $P^3 - 1$):

| Subprotocol / Step | Exact Algebraic Error Term | Worst-Case Bound (`8B`, $T \le 262{,}144$) |
| :--- | :--- | :---: |
| Setup Rule 1A `W[0, :, :] == 0` random MLE check ($\boldsymbol{\alpha}_{wk}, \boldsymbol{\alpha}_{wc} \in \mathbb{E}^{\log_2 D}$) | $2 \log_2 D / P^3$ | $14 / P^3 < 2^{-188}$ |
| Replica Link 44-table MLE equivalence ($\mathbf{r}_t \in \mathbb{E}^{\log_2 L_t}$, $t \in [0..43]$) | $\sum_{t=0}^{43} \log_2 L_t / P^3$ | $< 900 / P^3 < 2^{-182}$ |
| `BAT-sigma` linear claim batching ($\chi \in \mathbb{E}$, $C \le 10^5$ claims absorbed pre-$\chi$) | $(C - 1) / P^3$ | $< 2^{-175}$ |
| Cross-tree Row-Merge combining ($\rho_{\text{merge}} \in \mathbb{E}^*$, $T_{\text{trees}} \le 4$) & $\varepsilon_{\text{row}, t} \in \mathbb{E}^*$ | $(2 T_{\text{trees}} - 1) / (P^3 - 1)$ | $7 / (P^3 - 1) < 2^{-189}$ |
| Multi-tree Pass-0 & recursive blinding scalar combinations ($\lambda_{\text{init}}, \lambda_{t,r} \in \mathbb{E}^*$) | $(1 + \sum_t R_t) / (P^3 - 1)$ | $\le 21 / (P^3 - 1) < 2^{-187}$ |
| Row-Merge ZK Sum-Check ($T_{\text{trees}} \le 4$, $\ell_{R,t} \le 25$, degree 2) | $\sum_t 2 \ell_{R,t} / P^3$ | $\le 200 / P^3 < 2^{-184}$ |
| Multi-tree recursive `16x` Code-Switch 4-round degree-2 Sum-Checks | $8 \sum_t R_t / P^3$ | $\le 160 / P^3 < 2^{-184}$ |
| Delayed-Extension Gruen `ZeroCheck` ($\ell \le 53$, $d \le 3$, `PSC Y` $d_Y \le 3$; max `ZC[18]` reaches $\ell = 53$ at `8B`, $T = 2^{18}$) | $(d \ell + d_Y + 1 + \ell) / P^3$ per call (`ZC[18]`: $\le 53 \cdot 4 / P^3$) | $< 2^{-184}$ per call |
| ZK-Masked `LogUp-GKR` (pre-$\beta$ degree-3 nonzero gate $B_Q B_T \text{mask}[s_{rm}] = z_{\text{nz}} \neq 0$; 9 dedicated $2^{46}$-row attention-triangle chunks contribute $9(2 \cdot 46^2 + 6 \cdot 46) = 40{,}572$) | $\bigl(d_{\text{col}} + L_Q + L_T + \sum_s (2\ell_s^2 + 6\ell_s) + 10K + 12\bigr) / P^3$ | $< 2^{-174}$ (attention-triangle batch) |
| Single-Pass 1/2-Axis `AuthFold` ($\boldsymbol{\tau}_{\text{kept}} \in \mathbb{E}^{\ell_{\text{kept}}}$) & `ZK_SumBridge` & `SatRoundShift12` ($\eta$) | $\ell_{\text{kept}} / P^3$, $(d_1\ell_1 + d_2\ell_2 + 8)/P^3$, $3/P^3$ | $< 2^{-183}$ each |
| **Subtotal A — Joint 3-Proof IOP Algebraic Soundness Error $\varepsilon_{\text{IOP}}$** | Sum of all Setup + Link + Online IOP Schwartz–Zippel terms | **`< 2^{-172}`** |
| **Subtotal B — Joint Multi-Tree PCS Folding / Proximity Error $\varepsilon_{\text{fold}}$** | $\sum_{t=1}^{9} \varepsilon_{\text{fold}}^{(t)} \le 9 \cdot 32 \cdot 2^{32} / (P^3 - 1)$ across all 9 trees | **`< 2^{-151.8}`** |
| **Combined Algebraic Error $\varepsilon_{\text{alg}} = \varepsilon_{\text{IOP}} + \varepsilon_{\text{fold}}$** | $\varepsilon_{\text{IOP}} + \varepsilon_{\text{fold}} < 2^{-172} + 2^{-151.8}$ (more than $2^{23}\times$ below $2^{-128}$ budget) | **`< 2^{-151.7} \ll 2^{-128}`** |

**`LogUp-GKR` Completeness (Denominator Pole & Zero-Mask Abort Bound)**:
For a lookup instance whose committed query and table columns take $D_{\text{distinct}}$ distinct packed values over $\mathbb{E}$, drawing $\gamma \leftarrow \mathbb{E}$ hits a denominator pole $\gamma - v = 0$ with probability $\le D_{\text{distinct}} / P^3$, and the random blinding scalar `mask[s_rm]` in the pre-$\beta$ root nonzero gate $B_Q B_T \text{mask}[s_{rm}] = z_{\text{nz}} \neq 0$ vanishes with probability $1 / P^3$. Total honest-prover completeness abort probability per `LogUp-GKR` instance is therefore at most:
$$\Pr[\text{LogUp-GKR abort}] \;\le\; \frac{D_{\text{distinct}} + 1}{P^3}$$
which is **$< 2^{-158}$** for all concrete model runs ($D_{\text{distinct}} \le 2^{33}$) and **$< 2^{-134}$** even at the generic $2^{57}$ row guard.

### 4.1 Exact Integer Non-Wrapping & Anti-Wrap Proof for 6-Column `SatRoundShift12`
For every index $x$:
1. **Strict Integer Range Enforcement (Eliminating Modular-Inverse Wrap Attacks)**:
   - Checking `y_lo in T_u16` enforces $y_{\text{lo}} \in [0, 65535]$.
   - Checking **BOTH** `y_hi in T_u16` **AND** `256 * y_hi in T_u16`: first `y_hi in T_u16` enforces $y_{\text{hi}} \in [0, 65535]$ over $\mathbb{Z}$, so $256 \cdot y_{\text{hi}} \le 16{,}776{,}960 \ll P$ **cannot wrap mod $P$** (blocking $y_{\text{hi}} = (P + 255)/256 \bmod P$); second `256 * y_hi in T_u16` forces $y_{\text{hi}} \in [0, 255]$.
   - Checking **BOTH** `r in T_u16` **AND** `16 * r in T_u16` strictly enforces $r \in [0, 4095]$ without mod-$P$ wrap.
   - Checking `d0, d1, d2 in T_u16` enforces $d = d_0 + 2^{16} d_1 + 2^{32} d_2 \in [0, 2^{48} - 1]$, so virtual $y = y_{\text{lo}} + 2^{16} y_{\text{hi}} - 2^{23} \in [-2^{23}, 2^{23} - 1]$.
2. **Exact Non-Wrapping Modulo $P$ & Unique Saturation**:
   - $C_1$: $s(1 - s) = 0 \implies s \in \{0, 1\}$. Since $|4096 \cdot (y + (1 - 2s) d) + r - 2048| < 2^{60.01}$ and $|\text{acc}| \le 2^{59}$, $|\text{acc} + 2048 - (4096(y + (1-2s)d) + r)| < 2^{61} \ll P$, so $C_2 \equiv 0 \pmod P$ holds **iff** $\text{acc} + 2048 = 4096(y + (1 - 2s)d) + r$ over $\mathbb{Z}$.
   - $C_3$: $(1 - s) d (2^{23} - 1 - y) = 0$ and $C_4$: $s d (y + 2^{23}) = 0$ have factors strictly in $[0, 2^{48}) \subset [0, P)$, uniquely fixing $y = \mathrm{clamp}_{[-2^{23}, 2^{23}-1]}(\lfloor (\text{acc} + 2048)/4096 \rfloor)$.

---

## 5. Computational Zero-Knowledge Proof (Keyed BLAKE2b PRF + Salted Merkle RO Model)

Because `archzkp` derives per-tree salts, row blinding tails, periodic scalar masks, and PCS blinding polynomials deterministically from compact 256-bit seeds via keyed RFC 7693 `BLAKE2b-256` / `BLAKE2b-512` and commits columns via salted `BLAKE2b-256` Merkle trees, zero-knowledge is **computational** (rather than unconditional information-theoretic from a 256-bit seed) and proved in three hybrids:

1. **Hybrid 0 $\to$ Hybrid 1 (Hedged Keyed-BLAKE2b PRF Replacement)**:
   - Every proving seed is hedged via keyed `BLAKE2b-256` against unique non-repeating state before any PRF evaluation:
     - `prove_setup` mixes fresh OS-CSPRNG entropy via `eff_master_seed = BLAKE2b-256_keyed(master_prf_seed, "AZKP_MASTER_SEED_HEDGE_V1" || os_entropy[32] || tokenizer_digest || LE64(master_max_openings))`, persisting `eff_master_seed` in the master `ModelVault` so two setup runs never share a static master root or row-blinding tail even if `master_prf_seed` is repeated across directories.
     - `prove_replica_link` reserves `master_link_idx = master_vault.consume_query_quota()` first and derives `eff_replica_seed = BLAKE2b-256_keyed(replica_seed, "AZKP_REPLICA_SEED_HEDGE_V1" || os_entropy[32] || master_prf_seed || master_root || LE64(master_link_idx) || LE64(max_queries))`, persisting `eff_replica_seed` in the replica `ModelVault` so two linked replicas never share a seed or root even if `replica_seed` is repeated.
     - `prove_inference` reserves `query_idx = vault.consume_query_quota()` first and derives `eff_online_prf_seed` and `eff_session_seed` via keyed `BLAKE2b-256` over `"AZKP_ONLINE_{PRF,SESS}_HEDGE_V1" || vault_prf_seed || replica_root || LE64(query_idx) || client_nonce || tr.state()`; Online Tree 2 (Round-1 Folded) and Tree 3 (Round-2 Multiplicity) sub-seeds are further derived from `eff_online_prf_seed` via keyed `BLAKE2b-256` with domain tag `"AZKP_ONLINE_TREE_KDF_V1"` so each online tree runs an independent keyed-PRF instance inside Hybrid 1.
     - `ProverPcsSession::finalize_and_prove` derives `hedged_session_seed = BLAKE2b-256_keyed(session_seed_, "AZKP_PCS_SESS_HEDGE_V1" || tr.state())` after Step 1's `RowMergeSumCheck` / `rho_merge` transcript updates, preventing two-time-pad reuse of $(B_{0,t}, B_1)$ across distinct statements even under identical caller seeds.
   - Replacing each distinct 256-bit hedged PRF instance with an independent truly random function changes any PPT/ROM distinguisher's output probability by at most $\mathrm{Adv}_{\text{PRF}}(\mathcal{A}) + N_{\text{limbs}} \cdot 2^{-448}$ (from 512-bit mod $P$ reduction).
2. **Hybrid 1 $\to$ Hybrid 2 (128-Bit Salted Merkle RO Hiding on Unopened Leaves)**:
   - Every Merkle leaf hashes `(tree_id, col_idx, salt_128)` with an independent 128-bit `Salt128` prior to column values. Because `(tree_id, col_idx)` is fixed in bytes `8..39` of the leaf preimage and standalone committed trees share `tree_id = 0` for their primary matrix (and `tree_id = 1, 2+r` for mask/recursive trees), each random oracle query can simultaneously test at most the $N_{\text{trees}}$ committed trees sharing `(tree_id, col_idx)` (e.g. $N_{\text{trees}} \le 9$ per 3-proof chain). By a union bound over those trees, unopened-leaf preimage guessing across all $Q_{\text{RO}}$ queries is bounded by $\le N_{\text{trees}} \cdot Q_{\text{RO}} / 2^{128}$.
3. **Hybrid 2 $\to$ Simulator (Exact Algebraic Independence in the Ideal-PRF Hybrid)**:
   - **Per-Row Blinding Tails (`B_tail >= max_openings * q_pcs`)**: Across at most `max_openings` openings (1 link + $Q_{\text{rep}}$ online queries on $C_{M,j}$, strictly enforced by interprocess-locked `ModelVault::consume_query_quota()` on POSIX `flock` and Windows `LockFileEx`, with $C_{M,0}$ sealed against online queries), at most $N \le B_{\text{tail}}$ distinct nonzero evaluation points $x_k \in \mathbb{F}_P^*$ are ever opened. The submatrix $\mathrm{diag}(x_k^{K_{\text{data}}}) \cdot \mathrm{Vandermonde}(x_1, \dots, x_N)$ has full rank $N$, so all opened master-tree cells are uniformly distributed and conditionally independent of $A_{\text{data}}$.
   - **Periodic Mask Row (`K_zk - N_slots >= q_pcs`)**: Reserving $\ge q_{\text{pcs}}$ unused top coefficients of $M_{\text{short}}(Y)$ makes the $q_{\text{pcs}}$ opened periodic cells conditionally independent of all $N_{\text{slots}}$ scalar masks `mask[0 .. N_slots - 1]`.
   - **ZK Sum-Checks & Pass-0 / Recursive Blinding**: Every Gruen/plain Sum-Check `U(X, Y)` + `PSC Y` map has an invertible triangular Jacobian over $\mathbb{F}_P$, every end value $\hat{v}_a = v_a + \beta \cdot \text{mask}[j_{E,a}]$ uses a fresh mask slot ($\beta \neq 0$), and fresh hedged $(B_{0,t}, B_1, B^{(r)})$ mask $u_t^{(0)} = B_{0,t} + \lambda_{\text{init}} (\mathbf{w}_{R,t}^T A_t)$, $m_{\text{blind}} = B_1 + \lambda_{\text{init}} M_{\text{short}}$, and recursive fold rows ($K_{\text{next}} > q_{\text{pcs}}$), making the entire transcript efficiently simulatable from public inputs alone with advantage $\le \mathrm{Adv}_{\text{PRF}}(\mathcal{A}) + N_{\text{trees}} \cdot Q_{\text{RO}} / 2^{128} + N_{\text{limbs}} \cdot 2^{-448}$.
