# `archzkp` 128-Bit Soundness & Zero-Knowledge Accounting

This document gives the exact non-interactive Random Oracle Model (ROM) soundness error ledger and information-theoretic zero-knowledge proof for both OOD-free unique-decoding presets in `archzkp`:
- **`--regime=ca`** *(default)*: `[BCIKS20]` unique-decoding Correlated Agreement ($\delta = \frac{1-\rho}{2} = \frac{7}{16}$, $q = 127$, $w_{\text{pow}} = 28$).
- **`--regime=d3`** *(zero-external-theorem)*: `[AHIV17]` / `Ligerito` elementary distance bound ($\delta = \frac{1-\rho}{3} = \frac{7}{24}$, $q = 212$, $w_{\text{pow}} = 28$).

---

## 1. Field & Code Parameters

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Base prime field $\mathbb{F}_P$ | $P = 2^{64} - 2^{32} + 1$ | 64-bit Goldilocks prime, $2^{32} \mid (P - 1)$ |
| Challenge extension field $\mathbb{E}$ | $\mathbb{F}_P[v]/(v^3 - 2)$ | $|\mathbb{E}| = P^3 \approx 2^{192.00} - 3 \cdot 2^{160}$ |
| Hash / Random Oracle $H$ | RFC 7693 BLAKE2b-256 / 512 | Collision resistance $128$ bits ($2^{-256}$ per pair), 512-bit mod $P$ squeezing bias $< 2^{-448}$ |
| Reed–Solomon rate $\rho$ | $\rho = 1 / 8$ (`rate_inv = 8`) | Unique-decoding radius $\delta_{\text{UD}} = (1-\rho)/2 = 7/16 = 0.4375$ |
| Max codeword length $n_{\text{code}}$ | $\le 2^{31}$ (`8B` tier up to $T = 262{,}144$) | Strictly within $2^{32}$ Goldilocks radix-2 subgroup |
| Fiat–Shamir PoW grinding | $w_{\text{pow}} = 28$ bits (or $24$) | 64-bit nonce bound to full transcript state before column sampling |

---

## 2. Exact PCS Proximity & Opening Soundness (`ca` vs. `d3`)

For any Joint Master Tree with $M$ rows ($M \le 2^{\ell_R}$, $\ell_R \le 25$), message width $K_0 = 2^{k_0} \le 2^{28}$, codeword length $n_0 = 8 K_0 \le 2^{31}$, optional periodic mask row of length $K_{\text{zk}} \le K_0$ ($n_{\text{zk}} = 8 K_{\text{zk}} \mid n_0$), and $R \le 4$ recursive $16\times$ `Fold + Code-Switch` rounds down to $K_R \le 4,096$ ($n_R = 8 K_R$):

### 2.1 Algebraic Folding / Proximity Error (Correlated Agreement)
At Pass 0, the $M$-row matrix $A$ is folded by the multilinear tensor vector $\mathbf{w}_R = \mathrm{eq}(r_0, \dots, r_{\ell_R - 1})$ (sampled via $\ell_R$ binary folds $(1 - r_b) A_0 + r_b A_1$) and combined with blinding polynomial $B_0$ via nonzero $\lambda_{\text{init}}$. At each recursive Code-Switch round $r \in \{0, \dots, R - 1\}$, the 16 stride-16 rows $U_0, \dots, U_{15}$ are folded via $\mathbf{w}_r = \mathrm{eq}(\gamma_{r,0}, \dots, \gamma_{r,3})$ (4 binary folds) and combined with blinding row $B^{(r)}$ via nonzero $\lambda_r$.

- **Under `--regime=ca` (`[BCIKS20]` Theorem 1.2 & 1.6, $\delta = \frac{1-\rho}{2} = \frac{7}{16}$)**:
  Each affine binary fold $(1 - z) u + z v$ or $b + \lambda u$ has correlated-agreement error $\le \frac{n_r}{|\mathbb{E}|}$ in the unique-decoding regime ($\delta_{\text{disc}} = (1-\rho)/2 - \frac{1}{n_r}$; even at the smallest possible base codeword $n_r = 4096$, the discrete gap loses at most $0.08$ bits across $q \le 161$ queries, which is explicitly absorbed inside the 5-bit union/discrete slack below). Summing over $\ell_R + 1$ folds at Pass 0, 1 fold for `m_blind`, and $5$ folds per recursive round across $R \le 4$ rounds:
  $$\varepsilon_{\text{CA, alg}} \le \frac{(\ell_R + 1) n_0 + n_0 + \sum_{r=0}^{R-1} 5 n_{r+1}}{|\mathbb{E}|} \le \frac{28 \cdot 2^{31}}{2^{192}} \approx 2^{-156.2}$$
- **Under `--regime=d3` (`[AHIV17]` / `Ligerito` elementary $d/3$ bound, $\delta = \frac{1-\rho}{3} = \frac{7}{24}$)**:
  Because every fold in our protocol is decomposed into **2-row affine combinations** (`(1 - z) a + z b` across $\ell_R$ bits, `B_0 + lambda * row`, and 4 binary bits + `B^(r) + lambda_r * row` per 16-way round), the elementary unique-decoding distance lemma (`[AHIV17]` Lemma 4.3 / `Ligerito` elementary bound: if any input row has relative Hamming distance $\ge \delta = (1-\rho)/3$ from $\mathrm{RS}[K, n]$, then a random affine line misses the $\delta$-ball except with probability $\le \frac{n}{|\mathbb{E}|}$ — relying on zero list-decoding or Johnson-bound theorems!) applies at every binary fold:
  $$\varepsilon_{\text{d3, alg}} \le \frac{(\ell_R + 1) n_0 + n_0 + \sum_{r=0}^{R-1} 5 n_{r+1}}{|\mathbb{E}|} \le 2^{-156.2}$$

### 2.2 Lifted Collision-Free Coset Query Error (Exact Maclaurin Bound)
Let $n_{\min} := \min(n_R, n_{\text{zk}})$ (or $n_R$ when no periodic mask row is attached). The verifier samples $q$ **distinct** base indices $u_1, \dots, u_q \in [0, n_{\min})$ without replacement, and independently lifts each $u_t$ to $j^{(0)}_t = u_t + s_t \cdot n_{\min} \in [0, n_0)$ using a rejection-free uniform $s_t \in [0, n_0 / n_{\min})$.

- At **every** domain $n_d \in \{n_{\text{zk}}, n_R, n_{R-1}, \dots, n_0\}$, the projections $j^{(d)}_t = j^{(0)}_t \bmod n_d$ are **strictly distinct** (0 collisions) and fall in $q$ distinct cosets modulo $n_{\min}$.
- **Theorem (Exact Query Bound via Maclaurin's Inequality)**: For any domain $n_d$ and any bad disagreement set $S_d \subseteq [0, n_d)$ with $|S_d| \ge \delta n_d$, let $p_u = |S_d \cap C_u| / (n_d / n_{\min}) \in [0, 1]$ be the bad density in coset $u \in [0, n_{\min})$, so $\frac{1}{n_{\min}} \sum_u (1 - p_u) \le 1 - \delta$. Because the $q$ cosets are chosen uniformly without replacement and the within-coset lifts are independent:
  $$\Pr[\text{all } q \text{ queries miss } S_d] = \frac{1}{\binom{n_{\min}}{q}} \sum_{0 \le u_1 < \dots < u_q < n_{\min}} \prod_{t=1}^{q} (1 - p_{u_t}) \;\le\; \left(\frac{1}{n_{\min}} \sum_{u=0}^{n_{\min}-1} (1 - p_u)\right)^q \;\le\; (1 - \delta)^q$$
- Union-bounding across all $R + 2 \le 5$ domains ($n_0, n_1, n_2, n_3, n_{\text{zk}}$) and combining with $w_{\text{pow}}$-bit Fiat–Shamir PoW grinding in the ROM (each adversary trial failing the $w_{\text{pow}}$-bit BLAKE2b prefix check is discarded before sampling columns):

| Preset (`rate_inv = 8`, 5-bit union + discrete slack) | $\delta$ | $-\log_2(1-\delta)$ | $q_{\text{pcs}}$ | Discrete Query Bits ($n_{\min}=4096$) | $+ w_{\text{pow}}$ | 1-Tree ($\le 5$ dom, $-2.32$b) | 4-Tree Online ($\le 18$ dom, $-4.17$b) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--regime=ca`** (`pow_bits = 28`) | $7/16 = 0.43750$ | `0.830075` | **`127`** | `105.34` bits | `133.34` bits | **`131.02 bits > 128`** | **`129.17 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 28`) | $7/24 = 0.29167$ | `0.497504` | **`212`** | `105.37` bits | `133.37` bits | **`131.04 bits > 128`** | **`129.20 bits > 128`** |
| **`--regime=ca`** (`pow_bits = 24`) | $7/16$ | `0.830075` | **`132`** | `109.49` bits | `133.49` bits | **`131.17 bits > 128`** | **`129.32 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 24`) | $7/24$ | `0.497504` | **`220`** | `109.34` bits | `133.34` bits | **`131.02 bits > 128`** | **`129.17 bits > 128`** |

For all multi-tree proofs in `archzkp` — 2-tree `SetupProof` ($\le 9$ RS domains, $-\log_2(9) = -3.17$ bits), 3-tree `ReplicaLinkProof` ($\le 10$ RS domains, $-\log_2(10) = -3.32$ bits), and 4-tree online `InferenceProof` (Tree 0 Static + Tree 1 Primary + Periodic Mask + Tree 2 Round-1 + Tree 3 Round-2 $\implies$ at most **18 RS domains** at default `max_openings`, **19 RS domains** for `max_openings <= 65,537`, and **20 RS domains** at the Goldilocks $2^{32}$ domain ceiling `max_openings = 3,454,132`, $-\log_2(20) = -4.32$ bits):
- Because `RegimeParams::make_production` budgets `needed_col_bits = 133 - pow_bits` (`5`-bit union slack covering up to $2^5 = 32$ RS domains plus the discrete $\delta_{\text{disc}} = \delta - 1/n_{\min}$ gap at $n_{\min} \ge 4096$), **BOTH `--regime=ca` AND `--regime=d3`** achieve **strictly $> 128.00$-bit total discrete + algebraic soundness across ALL 33 valid `pow_bits in [0..32]`** (`>= 128.6703` bits even at the extreme 20-domain $2^{32}$ ceiling `8B`, $T = K_{\text{pad}} = 262{,}144$, `pow_bits = 6`, and `>= 129.17` bits at default `pow_bits = 28`) across every tier (`TINY`, `SMALL`, `1B`, `8B`) and every context length $T \in [2, T_{\max}]$!

---

## 3. IOP & Gadget Soundness Ledger (All Algebraic Errors $\ll 2^{-142}$, $< 2^{-155}$ at $T = 2048$)

Every interactive IOP round draws challenges uniformly in $\mathbb{E}$ ($|\mathbb{E}| \approx 2^{192}$):

| Subprotocol | Soundness Error Term | Worst-Case Value (`8B`, $T = 2048$) |
| :--- | :--- | :---: |
| `BAT-sigma` linear claim batching ($\chi$, $C \le 10^5$ claims; all `LinearForm`s fully absorbed before $\chi$) | $(C - 1) / |\mathbb{E}|$ | $< 2^{-175}$ |
| Cross-tree Row-Merge combining ($\rho_{\text{merge}}$, $T \le 4$ trees) | $(T - 1) / |\mathbb{E}|$ | $< 2^{-190}$ |
| Row-Merge ZK Sum-Check ($T \le 4$ trees, $\ell_R \le 25$, degree 2) | $T \cdot (2 \ell_R + 1) / |\mathbb{E}|$ | $< 2^{-184}$ |
| Recursive Code-Switch 4-round Sum-Checks ($R \le 4$ rounds) | $R \cdot (2 \cdot 4) / |\mathbb{E}|$ | $< 2^{-187}$ |
| Delayed-Extension Gruen `ZeroCheck` ($\ell \le 53$, $d \le 3$, `PSC Y` $d_Y \le 3$; roots & `start_form_opt` absorbed pre-$\tau/\varepsilon$) | $(d \cdot \ell + d_Y + 1 + \ell) / |\mathbb{E}|$ | $< 2^{-184}$ per call |
| ZK-Masked `LogUp-GKR` (roots absorbed pre-$\alpha/\gamma$; pre-$\beta$-pinned degree-3 ZK nonzero gate $B_Q \cdot B_T \cdot \text{mask}[s_{rm}] = z_{\text{nz}} \neq 0$ closing adaptive zero-denominator bypass) | $\bigl(d_{\text{col}} + L_Q + L_T + \sum_s (2\ell_s^2 + 6\ell_s) + 10K + 12\bigr) / |\mathbb{E}|$ | $< 2^{-155}$ per lookup ($\approx 2^{-142.8}$ at $T = 262{,}144$, keeping end-to-end discrete soundness $\ge 129.00$ bits $\gg 128$ bits) |
| Single-Pass 1/2-Axis `AuthFold` ($\boldsymbol{\tau}_{\text{kept}} \in \mathbb{E}^{\ell_{\text{kept}}}$) | $\ell_{\text{kept}} / |\mathbb{E}|$ | $< 2^{-187}$ per fold |
| `ZK_SumBridge` (2 plain `SUM` Sum-Checks sharing hidden `S_br`) | $(d_1 \ell_1 + d_2 \ell_2 + d_{Y,1} + d_{Y,2} + 2) / |\mathbb{E}|$ | $< 2^{-184}$ per bridge |
| `SatRoundShift12` batching challenge $\eta$ (4 constraints) | $3 / |\mathbb{E}|$ | $< 2^{-190}$ |
| Merkle BLAKE2b-256 collision / binding ($Q_{\text{RO}}$ queries) | $Q_{\text{RO}}^2 / 2^{256}$ | $\le 2^{-128}$ for $Q_{\text{RO}} \le 2^{64}$ |

### 3.1 Exact Integer Non-Wrapping & Anti-Wrap Proof for 6-Column `SatRoundShift12`
For every index $x$:
1. **Strict Integer Range Enforcement (Eliminating Modular-Inverse Wrap Attacks)**:
   - Checking `y_lo in T_u16` enforces $y_{\text{lo}} \in [0, 65535]$.
   - Checking **BOTH** `y_hi in T_u16` **AND** `256 * y_hi in T_u16`:
     First, `y_hi in T_u16` enforces $y_{\text{hi}} \in [0, 65535]$ as an integer, so $256 \cdot y_{\text{hi}} \le 16{,}776{,}960 \ll P$ **cannot wrap mod $P$** (blocking the modular-inverse wrap attack $y_{\text{hi}} = (P + 255)/256$, which satisfies $256 \cdot y_{\text{hi}} \equiv 255 \pmod P$!). Second, `256 * y_hi in T_u16` forces $y_{\text{hi}} \le \lfloor 65535/256 \rfloor = 255 \implies y_{\text{hi}} \in [0, 255]$.
   - Similarly, checking **BOTH** `r in T_u16` **AND** `16 * r in T_u16` prevents modular-inverse wrap attacks on $r$ and strictly enforces $r \in [0, 4095]$.
   - Checking `d0, d1, d2 in T_u16` strictly enforces $d = d_0 + 2^{16} d_1 + 2^{32} d_2 \in [0, 2^{48} - 1]$.
   - Therefore virtual $y = y_{\text{lo}} + 2^{16} y_{\text{hi}} - 2^{23} \in [-2^{23}, 2^{23} - 1] = [\text{INT24\_MIN}, \text{INT24\_MAX}]$.
2. **Exact Non-Wrapping Modulo $P$**:
   - $C_1$: $s(1 - s) = 0 \implies s \in \{0, 1\} \implies (1 - 2s) \in \{-1, +1\}$.
   - $|4096 \cdot (y + (1 - 2s) d) + r - 2048| < 4096 \cdot (2^{48} + 2^{23}) + 2048 < 2^{60.01}$.
   - For all legal VM accumulators $|\text{acc}| \le 2^{59}$, $|\text{acc} - (4096(y + (1-2s)d) + r - 2048)| < 2^{61} \ll P = 2^{64} - 2^{32} + 1$.
   - Hence $C_2 \equiv 0 \pmod P$ holds **iff** $\text{acc} + 2048 = 4096 \cdot (y + (1 - 2s)d) + r$ over $\mathbb{Z}$, uniquely fixing $q = y + (1 - 2s)d = \lfloor(\text{acc} + 2048)/4096\rfloor$ and $r \in [0, 4095]$.
3. **Uniqueness of Saturation ($C_3, C_4$)**:
   - $C_3$: $(1 - s) d (2^{23} - 1 - y) = 0$ and $C_4$: $s d (y + 2^{23}) = 0$.
   - Since $0 \le d < 2^{48} < P$ and $0 \le 2^{23} - 1 - y, y + 2^{23} < 2^{24} < P$, neither factor wraps mod $P$:
     - If $q \in [-2^{23}, 2^{23} - 1]$, any $d > 0$ contradicts $q \in [-2^{23}, 2^{23} - 1]$, forcing $d = 0 \implies y = q$.
     - If $q > 2^{23} - 1$, $q - y > 0$ forces $s = 0, d > 0 \implies C_3$ forces $y = 2^{23} - 1$.
     - If $q < -2^{23}$, $q - y < 0$ forces $s = 1, d > 0 \implies C_4$ forces $y = -2^{23}$.

---

## 4. Information-Theoretic Zero-Knowledge Proof

1. **Per-Row Blinding Tails (`B_tail >= Q_max * q_pcs`)**:
   Each row $r$ of a Joint Master Tree has polynomial $P_r(X) = P_{r, \text{data}}(X) + X^{K_{\text{data}}} R_r(X)$ where $R_r$ has $B_{\text{tail}} \ge Q_{\max} \cdot q_{\text{pcs}}$ independent uniform PRF coefficients. Across at most $Q_{\max}$ online queries (strictly enforced by `ModelVault::consume_query_quota()` before proving, with sealed $C_{M,0}$ fixed at $Q_{\max} = 0$), an adversary observes at most $Q_{\max} \cdot q_{\text{pcs}}$ distinct evaluation points $x_t \in \mathbb{F}_P^*$. The evaluation submatrix $\mathrm{diag}(x_t^{K_{\text{data}}}) \cdot \mathrm{Vandermonde}(x_1, \dots, x_N)$ is **invertible** for every subset of size $N \le B_{\text{tail}}$, so all opened column cells are **100% uniformly random and independent of $A_{\text{data}}$**.
2. **Short-Code Periodic Mask Row (`K_zk - N_slots >= q_pcs`)**:
   Reserving the top $\ge q_{\text{pcs}}$ coefficients of $M_{\text{short}}(Y)$ strictly as unused blinding tail ensures the $q_{\text{pcs}}$ opened periodic evaluations $M_{\text{short}}(\eta^{j_t \bmod n_{\text{zk}}})$ are **100% independent** of all $N_{\text{slots}}$ scalar blinding masks `mask[0 .. N_slots - 1]`.
3. **Zero-Knowledge Sum-Check (`U(X, Y)` + `PSC Y`)**:
   - In every Gruen `POINTWISE` / `EQ_EVAL` and plain `SUM` Sum-Check (and every `LogUp-GKR` layer and root gate), the map from the $1 + \ell d + d_Y$ fresh mask slots of $U(X, Y)$ to the sent scalars `(hs, round_scalars, y_coeffs)` has an invertible upper-triangular Jacobian with determinant $\pm 1$ (monomial basis) or $\pm 2^{\ell}$ / $\pm 12^{\ell} \not\equiv 0 \pmod P$ (value basis with $h(1)$ omitted).
   - Each masked end value $\hat{v}_a = v_a + \beta \cdot \text{mask}[j_{E, a}]$ uses a fresh mask slot with $\beta \neq 0$, hiding $v_a$ perfectly.
4. **Pass-0 Blinding (`B_0, B_1`) & Recursive `Fold + Code-Switch`**:
   - Fresh uniform $B_{0, t} \in \mathbb{E}^{K_{\text{msg}, t}}$ and $B_1 \in \mathbb{E}^{K_{\text{zk}}}$ mask $u_t^{(0)} = B_{0, t} + \lambda_{\text{init}} (\mathbf{w}_{R, t}^T A_t)$ and $m_{\text{blind}} = B_1 + \lambda_{\text{init}} M_{\text{short}}$, with $\tau_{\text{init}} = \sum_t \langle B_{0, t}, q_t \rangle + \langle B_1, MC_{\text{final}} \rangle$ uniquely determined by $(u_t^{(0)}, m_{\text{blind}}, \lambda_{\text{init}}, TG_{\text{final}})$.
   - Consequently, even the full vectors $(u_t^{(0)}, m_{\text{blind}})$ are 100% simulatable without knowing $A_{\text{data}}$ or `mask[0..N_slots-1]`, and every recursive round additionally adds a fresh degree-$< K_{\text{next}}$ blinding row $B^{(r)}$ with $K_{\text{next}} > q_{\text{pcs}}$.
   - All unopened Merkle leaves are salted with 128-bit PRF salts (`Salt128`), ensuring statistical hiding in the ROM.
