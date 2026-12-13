# `archzkp` 128-Bit Soundness & Zero-Knowledge Accounting

This document gives the exact non-interactive Random Oracle Model (ROM) soundness error ledger and information-theoretic zero-knowledge proof for both OOD-free unique-decoding presets in `archzkp`:
- **`--regime=ca`** *(default)*: `[BCIKS20]` unique-decoding Correlated Agreement ($\delta = \frac{1-\rho}{2} = \frac{7}{16}$, $q = 125$, $w_{\text{pow}} = 28$).
- **`--regime=d3`** *(zero-external-theorem)*: `[AHIV17]` / `Ligerito` elementary distance bound ($\delta = \frac{1-\rho}{3} = \frac{7}{24}$, $q = 208$, $w_{\text{pow}} = 28$).

---

## 1. Field & Code Parameters

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Base prime field $\mathbb{F}_P$ | $P = 2^{64} - 2^{32} + 1$ | 64-bit Goldilocks prime, $2^{32} \mid (P - 1)$ |
| Challenge extension field $\mathbb{E}$ | $\mathbb{F}_P[v]/(v^3 - 2)$ | $|\mathbb{E}| = P^3 \approx 2^{192.00} - 3 \cdot 2^{160}$ |
| Hash / Random Oracle $H$ | RFC 7693 BLAKE2b-256 / 512 | Collision resistance $128$ bits ($2^{-256}$ per pair), 512-bit mod $P$ squeezing bias $< 2^{-448}$ |
| Reed–Solomon rate $\rho$ | $\rho = 1 / 8$ (`rate_inv = 8`) | Unique-decoding radius $\delta_{\text{UD}} = (1-\rho)/2 = 7/16 = 0.4375$ |
| Max codeword length $n_{\text{code}}$ | $\le 2^{27}$ (`8B` tier) | Strictly within $2^{32}$ Goldilocks radix-2 subgroup |
| Fiat–Shamir PoW grinding | $w_{\text{pow}} = 28$ bits (or $24$) | 64-bit nonce bound to full transcript state before column sampling |

---

## 2. Exact PCS Proximity & Opening Soundness (`ca` vs. `d3`)

For any Joint Master Tree with $M$ rows ($M \le 2^{\ell_R}$, $\ell_R \le 12$), message width $K_0 = 2^{k_0} \le 2^{24}$, codeword length $n_0 = 8 K_0 \le 2^{27}$, optional periodic mask row of length $K_{\text{zk}} \le K_0$ ($n_{\text{zk}} = 8 K_{\text{zk}} \mid n_0$), and $R \le 3$ recursive $16\times$ `Fold + Code-Switch` rounds down to $K_R \le 4,096$ ($n_R = 8 K_R$):

### 2.1 Algebraic Folding / Proximity Error (Correlated Agreement)
At Pass 0, the $M$-row matrix $A$ is folded by the multilinear tensor vector $\mathbf{w}_R = \mathrm{eq}(r_0, \dots, r_{\ell_R - 1})$ (sampled via $\ell_R$ binary folds $(1 - r_b) A_0 + r_b A_1$) and combined with blinding polynomial $B_0$ via nonzero $\lambda_{\text{init}}$. At each recursive Code-Switch round $r \in \{0, \dots, R - 1\}$, the 16 stride-16 rows $U_0, \dots, U_{15}$ are folded via $\mathbf{w}_r = \mathrm{eq}(\gamma_{r,0}, \dots, \gamma_{r,3})$ (4 binary folds) and combined with blinding row $B^{(r)}$ via nonzero $\lambda_r$.

- **Under `--regime=ca` (`[BCIKS20]` Theorem 1.2 & 1.6, $\delta = \frac{1-\rho}{2} = \frac{7}{16}$)**:
  Each affine binary fold $(1 - z) u + z v$ or $b + \lambda u$ has correlated-agreement error $\le \frac{n_r}{|\mathbb{E}|}$ in the unique-decoding regime ($\delta < (1-\rho)/2$ strictly for $\delta = (1-\rho)/2 - \frac{1}{n_r}$; at $n_r \ge 2^{14}$ the discrete gap $1/n_r$ affects $-\log_2(1-\delta)$ by $< 10^{-4}$ bits). Summing over $\ell_R + 1$ folds at Pass 0, 1 fold for `m_blind`, and $5$ folds per recursive round across $R \le 3$ rounds:
  $$\varepsilon_{\text{CA, alg}} \le \frac{(\ell_R + 1) n_0 + n_{\text{zk}} + \sum_{r=0}^{R-1} 5 n_{r+1}}{|\mathbb{E}|} \le \frac{14 \cdot 2^{27}}{2^{192}} \approx 2^{-161.2}$$
- **Under `--regime=d3` (`[AHIV17]` / `Ligerito` elementary $d/3$ bound, $\delta = \frac{1-\rho}{3} = \frac{7}{24}$)**:
  Because every fold in our protocol is decomposed into **2-row affine combinations** (`(1 - z) a + z b` across $\ell_R$ bits, `B_0 + lambda * row`, and 4 binary bits + `B^(r) + lambda_r * row` per 16-way round), the elementary unique-decoding distance lemma (`[AHIV17]` Lemma 4.3 / `Ligerito` elementary bound: if any input row has relative Hamming distance $\ge \delta = (1-\rho)/3$ from $\mathrm{RS}[K, n]$, then a random affine line misses the $\delta$-ball except with probability $\le \frac{n}{|\mathbb{E}|}$ — relying on zero list-decoding or Johnson-bound theorems!) applies at every binary fold:
  $$\varepsilon_{\text{d3, alg}} \le \frac{(\ell_R + 1) n_0 + n_{\text{zk}} + \sum_{r=0}^{R-1} 5 n_{r+1}}{|\mathbb{E}|} \le 2^{-161.2}$$

### 2.2 Lifted Collision-Free Coset Query Error (Exact Maclaurin Bound)
Let $n_{\min} := \min(n_R, n_{\text{zk}})$ (or $n_R$ when no periodic mask row is attached). The verifier samples $q$ **distinct** base indices $u_1, \dots, u_q \in [0, n_{\min})$ without replacement, and independently lifts each $u_t$ to $j^{(0)}_t = u_t + s_t \cdot n_{\min} \in [0, n_0)$ using a rejection-free uniform $s_t \in [0, n_0 / n_{\min})$.

- At **every** domain $n_d \in \{n_{\text{zk}}, n_R, n_{R-1}, \dots, n_0\}$, the projections $j^{(d)}_t = j^{(0)}_t \bmod n_d$ are **strictly distinct** (0 collisions) and fall in $q$ distinct cosets modulo $n_{\min}$.
- **Theorem (Exact Query Bound via Maclaurin's Inequality)**: For any domain $n_d$ and any bad disagreement set $S_d \subseteq [0, n_d)$ with $|S_d| \ge \delta n_d$, let $p_u = |S_d \cap C_u| / (n_d / n_{\min}) \in [0, 1]$ be the bad density in coset $u \in [0, n_{\min})$, so $\frac{1}{n_{\min}} \sum_u (1 - p_u) \le 1 - \delta$. Because the $q$ cosets are chosen uniformly without replacement and the within-coset lifts are independent:
  $$\Pr[\text{all } q \text{ queries miss } S_d] = \frac{1}{\binom{n_{\min}}{q}} \sum_{0 \le u_1 < \dots < u_q < n_{\min}} \prod_{t=1}^{q} (1 - p_{u_t}) \;\le\; \left(\frac{1}{n_{\min}} \sum_{u=0}^{n_{\min}-1} (1 - p_u)\right)^q \;\le\; (1 - \delta)^q$$
- Union-bounding across all $R + 2 \le 5$ domains ($n_0, n_1, n_2, n_3, n_{\text{zk}}$) and combining with $w_{\text{pow}}$-bit Fiat–Shamir PoW grinding in the ROM (each adversary trial failing the $w_{\text{pow}}$-bit BLAKE2b prefix check is discarded before sampling columns):

| Preset (`rate_inv = 8`, `pow_bits = 28`) | $\delta$ | $-\log_2(1-\delta)$ | $q_{\text{pcs}}$ | Single-Domain Query Bits | $+ w_{\text{pow}}$ | Union Bound ($\le 5$ domains, $-2.32$b) | Effective Soundness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--regime=ca`** (`CA_D2`) | $7/16 = 0.43750$ | `0.830075` | **`125`** | `103.76` bits | `131.76` bits | `-2.32` bits | **`129.44 bits > 128`** |
| **`--regime=d3`** (`STRICT_D3`) | $7/24 = 0.29167$ | `0.497504` | **`208`** | `103.48` bits | `131.48` bits | `-2.32` bits | **`129.16 bits > 128`** |
| **`--regime=ca`** (`pow_bits = 24`) | $7/16$ | `0.830075` | **`129`** | `107.08` bits | `131.08` bits | `-2.32` bits | **`128.76 bits > 128`** |
| **`--regime=d3`** (`pow_bits = 24`) | $7/24$ | `0.497504` | **`216`** | `107.46` bits | `131.46` bits | `-2.32` bits | **`129.14 bits > 128`** |

For multi-tree proofs ($T = 2$: Static Master Tree without periodic mask + Online Master Tree with periodic mask, totaling $4 + 5 = 9$ domains, $-\log_2(9) = -3.17$ bits; or $T = 3$ Link proofs with $4 + 4 + 5 = 13$ domains, $-\log_2(13) = -3.70$ bits):
- At production default **`pow_bits = 28`**:
  - **`--regime=ca`** ($q = 125$, `131.76` raw bits): **`128.59 bits`** ($T = 2$, 9 domains) and **`128.06 bits`** ($T = 3$, 13 domains) — strictly **$> 128$ bits** across all multi-tree proofs!
  - **`--regime=d3`** ($q = 208$, `131.48` raw bits): **`128.31 bits`** ($T = 2$, 9 domains) and **`127.78 bits`** ($T = 3$ if all 3 trees had 3 Code-Switch rounds; note the Link mask carrier tree has $R = 0$ rounds, giving $4 + 4 + 2 = 10$ domains $\implies -\log_2(10) = -3.32$ bits $\implies$ **`128.16 bits > 128`**!).
- At reduced `pow_bits = 24`, `--regime=ca` ($q = 129$, `131.08` raw bits) clears `128.76` bits for 1 tree (`<= 5` domains) but drops to `127.91` bits across 9 domains ($T = 2$); therefore production multi-tree deployments MUST use **`pow_bits >= 25` (default `pow_bits = 28`)** for strict $> 128$-bit soundness across both `ca` and `d3`.

---

## 3. IOP & Gadget Soundness Ledger (All Algebraic Errors $\ll 2^{-155}$)

Every interactive IOP round draws challenges uniformly in $\mathbb{E}$ ($|\mathbb{E}| \approx 2^{192}$):

| Subprotocol | Soundness Error Term | Worst-Case Value (`8B`, $T = 2048$) |
| :--- | :--- | :---: |
| `BAT-sigma` linear claim batching ($\chi$, $C \le 10^5$ claims; all `LinearForm`s fully absorbed before $\chi$) | $(C - 1) / |\mathbb{E}|$ | $< 2^{-175}$ |
| Cross-tree Row-Merge combining ($\rho_{\text{merge}}$, $T \le 2$ trees) | $(T - 1) / |\mathbb{E}|$ | $< 2^{-191}$ |
| Row-Merge ZK Sum-Check ($T$ trees, $\ell_R \le 12$, degree 2) | $T \cdot (2 \ell_R + 1) / |\mathbb{E}|$ | $< 2^{-186}$ |
| Recursive Code-Switch 4-round Sum-Checks ($R \le 3$ rounds) | $R \cdot (2 \cdot 4) / |\mathbb{E}|$ | $< 2^{-187}$ |
| Delayed-Extension Gruen `ZeroCheck` ($\ell \le 27$, $d \le 3$, `PSC Y` $d_Y \le 3$; roots & `start_form_opt` absorbed pre-$\tau/\varepsilon$) | $(d \cdot \ell + d_Y + 1 + \ell) / |\mathbb{E}|$ | $< 2^{-185}$ per call |
| ZK-Masked `LogUp-GKR` (roots absorbed pre-$\alpha/\gamma$; pre-$\beta$-pinned degree-3 ZK nonzero gate $B_Q \cdot B_T \cdot \text{mask}[s_{rm}] = z_{\text{nz}} \neq 0$ closing adaptive zero-denominator bypass) | $\bigl(d_{\text{col}} + L_Q + L_T + \sum_s (2\ell_s^2 + 6\ell_s) + 10K + 12\bigr) / |\mathbb{E}|$ | $< 2^{-163}$ per lookup |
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
