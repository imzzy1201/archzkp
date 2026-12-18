# `archzkp` 128-Bit ROM Soundness & Computational Zero-Knowledge Accounting (`ARCHZKP-PROD-V3`)

This document gives the concrete non-interactive Random Oracle Model (ROM) soundness theorems, Coset-Folded Tail Blinding degree-progression ledger, layered Static (`1/8`) vs. Online (`1/4`) Reed–Solomon proximity tables, algebraic $\mathbb{F}_{P^3}$ error ledger, `Batch = B` aggregated proving (`AZKPBT03`) soundness/ZK proofs, and computational zero-knowledge hybrids for all three production presets in **`ARCHZKP-PROD-V3`**:
- **`--regime=johnson`** *(V3 list-decoding preset, $m = 8$, $\eta = \sqrt{\rho}/16$, default `pow_bits = 28`)*: `[BCHKS25]` Theorem 4.6 / `[BCIKS20]` Theorem 4.1 Johnson list-decoding proximity gap + 1 masked Out-Of-Domain (OOD) sample + commitment-time static OOD anchor on reusable trees (`Tree 0` and `T_bridge`):
  - **Static `Tree 0`** (`rate_inv = 8`, $\rho_{\max} \le 0.135$): $\delta_J = 1 - 1.0625\sqrt{0.135} \approx 0.609613$, $L \le 60$, `q_pcs = 79`, `cap_depth = 6`, `num_ood_samples = 1`, `80` blinding slots/opening + `3` static-anchor $\mathbb{F}_P$-rank slots (`Q_rep = 6,554` single-batch openings per replica, or $B \times 6{,}554$ requests under `Batch = B` with $B \le 256$!).
  - **Online `Tree 1, 2, 3`, `T_bridge` & `T_stage_b_mask`** (`online_rs_rate_inv = 4`, $\rho_{\max} \le \frac{4096 + 120}{16384} = 0.257324$): $\delta_J = 1 - 1.0625\sqrt{0.257324} \approx 0.461024$, $L \le 32$, `online_q_pcs = 119`, `online_cap_depth = 6`, `num_ood_samples = 1`.
- **`--regime=ca`** *(OOD-free unique decoding, `pow_bits = 28`)*: `[BCIKS20]` unique-decoding Correlated Agreement:
  - **Static `Tree 0`** ($\rho_{\max} \le 0.135$): $\delta = \frac{1 - \rho_{\max}}{2} = 0.432500$, `q_pcs = 130`, `cap_depth = 7`, `num_ood_samples = 0`.
  - **Online `Tree 1, 2, 3`, `T_bridge` & `T_stage_b_mask`** (exact fixed point at $k_{\min} = 4096$: $\rho_{\max} = \frac{4096 + 159}{16384} = 0.259705$): $\delta = 0.370148$, `online_q_pcs = 159`, `online_cap_depth = 7`, `num_ood_samples = 0`.
- **`--regime=d3`** *(OOD-free elementary bound, `pow_bits = 28`)*: `[AHIV17]` / `Ligerito` elementary distance bound:
  - **Static `Tree 0`** ($\rho_{\max} \le 0.135$): $\delta = \frac{1 - \rho_{\max}}{3} = 0.288333$, `q_pcs = 217`, `cap_depth = 7`, `num_ood_samples = 0`.
  - **Online `Tree 1, 2, 3`, `T_bridge` & `T_stage_b_mask`** (exact fixed point at $k_{\min} = 4096$: $\rho_{\max} = \frac{4096 + 262}{16384} = 0.265991$): $\delta = 0.244670$, `online_q_pcs = 262`, `online_cap_depth = 8`, `num_ood_samples = 0`.

---

## 1. Field, `BLAKE3-256` Hash Domain Separation & V3 Code Parameters

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Protocol version & transcript tags | `ARCHZKP-PROD-V3`, `AZKP_PROD_{SU2,LK2,IN2,CMDIG2}`, `AZKP_BATCH_{INFER,STAGE_A,STAGE_B}_V3`, `AZKP_STATIC_OOD_V2` | `PROTOCOL_VERSION="ARCHZKP-PROD-V3"` + `JointMatrixLayout::absorb_into` + `AZKPIN03`/`AZKPBT03` magic strictly block V2/V3 cross-version replay |
| Base prime field $\mathbb{F}_P$ | $P = 2^{64} - 2^{32} + 1$ | 64-bit Goldilocks prime, $2^{32} \mid (P - 1)$ |
| Challenge extension field $\mathbb{E}$ | $\mathbb{F}_P[v]/(v^3 - 2)$ | $|\mathbb{E}| = P^3 \approx 2^{192.00} - 3 \cdot 2^{160}$, $|\mathbb{E}^*| = P^3 - 1$ |
| Merkle & ROM Hash $H$ | **`BLAKE3-256` (32B) / `BLAKE3-XOF` (64B)** | Collision error $\le Q_{\text{RO}}^2 / 2^{257}$; preimage $\le Q_{\text{RO}} / 2^{256}$; 512-bit XOF mod $P$ bias $< 2^{-448}$; `squeeze_u64` exact `0` bias |
| Disjoint 1-byte unkeyed hash prefixes | `0x00`, `0x01`, `0x02`, `0x03`, `0x41` | `0x00` Merkle leaf (`AZKPLF2`/`AZKPAX2`), `0x01` Merkle internal node, `0x02` `Transcript`, `0x03` 41B PoW work hash, `0x41` (`'A'`) ASCII object commitment header (`AZKP_PROD_CMDIG2`) |
| Layered RS blowup factors | Static `Tree 0`: `rs_rate_inv = 8` ($\rho_{\max} \le 0.135$); Online `Tree 1..3`, `T_bridge` & `T_stage_b_mask`: `online_rs_rate_inv = 4` ($\rho_{\max} \le 0.257324$) | Coset-Folded Tail Blinding eliminates `+ b_tail` power-of-2 doubling (`k_msg == k_data` across all `TINY..8B` trees); `n_min >= 4096` enforced across all fold rounds |
| Max message / codeword length | Static $k_{\text{msg}} \le 2^{29}$ ($n_{\text{code}} = 8 k_{\text{msg}} \le 2^{32}$); Online $k_{\text{msg}} \le 2^{30}$ ($n_{\text{code}} = 4 k_{\text{msg}} \le 2^{32}$) | Strictly within the $2^{32}$ Goldilocks radix-2 subgroup across all tiers and $T \le 262{,}144$ |
| Column-query target budget | `needed_col_bits = max(134 - pow_bits, 16)` | 128-bit target + 6-bit union/discrete slack covering all $\le 46$ joint RS domains + $1/n_{\min}$ discrete gap |

### 1.1 `BLAKE3-256` Merkle & ROM Ledger

`ARCHZKP-PROD-V3` retains `BLAKE3-256` (32B digests, 64B XOF for bias-free mod-$P$ limb extraction, keyed `BLAKE3` PRF mode with 32-byte key):
1. **Strict Leaf vs. Internal Node Domain Separation**: Every Merkle leaf preimage begins with `0x00 || "AZKPLF2"` (joint master tree, binding `(tree_id, flags, m_rows, k_msg, n_code, col_idx, salt_128)`, while `b_tail`, `rate_inv`, and `has_static_ood_anchor` are bound into the transcript via `JointMatrixLayout::absorb_into`) or `0x00 || "AZKPAX2"` (auxiliary `B_0/B_1` or recursive code-switch tree), while every internal node hashes `0x01 || L (32B) || R (32B)`. No leaf preimage can collide with an internal node or with any `Transcript` (`0x02`), PoW (`0x03`), or commitment digest (`0x41`, `"AZKP_PROD_CMDIG2"`) call.
2. **ROM Collision & Preimage Bounds**: Over $Q_{\text{RO}}$ total random-oracle queries:
   - **Collision resistance**: $\varepsilon_{\text{coll}} \le \frac{Q_{\text{RO}}(Q_{\text{RO}} - 1)}{2 \cdot 2^{256}} \le \frac{Q_{\text{RO}}^2}{2^{257}}$ (128-bit birthday security).
   - **Second-preimage / target-preimage resistance**: $\varepsilon_{\text{pre}} \le \frac{Q_{\text{RO}}}{2^{256}}$.
   - **Salted unopened-leaf hiding (128-bit `Salt128`)**: $\varepsilon_{\text{salt}} \le \frac{N_{\text{trees}} \cdot Q_{\text{RO}}}{2^{128}}$ (`(tree_id, col_idx)` is fixed in the leaf header).
   - **512-bit XOF mod-$P$ statistical distance**: $\le 2^{-448}$ per limb.

---

## 2. Coset-Folded Tail Blinding (Eliminating `+ b_tail` Power-of-2 Doubling)

In `ARCHZKP-PROD-V2`, appending $b_{\text{tail}} \approx 76\text{--}116$ blinding elements to a power-of-2 row width $k_{\text{data}} = 2^k$ forced `k_msg = next_pow2(k_data + b_tail) = 2 * k_data`, doubling NTT and Merkle work across all four trees with `~50%` zero padding. `ARCHZKP-PROD-V3` eliminates this doubling via **Coset-Folded Tail Blinding**.

### 2.1 Unpadded Polynomial Commitment Structure & Coset-Shift Identity

For every committed tree $t$ with data row width $k_{\text{data}} = 2^{\ell_c}$, periodic mask width $k_{\text{zk}}$ (if present), and per-row blinding tail length $b_{\text{tail}} \ge 1$, define:
$$k_{\text{msg}} \;:=\; \max\bigl(k_{\text{data}},\; k_{\text{zk}},\; \mathrm{next\_pow2}(b_{\text{tail}})\bigr), \qquad L_0 \;:=\; k_{\text{msg}} + b_{\text{tail}}, \qquad n_0 \;:=\; \text{rate\_inv} \cdot k_{\text{msg}}$$
Across all `TINY..8B` production tiers, $b_{\text{tail}} \le k_{\text{data}}$ and $k_{\text{zk}} \le k_{\text{data}}$ hold unconditionally, so **`k_msg == k_data`** with zero power-of-2 doubling.

Each committed row $r \in [0, m_{\text{rows}})$ is the unpadded polynomial of strict degree $< L_0 = k_{\text{msg}} + b_{\text{tail}}$:
$$P_r(X) \;=\; A_r(X) \;+\; X^{k_{\text{msg}}} R_r(X), \qquad \deg(A_r) < k_{\text{msg}}, \quad \deg(R_r) < b_{\text{tail}} \le k_{\text{msg}}$$
where $A_r(X)$ encodes the untouched $k_{\text{data}}$-element data row (preserving all 24 `ZeroCheck`, 10 `LogUp-GKR`, `LogUp*`, and `Jagged` multilinear mappings verbatim) and $R_r(X)$ holds the $b_{\text{tail}}$ fresh blinding coefficients.

**Zero-Overhead Coset-Shift NTT Identity**:
Let $D_0 = \langle \omega_{n_0} \rangle$ be the radix-2 multiplicative subgroup of order $n_0 = \text{rate\_inv} \cdot k_{\text{msg}}$, partitioned into $\text{rate\_inv}$ cosets of $H = \langle \omega_{k_{\text{msg}}} \rangle$ ($|H| = k_{\text{msg}}$):
$$x_{\text{pos}} \;=\; \omega_{n_0}^{c + j \cdot \text{rate\_inv}} \;=\; \omega_{n_0}^c \cdot h_j, \qquad c \in [0, \text{rate\_inv}), \quad h_j \in H$$
Because $h_j^{k_{\text{msg}}} = 1$ for every $h_j \in H$, the tail power evaluates to a **coset-constant root of unity**:
$$x_{\text{pos}}^{k_{\text{msg}}} \;=\; \bigl(\omega_{n_0}^c\bigr)^{k_{\text{msg}}} \;=\; \omega_{\text{rate\_inv}}^c$$
Therefore, evaluating $P_r(X)$ on coset $c$ reduces to a single length-$k_{\text{msg}}$ NTT of the folded coefficient vector:
$$P_r\bigl(\omega_{n_0}^c h_j\bigr) \;=\; \mathrm{NTT}_{k_{\text{msg}}}\Bigl(\text{coef}[i] = a_{r,i} + \mathbf{1}[i < b_{\text{tail}}] \cdot \omega_{\text{rate\_inv}}^c \cdot r_{r,i}\Bigr)\bigl(\omega_{n_0}^c h_j\bigr)$$
eliminating the $2\times$ NTT and Merkle blowup while evaluating the **exact** degree-$< L_0$ polynomial $P_r(X)$ at every point of $D_0$.

### 2.2 Recursive 16-Way `CodeSwitch` Degree Progression & Worst-Case Effective Rate $\rho_{\max}$

In `BAT-sigma`, the Pass-0 blinding polynomial $B_{0,t}(X)$ is also sampled at exact length $L_0 = k_{\text{msg}} + b_{\text{tail}}$, so the row-merged polynomial $u^{(0)}(X) = B_{0,t}(X) + \lambda_{\text{init}} \sum_r w_{R,t}[r] P_r(X)$ has strict degree $< L_0$.

At recursive round $r \ge 0$ with folding factor $F = 16$, let $k_r = k_{\text{msg}} / 16^r$, $n_r = \text{rate\_inv} \cdot k_r$, and $L_r = k_r + b_r$. Decomposing $u^{(r)}(X) = \sum_{s=0}^{15} X^s U_s^{(r)}(X^{16})$ places coefficient $i = 16 q + s$ into $U_s^{(r)}[q]$, giving the exact recursive degree bound:
$$b_{r+1} \;=\; \left\lceil \frac{b_r}{16} \right\rceil, \qquad k_{r+1} \;=\; \frac{k_r}{16}, \qquad L_{r+1} \;=\; k_{r+1} + b_{r+1} \;=\; \frac{k_r}{16} + \left\lceil \frac{b_r}{16} \right\rceil$$
Every auxiliary round blinding polynomial $B^{(r)}(X)$ is likewise sampled of exact length $L_{r+1}$. The verifier's coset identity
$$u^{(r)}(x) \;=\; \sum_{s=0}^{15} x^s U_s^{(r)}(x^{16})$$
is an exact polynomial identity for **arbitrary** degree $L_r$, requiring zero modification.

At the base layer ($k_{\text{base}} \le 4096$, with every committed fold round enforcing $k_{r+1} \ge \max(q_t + 2, \lceil 4096 / \text{rate\_inv} \rceil)$ so $n_{r+1} \ge 4096$ unconditionally), the prover sends the exact $L_{\text{base}} = k_{\text{base}} + b_{\text{base}}$ coefficients of `base_poly` (after $\ge 2$ rounds of 16-way folding on online trees, $b_{\text{base}} = \lceil 120 / 256 \rceil = 1$, so `L_base = 4097` — only `+24 bytes` over V2's `4096`).

**Worst-Case Effective Reed–Solomon Rate $\rho_{\max}$**:
Because each round $r$ operates on code $\mathrm{RS}[\mathbb{E}, D_r, L_r]$ of blocklength $n_r = \text{rate\_inv} \cdot k_r \ge 4096$ and message dimension $L_r = k_r + b_r$, the exact effective rate at round $r$ is:
$$\rho_r \;=\; \frac{L_r}{n_r} \;=\; \frac{1}{\text{rate\_inv}} \left(1 + \frac{b_r}{k_r}\right), \qquad \rho_{\max} \;:=\; \max_{r \ge 0} \rho_r$$
Notice that $b_{r+1} / k_{r+1} = \lceil b_r / 16 \rceil / (k_r / 16) \ge b_r / k_r$, with equality when $16 \mid b_r$ and at most a $+1 / k_{\text{base}}$ rounding bump at the base layer:
1. **Static `Tree 0` (`rate_inv = 8`)**: Across all tiers `TINY..8B` with standard replica quotas ($b_{\text{tail}} \le 0.08 \, k_{\text{msg}}$, e.g. `8B` $k_{\text{data}} = 2^{23}$, $b_{\text{tail}} \le 524{,}416 \implies \rho_0 = 0.132813$ and $\rho_{\text{base}} = \frac{4096 + 257}{32768} = 0.132843$), the worst-case effective rate is strictly bounded by **$\rho_{\max,\text{static}} \le 0.135$** (enforced at layout construction time).
2. **Online `Tree 1, 2, 3`, `T_bridge` & `T_stage_b_mask` (`online_rs_rate_inv = 4`)**: With $k_{\text{base}} = 4096$ ($n_{\text{base}} = 16{,}384$) and single-opening online tail $b_{\text{tail}} \le 120$ (`online_q_pcs + 1` under `johnson` $m = 8$), even a 0-round base tree (`k_msg = 4096, b_tail = 120`) has effective rate at most:
   $$\rho_{\max,\text{online}} \;\le\; \frac{4096 + 120}{16384} \;=\; \mathbf{0.25732422}$$
   (For multi-round large online trees like `8B` `Tree 1`, $b_{\text{base}} = 1 \implies \rho_{\text{base}} = \frac{4097}{16384} = 0.250061 < 0.257324$. For `T_bridge`, $k_{\text{msg}} \ge \max(\mathrm{next\_pow2}(\max(B, 64)), \mathrm{next\_pow2}(b_{\text{tail}}))$ is scaled up by powers of 2 as needed so that $L_r / n_r$ satisfies discrete proximity soundness at `online_q_pcs` at every round.)

---

## 3. Concrete ROM Soundness Theorem & Layered Static (`1/8`) vs. Online (`1/4`) Tables

Every PCS opening binds the complete pre-opening transcript (Merkle roots, IOP round messages, OOD evaluations when `num_ood_samples == 1`, `base_poly[0..L_base-1]`, and masked scalars) into `pow_seed = Transcript::derive_pow_seed("pcs/open_pow", w_pow)` (domain prefix `0x02`) and requires a 64-bit `pow_nonce` satisfying:
$$\mathrm{leading\_zero\_bits}\bigl(\mathrm{BLAKE3\text{-}256}(\texttt{0x03} \;\|\; \text{pow\_seed}_{32\text{B}} \;\|\; \mathrm{LE64}(\text{pow\_nonce}))\bigr) \ge w_{\text{pow}}$$
(with canonical `pow_nonce == 0` when $w_{\text{pow}} = 0$) before absorbing `(w_pow, pow_nonce)` and squeezing per-tree lifted column indices.

### 3.1 Layered Proximity, List Size, MCA + 1-OOD Algebraic Soundness & Query Counts

For any tree with worst-case effective rate $\rho_{\max}$ and regime `reg`:
- **`--regime=johnson`** ($m = 8$): $\eta = \frac{\sqrt{\rho_{\max}}}{16}$ ($m = 8$), $\delta_J(\rho_{\max}) = 1 - \sqrt{\rho_{\max}} - \eta = 1 - 1.0625\sqrt{\rho_{\max}}$, Johnson list size bound $L \le \lceil 1 / (2 \eta \sqrt{\rho_{\max}}) \rceil = \lceil 8 / \rho_{\max} \rceil$, MCA error per binary fold at domain size $n$:
  $$\varepsilon_{\text{MCA}}(n, \rho_{\max}) \;\le\; \frac{8.5^7}{3 \cdot \rho_{\max}^{3/2}} \cdot \frac{n}{P^3}$$
  and 1-OOD pairwise list-collision bound at message length $L_0 \le \rho_{\max} n$:
  $$\varepsilon_{\text{OOD}}(n, \rho_{\max}) \;\le\; \frac{L^2 \cdot L_0}{2 (P^3 - n)}$$
  Notice that $\varepsilon_{\text{MCA}}(n, \rho_{\max})$ is **decreasing** in $\rho_{\max}$ ($\propto \rho_{\max}^{-3/2}$), so increasing the online rate from $1/8$ to $0.257324$ actually **improves** algebraic MCA + 1-OOD soundness, while tightening $m = 10 \to 8$ improves MCA headroom by $+2.13$ bits at only $+1/+2$ queries! At $\rho_{\max} = 0.257324$ ($L = 32$):
  - Single-fold MCA error: $\varepsilon_{\text{MCA}}(2^{32}, 0.257324) \le 2^{-137.04}$ ($137.04$ bits), and at $n = 2^{30}$: $\varepsilon_{\text{MCA}}(2^{30}, 0.257324) \le 2^{-139.04}$ ($139.04$ bits).
  - 1-OOD collision error ($L = 32$): $\varepsilon_{\text{OOD}}(2^{32}, 0.257324) \le 2^{-152.96}$ ($152.96$ bits).
  - Combined single-tree algebraic bound at $n_{\text{code}} = 2^{32}$: **$135.64$ bits** (static $\rho_{\max} = 0.135$) / **$137.04$ bits** (online $\rho_{\max} = 0.257324$). Summed across all 9 committed single-request trees with full row-merge + $B_0$ + recursive $16\times$ CodeSwitch folding multiplicity, $\varepsilon_{\text{alg}}^{\text{johnson}} < \mathbf{2^{-131.5}}$ (**$> 131.5$ bits**). Furthermore, for `Batch = B` with `MAX_BATCH_INFER_SIZE_JOHNSON = 256` through $n \le 2^{30}$, the full batch union bound $B \cdot N_{\text{folds}} \cdot \varepsilon_{\text{MCA}}(2^{30}, 0.257324) < \mathbf{2^{-128.2}} < 2^{-128.0}$!
- **`--regime=ca`**: $\delta_{\text{CA}}(\rho_{\max}) = \frac{1 - \rho_{\max}}{2}$, $L = 1$, `num_ood_samples = 0`.
- **`--regime=d3`**: $\delta_{\text{d3}}(\rho_{\max}) = \frac{1 - \rho_{\max}}{3}$, $L = 1$, `num_ood_samples = 0`.

With `needed_col_bits = max(134 - pow_bits, 16)` (`106` bits at default `pow_bits = 28`), `q_t = ceil(needed_col_bits / (-log2(1 - delta(rho_max))))` and `cap_t = floor(log2(q_t))`.

#### Table 3.1a — Static `Tree 0` (`rate_inv = 8`, $\rho_{\max} \le 0.135$)

| Regime & `pow_bits` | $\delta(\rho_{\max})$ | Bits / Col (cont. / disc. $n_{\min}=4096$) | $L$ (`ood`) | `q_pcs` (`cap_depth`) | Discrete Query Bits | $+ w_{\text{pow}}$ | 46-Domain ROM (`-5.52b`) | MCA + 1-OOD ($n=2^{32}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`johnson` ($m=8$, `pow_bits = 28`)** | `0.609613` | `1.357022` / `1.356120` | `60` (`1`) | **`79`** (`h = 6`) | `107.13 b` | `135.13 b` | **`129.61 b > 128`** | **`135.64 b`** |
| **`ca` (`pow_bits = 28`)** | `0.432500` | `0.817308` / `0.816687` | `1` (`0`) | **`130`** (`h = 7`) | `106.17 b` | `134.17 b` | **`128.65 b > 128`** | `> 151.8 b` |
| **`d3` (`pow_bits = 28`)** | `0.288333` | `0.490726` / `0.490232` | `1` (`0`) | **`217`** (`h = 7`) | `106.38 b` | `134.38 b` | **`128.86 b > 128`** | `> 151.8 b` |
| `johnson` ($m=8$, `pow_bits = 24`) | `0.609613` | `1.357022` / `1.356120` | `60` (`1`) | `82` (`h = 6`) | `111.20 b` | `135.20 b` | **`129.68 b > 128`** | `135.64 b` |
| `johnson` ($m=8$, `pow_bits = 0`) | `0.609613` | `1.357022` / `1.356120` | `60` (`1`) | `99` (`h = 6`) | `134.26 b` | `134.26 b` | **`128.73 b > 128`** | `135.64 b` |
| `ca` (`pow_bits = 0`) | `0.432500` | `0.817308` / `0.816687` | `1` (`0`) | `164` (`h = 7`) | `133.94 b` | `133.94 b` | **`128.41 b > 128`** | `> 151.8 b` |
| `d3` (`pow_bits = 0`) | `0.288333` | `0.490726` / `0.490232` | `1` (`0`) | `274` (`h = 8`) | `134.32 b` | `134.32 b` | **`128.80 b > 128`** | `> 151.8 b` |

#### Table 3.1b — Online `Tree 1, 2, 3`, `T_bridge` & `T_stage_b_mask` (`online_rs_rate_inv = 4`, exact fixed point $\rho_{\max}(q) = \frac{4096 + q + \text{ood}}{16384}$ at $k_{\min} = 4096$)

| Regime & `pow_bits` | $\delta(\rho_{\max})$ | Bits / Col (cont. / disc. $n_{\min}=4096$) | $L$ (`ood`) | `online_q_pcs` (`online_cap_depth`) | Discrete Query Bits | $+ w_{\text{pow}}$ | 46-Domain ROM (`-5.52b`) | MCA + 1-OOD ($n=2^{32}$ / $2^{30}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`johnson` ($m=8$, `pow_bits = 28`)** | `0.461024` | `0.891708` / `0.891054` | `32` (`1`) | **`119`** (`h = 6`) | `106.04 b` | `134.04 b` | **`128.51 b > 128`** | **`137.04 b` / `139.04 b`** |
| **`ca` (`pow_bits = 28`)** | `0.370148` | `0.666915` / `0.666355` | `1` (`0`) | **`159`** (`h = 7`) | `105.95 b` | `133.95 b` | **`128.43 b > 128`** | `> 151.8 b` |
| **`d3` (`pow_bits = 28`)** | `0.244670` | `0.404820` / `0.404354` | `1` (`0`) | **`262`** (`h = 8`) | `105.94 b` | `133.94 b` | **`128.42 b > 128`** | `> 151.8 b` |
| `johnson` ($m=8$, `pow_bits = 24`) | `0.460705` | `0.890853` / `0.890200` | `32` (`1`) | `124` (`h = 6`) | `110.38 b` | `134.38 b` | **`128.86 b > 128`** | `137.04 b` / `139.04 b` |
| `johnson` ($m=8$, `pow_bits = 0`) | `0.458919` | `0.886083` / `0.885433` | `31` (`1`) | `152` (`h = 7`) | `134.59 b` | `134.59 b` | **`129.06 b > 128`** | `137.05 b` / `139.05 b` |
| `ca` (`pow_bits = 0`) | `0.368835` | `0.663912` / `0.663354` | `1` (`0`) | `202` (`h = 7`) | `134.00 b` | `134.00 b` | **`128.47 b > 128`** | `> 151.8 b` |
| `d3` (`pow_bits = 0`) | `0.243205` | `0.402025` / `0.401560` | `1` (`0`) | `334` (`h = 8`) | `134.12 b` | `134.12 b` | **`128.60 b > 128`** | `> 151.8 b` |

### 3.2 Theorem 1 (Concrete Multi-Proof ROM Knowledge Soundness — Tri-Regime V3)

Across the joint 3-proof verification chain (`verify_setup` + `verify_replica_link` + `verify_inference`) with layered static (`1/8`) and online (`1/4`) trees and minimum codeword size $n_{\min} \ge 4096$ enforced across every committed fold round, for any adversary $\mathcal{A}$ making at most $Q_{\text{RO}}$ queries to the domain-separated `BLAKE3` random oracle:
$$\mathrm{Adv}_{\text{ROM}}(\mathcal{A}) \;\le\; Q_{\text{RO}} \cdot \bigl(\varepsilon_{\text{query,46}} + \varepsilon_{\text{alg}}\bigr) \;+\; \frac{Q_{\text{RO}}^2}{2^{257}}$$
At default `pow_bits = 28`:
1. **`--regime=johnson`** ($m = 8$): $\varepsilon_{\text{query,46}} \le \max(2^{-129.61}, 2^{-128.51}) = \mathbf{2^{-128.51}}$ and summed multi-tree algebraic MCA + 1-OOD + static-anchor + IOP error $\varepsilon_{\text{alg}}^{\text{johnson}} < \mathbf{2^{-131.5}}$, yielding combined concrete ROM soundness **$> 128.34\text{ bits} > 128\text{ bits}$**.
2. **`--regime=ca`**: $\varepsilon_{\text{query,46}} \le \max(2^{-128.65}, 2^{-128.43}) = \mathbf{2^{-128.43}}$ and $\varepsilon_{\text{alg}}^{\text{ca}} < 2^{-151.6}$ (**$\ge 128.4\text{ bits}$**).
3. **`--regime=d3`**: $\varepsilon_{\text{query,46}} \le \max(2^{-128.86}, 2^{-128.42}) = \mathbf{2^{-128.42}}$ and $\varepsilon_{\text{alg}}^{\text{d3}} < 2^{-151.6}$ (**$\ge 128.4\text{ bits}$**).

### 3.3 Commitment-Time Static OOD Anchor (`--regime=johnson`, Static `Tree 0` & Batch `T_bridge`)

Under `--regime=johnson`, the proximity radius $\delta_J(\rho)$ strictly exceeds the unique-decoding radius $\delta_{\text{UD}}(\rho) = (1 - \rho) / 2$ on **both** static `1/8`-rate trees ($\delta_J(0.135) = 0.6096 > 0.4325$, list size $L \le 60$) **and** online `1/4`-rate trees ($\delta_J(0.257324) = 0.4610 > 0.3713$, list size $L \le 32$). Therefore, **every tree opened more than once** under `--regime=johnson` MUST carry a commitment-time static OOD anchor (`has_static_ood_anchor = (regime.num_ood_samples > 0)`) at $z_{\text{static}} \in \mathbb{F}_{P^3} \setminus \mathbb{F}_P$ derived from `Transcript("AZKP_STATIC_OOD_V2")` after absorbing `(layout, root)`:
1. **Reusable Static `Tree 0` (`C_{M,0}`, `C_{M,j}`, `rate_inv = 8`, $L \le 60$)**: publishes `PublicStaticCommitment::static_ood_evals[r] = P_0[r](z_static)` for every row $r$.
   - Pre-$\lambda_{\text{init}}$ absorption of `b0_static_ood` prevents $\lambda_{\text{init}}$ cancellation with error $\le L^2 / (P^3 - 1) \le 60^2 / (P^3 - 1) < 2^{-180.1}$.
   - Commitment-time codeword uniqueness collision bound: $\varepsilon_{\text{static-coll}} \le \frac{L^2 \cdot L_0}{2(P^3 - P)} \le \frac{60^2 \cdot 2^{29.1}}{2(P^3 - P)} < 2^{-152.0}$.
   - Row-merge non-cancellation: $\le \ell_R / P^3 \le 25 / P^3 < 2^{-187.3}$.
2. **Reusable Batch Bridge Tree `T_bridge` (`AZKPBT03`, `rate_inv = 4`, $m_{\text{rows}} = 1$, $L \le 32$)**: Because `T_bridge` is opened $B + 1 \ge 2$ times across $B$ Stage-A PCS openings and $1$ Stage-B PCS opening, an unanchored `T_bridge` would allow a cheating prover to open two distinct codewords $c_1 \neq c_2$ from the Johnson ball in Stage A vs. Stage B (breaking soundness by $> 20$ bits). Under `--regime=johnson`, `T_bridge` sets `has_static_ood_anchor = true`, publishes `BatchInferenceProof::t_bridge_static_ood[0] = P_bridge(z_static)` (24B in the batch header, absorbed into `tr_hdr` BEFORE `batch_ctx` forks), and checks `b0_static_ood` (absorbed before $\lambda_{\text{init}}$) inside every Stage-A and Stage-B PCS opening!
   - Pre-$\lambda_{\text{init}}$ non-cancellation: $\le L^2 / (P^3 - 1) \le 32^2 / (P^3 - 1) < 2^{-182.0}$.
   - Commitment-time codeword uniqueness collision bound ($L_0 \le 2^{25}$): $\le \frac{L^2 \cdot L_0}{2(P^3 - P)} < 2^{-158.0}$.
   - Hence all $B + 1$ openings of `T_bridge` are uniquely pinned to the **exact same** RS codeword $P_{\text{bridge}}^*(X)$ inside the Johnson ball!
3. **Ephemeral Single-Opening Online Trees (`Tree 1..3`, `T_stage_b_mask`)**: Each tree is opened exactly **once**, so 1 fresh masked per-opening OOD sample (`ood = 1`, `has_static_ood_anchor = false`) uniquely fixes the opened codeword in that single session.

---

## 4. Direct `Batch = B` Aggregated Proving (`AZKPBT03`) Soundness & Zero-Knowledge

In `ARCHZKP-PROD-V3`, a batch of $B \ge 1$ inference requests targeting the same committed replica $C_{M,j}$ (potentially with heterogeneous `(prompt_len_b, response_len_b)` and independent `client_nonce_b`) is proved in a single self-contained `BatchInferenceProof` (`AZKPBT03`) using a **2-stage `T_bridge` protocol** that achieves $O(1)$ peak GPU VRAM and consumes only **1** `ModelVault` quota unit for all $B$ requests.

### 4.1 Protocol Structure

1. **Batch Initialization (`T_bridge` Commitment)**:
   The prover samples $B$ independent uniformly random bridge masks $M_{\text{bridge}}[0], \dots, M_{\text{bridge}}[B - 1] \leftarrow \mathbb{E}$ and commits them as a **1-row `ExtField` tree `T_bridge`** at `online_rs_rate_inv = 4` (`tree_id = 4`, `m_rows = 1`, `is_ext = true`, `has_static_ood_anchor = (num_ood_samples > 0)`):
   - Data width: $k_{\text{data}} = \max\bigl(64,\; \mathrm{next\_pow2}(B)\bigr)$.
   - Blinding tail length:
     $$b_{\text{tail,bridge}} \;=\; (B + 1) \cdot \bigl(q_{\text{pcs,online}} + \text{num\_ood\_samples}\bigr) \;+\; \mathbf{1}[\text{num\_ood\_samples} > 0] \cdot 3 \cdot \text{num\_ood\_samples}$$
   - Message width: $k_{\text{msg,bridge}} \ge \max\bigl(k_{\text{data}},\; \mathrm{next\_pow2}(b_{\text{tail,bridge}})\bigr)$, scaled up by powers of 2 as needed so proximity soundness holds at `online_q_pcs` across every round (with $n_{\min} \ge 4096$).
   - Root `t_bridge_root`, `t_bridge_static_ood` (24B iff `num_ood_samples > 0`), and `stage_b_mask_root` are absorbed into the master batch transcript (`"AZKP_BATCH_INFER_V3"`) **before** `batch_ctx` is squeezed and before any Stage-A request transcript (`"AZKP_BATCH_STAGE_A_V3"`) forks.
2. **Stage A (Per-Request Online Proving, $b = 0 \dots B - 1$)**:
   For each request $b$ sequentially (reusing the same GPU Arena):
   - Build `Tree 1^(b)`, `Tree 2^(b)`, `Tree 3^(b)` and run all 24 `ZeroCheck`, 10 `LogUp-GKR`, `LogUp*`, and `Jagged` reductions against a per-request transcript (`"AZKP_BATCH_STAGE_A_V3"`) seeded with `(batch_ctx, req_idx = b)`.
   - After absorbing all collected IOP `LinearForm`s, a non-zero Fiat–Shamir challenge $\beta_{\text{fold}}^{(b)} \leftarrow \mathbb{E}^*$ collapses them via univariate powers $(\beta_{\text{fold}}^{(b)})^m$ into a single linear equation separated by static (`Tree 0`) vs. online (`Tree 1..3`) contributions:
     $$C_{\text{const}}^{(b)} \;+\; S_{\text{online}}^{(b)} \;+\; S_0^{(b)} \;=\; 0$$
     where $S_0^{(b)} := \langle \mathbf{q}_0^{(b)}, A_0 \rangle$ is the scalar inner product of request $b$'s static-tree linear form with `Tree 0`.
   - The prover sends the bridge-masked scalar
     $$\text{shown}_0^{(b)} \;:=\; S_0^{(b)} + M_{\text{bridge}}[b] \;\in\; \mathbb{E}$$
     absorbs $\text{shown}_0^{(b)}$ into request $b$'s transcript, and immediately executes a Stage-A `BatSigmaPcsProof` on `(Tree 1^(b), Tree 2^(b), Tree 3^(b), T_bridge)` proving the exact online equation:
     $$C_{\text{const}}^{(b)} \;+\; S_{\text{online}}^{(b)} \;+\; \text{shown}_0^{(b)} \;-\; M_{\text{bridge}}[b] \;=\; 0$$
     (opening `T_bridge` at point $\mathbf{e}_b$, the $b$-th unit vector selecting $M_{\text{bridge}}[b]$, and verifying `T_bridge`'s static OOD anchor `t_bridge_static_ood` when `num_ood_samples > 0`).
   - Once Stage-A `BatSigmaPcsProof` for request $b$ is emitted, `Tree 1^(b)..3^(b)` are freed immediately ($O(1)$ VRAM/RAM independent of $B$).
3. **Stage B (Shared Single `Tree 0` Opening with `T_stage_b_mask`)**:
   - In addition to `Tree 0` (reusable static tree, `has_periodic_mask = false`) and `T_bridge` (`has_periodic_mask = false`), Stage B commits a tiny 1-element periodic-mask carrier tree **`T_stage_b_mask`** (`build_batch_stage_b_mask_layout(regime)`, `tree_id = 5`, `online_rs_rate_inv = 4`, `has_periodic_mask = true`) whose root `stage_b_mask_root` is recorded in the `AZKPBT03` header and absorbed into `tr_hdr` before `batch_ctx`.
   - Stage B initializes `Transcript("AZKP_BATCH_STAGE_B_V3")` with `batch_ctx` and absorbs all $B$ pairs $(\text{shown}_0^{(b)}, \text{end\_digest}^{(b)})$ (which bind all `Tree 1^(b)..3^(b)` roots, all IOP proofs, all $\text{shown}_0^{(b)}$, and all Stage-A PCS proofs post-`pow_nonce`).
   - Prover and verifier register `(Tree 0, T_bridge, T_stage_b_mask)` and submit all $B$ bridge equations $S_0^{(b)} + M_{\text{bridge}}[b] - \text{shown}_0^{(b)} = 0$ directly to `BatSigmaPcsSession`, which squeezes a single univariate batching challenge $\chi \leftarrow \mathbb{E}$ and folds them into the single aggregated linear claim:
     $$\sum_{b=0}^{B-1} \chi^b \cdot \Bigl(S_0^{(b)} + M_{\text{bridge}}[b] - \text{shown}_0^{(b)}\Bigr) \;=\; 0$$
     i.e. $\bigl\langle \sum_{b=0}^{B-1} \chi^b \mathbf{q}_0^{(b)},\; A_0 \bigr\rangle + \sum_{b=0}^{B-1} \chi^b M_{\text{bridge}}[b] = \sum_{b=0}^{B-1} \chi^b \text{shown}_0^{(b)}$.
   - Prover runs **1** `BatSigmaPcsProof` on `(Tree 0, T_bridge, T_stage_b_mask)` (deducting only `1` opening from `ModelVault`!). Because `T_stage_b_mask` supplies a fresh periodic mask bank to the Stage-B `BatSigmaPcsSession`, `Tree 0`'s Row-Merge SumCheck (`hs` + round polynomials) and its partial tree sum `row_sum_shown` are masked by independent periodic mask slots, guaranteeing **0-bit ZK leakage across all $B \ge 1$** (even at $B = 1$!).

### 4.2 Theorem 2 (`AZKPBT03` Batch Aggregation Soundness)

Suppose all $B$ Stage-A proofs and the 1 Stage-B proof verify, and the PCS openings extract unique committed polynomials $(A_0^*, M_{\text{bridge}}^*, \{A_{1..3}^{(b)*}\}_{b=0}^{B-1})$ consistent with `replica_cm`, `t_bridge_root`, and (under `JOHNSON_OOD`) `t_bridge_static_ood` (up to the PCS + static-anchor soundness error). Define for each $b \in [0, B)$ the residual error:
$$\Delta_b \;:=\; S_0^{(b)*} + M_{\text{bridge}}^*[b] - \text{shown}_0^{(b)} \;\in\; \mathbb{E}$$
1. **Causality (Pre-Challenge Commitment)**: Because `t_bridge_root`, `t_bridge_static_ood`, `replica_cm`, all $B$ Stage-A transcripts (fixing $\mathbf{q}_0^{(b)}$ and $\text{shown}_0^{(b)}$), and all Stage-A PCS proofs are absorbed **before** Stage B's `BatSigmaPcsSession` squeezes $\chi \leftarrow \mathbb{E}$, the vector $(\Delta_0, \dots, \Delta_{B-1}) \in \mathbb{E}^B$ is completely fixed prior to the random oracle outputting $\chi$.
2. **Schwartz–Zippel Univariate Batch Binding**: If $\exists b^* \in [0, B)$ such that $\Delta_{b^*} \neq 0$, then $f(\chi) = \sum_{b=0}^{B-1} \chi^b \Delta_b$ is a non-zero univariate polynomial of degree $\le B - 1$ over $\mathbb{E}$, so:
   $$\Pr_{\chi \leftarrow \mathbb{E}}\!\left[\sum_{b=0}^{B-1} \chi^b \Delta_b = 0\right] \;\le\; \frac{B - 1}{|\mathbb{E}|} \;=\; \frac{B - 1}{P^3} \;\le\; \begin{cases} 255 / P^3 < \mathbf{2^{-184.0}} & (B \le 256, \text{128-bit \texttt{johnson}}) \\ 65535 / P^3 < \mathbf{2^{-176.0}} & (B \le 65{,}536, \text{\texttt{ca}/\texttt{d3}}) \end{cases}$$
3. **Exact Cancellation to Per-Request Equations**: Whenever $\Delta_b = 0$ for all $b \in [0, B)$, adding Stage A's verified identity $C_{\text{const}}^{(b)} + S_{\text{online}}^{(b)*} + \text{shown}_0^{(b)} - M_{\text{bridge}}^*[b] = 0$ to $\Delta_b = S_0^{(b)*} + M_{\text{bridge}}^*[b] - \text{shown}_0^{(b)} = 0$ yields exact cancellation of both $\text{shown}_0^{(b)}$ and $M_{\text{bridge}}^*[b]$:
   $$C_{\text{const}}^{(b)} + S_{\text{online}}^{(b)*} + S_0^{(b)*} \;=\; 0 \qquad \forall b \in [0, B)$$
4. **Multi-Request Union Bound (`MAX_BATCH_INFER_SIZE_JOHNSON = 256` vs. `MAX_BATCH_INFER_SIZE = 65536`)**:
   - The Stage-B univariate folding error $(B - 1) / P^3 \le 2^{-176}$ is strictly negligible.
   - Each Stage-A proof and the Stage-B proof runs its own independent PoW + lifted-query challenge bound to its own transcript, so any cheating prover attempting to forge *any* single request $b$ must break that request's full $\ge 128$-bit ROM soundness.
   - Under `CA_D2` and `STRICT_D3`, the per-request algebraic IOP + PCS error is $< 2^{-151.6}$, so the union bound across $B \le \texttt{MAX\_BATCH\_INFER\_SIZE} = 65{,}536$ remains $B \cdot 2^{-151.6} \le 2^{-135.6} \ll 2^{-128}$.
   - Under 128-bit production `JOHNSON_OOD` ($m = 8$, $\eta = \sqrt{\rho}/16$), the implementation enforces $B \le \texttt{MAX\_BATCH\_INFER\_SIZE\_JOHNSON} = 256$ in `prove_inference_batch`, `verify_inference_batch`, `BatchInferenceProof::deserialize`, `compute_symbolic_batch_inference_bytes`, and `build_batch_bridge_layout`. Through $n \le 2^{30}$ ($\varepsilon_{\text{MCA}}(2^{30}, 0.257324) \le 2^{-139.04}$), the full batch MCA union bound $B \cdot N_{\text{folds}} \cdot \varepsilon_{\text{MCA}} < 2^{-128.2}$ plus 1-OOD and static-anchor bounds strictly clears **$> 128.0$-bit soundness**!

### 4.3 Theorem 3 (`AZKPBT03` Zero-Knowledge: `0-Bit` Leakage of $S_0^{(b)}$ & Full-Rank `T_bridge` Sufficiency)

We prove that the `T_bridge` mechanism leaks **0 bits** of information about the private static-weight inner products $S_0^{(b)}$ (and hence 0 bits about model weights or private architecture):
1. **Information-Theoretic Hiding of $S_0^{(b)}$**: For every $b \in [0, B)$, $M_{\text{bridge}}[b]$ is sampled uniformly and independently from $\mathbb{E}$ via the keyed `BLAKE3` PRF (replaced by an ideal random oracle in Hybrid 1). Because $\text{shown}_0^{(b)} = S_0^{(b)} + M_{\text{bridge}}[b]$, the distribution of $\text{shown}_0^{(b)}$ conditioned on $(S_0^{(0)}, \dots, S_0^{(B-1)})$ is **uniform on $\mathbb{E}$ and statistically independent of $S_0^{(b)}$** — provided the PCS openings and commitment-time static OOD anchor of `T_bridge` reveal no additional linear constraint on $M_{\text{bridge}}[0..B-1]$ beyond the public verifier equations.
2. **Full-Rank Vandermonde Sufficiency of `T_bridge` Across $B + 1$ Openings + Static OOD Anchor**:
   The single `ExtField` row polynomial of `T_bridge` is:
   $$P_{\text{bridge}}(X) \;=\; A_{\text{bridge}}(X) \;+\; X^{k_{\text{msg,bridge}}} R_{\text{bridge}}(X), \qquad \deg(R_{\text{bridge}}) < b_{\text{tail,bridge}}$$
   Across the entire batch protocol, `T_bridge` is opened exactly **$B + 1$ times** ($B$ Stage-A online openings + $1$ Stage-B shared opening) plus at most $1$ commitment-time static OOD anchor `t_bridge_static_ood[0] = P_bridge(z_static)` at $z_{\text{static}} \in \mathbb{F}_{P^3} \setminus \mathbb{F}_P$ (when `num_ood_samples > 0`). Each opening $j \in [0, B]$ reveals at most $q_{\text{pcs,online}}$ domain evaluations $P_{\text{bridge}}(x_{j,i}) \in \mathbb{E}$ at $x_{j,i} \in D_{\text{bridge}} \subset \mathbb{F}_P^*$ (while per-opening `ood_evals` is independently one-time-padded by fresh $B_{0,\text{bridge}}^{(j)}$). Therefore, the total number of distinct evaluation points $N_{\text{eval}}$ on $P_{\text{bridge}}(X)$ (including $z_{\text{static}}$) is strictly bounded by:
   $$N_{\text{eval}} \;\le\; (B + 1) \cdot q_{\text{pcs,online}} + \text{num\_ood\_samples} \;\le\; (B + 1) \cdot (q_{\text{pcs,online}} + \text{num\_ood\_samples}) + \mathbf{1}[\text{num\_ood\_samples} > 0] \cdot 3 \cdot \text{num\_ood\_samples} \;=\; b_{\text{tail,bridge}}$$
   Since all distinct evaluation points $x_1, \dots, x_{N_{\text{eval}}} \in \mathbb{E}^*$ (with $z_{\text{static}} \notin \mathbb{F}_P \supset D_{\text{bridge}}$ strictly distinct from every domain point) are non-zero, the $N_{\text{eval}} \times b_{\text{tail,bridge}}$ evaluation matrix $\bigl[x_i^{k_{\text{msg,bridge}} + \ell}\bigr]$ is a scaled Vandermonde matrix over $\mathbb{E}$ with **exact full row rank $N_{\text{eval}}$** unconditionally!
3. **Stage-B Periodic Mask Carrier (`T_stage_b_mask`)**: Because neither `Tree 0` nor `T_bridge` carries a periodic mask row, Stage B registers `T_stage_b_mask` (`tree_id = 5`, `online_rs_rate_inv = 4`, `has_periodic_mask = true`, `b_tail = online_q_pcs + num_ood_samples`) as the 3rd tree in `stage_b_pcs_proof`. Its fresh periodic mask polynomial $M_{\text{short}}(Y)$ (with $k_{\text{zk}} - N_{\text{slots}} \ge q_{\text{pcs,online}} + \text{num\_ood\_samples}$) one-time-pads `Tree 0`'s Row-Merge SumCheck (`hs`, round polynomials) and `row_sum_shown` (and `T_bridge`'s `row_sum_shown`) so that **0 bits** of static partial-sum or row-merge witness information leak even at $B = 1$.
4. **Simulator**: In the ideal-PRF hybrid, the simulator samples $\text{shown}_0^{(b)} \leftarrow \mathbb{E}$ uniformly for all $b \in [0, B)$ and (under `JOHNSON_OOD`) `t_bridge_static_ood[0]` $\leftarrow \mathbb{E}$ uniformly, simulates each Stage-A PCS opening and the single Stage-B PCS opening `(Tree 0, T_bridge, T_stage_b_mask)` independently with uniformly random opened `T_bridge` cells and masked Stage-B Row-Merge / `row_sum_shown` scalars (subject only to the public verifier equations), achieving **exact 0-bit leakage** of $S_0^{(b)}$ and identical computational ZK advantage $\le \mathrm{Adv}_{\text{PRF}}(\mathcal{A}) + N_{\text{trees}} \cdot Q_{\text{RO}} / 2^{128} + N_{\text{limbs}} \cdot 2^{-448}$.

---

## 5. Retained V2 Subprotocols (`Jagged PCS`, Unified `T_u16`, `LogUp*`) & Algebraic Ledger

All V2 IOP subprotocols carry over verbatim to `ARCHZKP-PROD-V3` with zero change to their algebraic soundness bounds or Red-Line-1 architecture-hiding proofs:
- **Public-Shape `Jagged PCS` (`ePrint 2025/917`)**: $\varepsilon_{\text{jagged}} \le (2\ell_{\text{dense}} + 2) / P^3 \le 74 / P^3 < 2^{-185.7}$. All interval lengths depend strictly on public `(TierConfig, V_tok, T, K_pad)`.
- **Unified `T_u16` Range Folding**: `u8` via $(x, 256x) \in T_{u16}$ and `u12` via $(x, 16x) \in T_{u16}$ with exact anti-wrap proofs over $\mathbb{Z}$.
- **`LogUp*` Pushforward Evaluation (`ePrint 2025/946`)**: $\varepsilon_{\text{LogUp*}} < 2^{-155}$.

### Complete V3 Algebraic IOP & PCS Soundness Ledger over $\mathbb{E} = \mathbb{F}_{P^3}$ ($P^3 \approx 2^{192}$)

| Subprotocol / Step | Exact Algebraic Error Term | Worst-Case Bound (`8B`, $T \le 262{,}144$) |
| :--- | :--- | :---: |
| Setup Rule 1A `W[0, :, :] == 0` random MLE check | $2 \log_2 D / P^3$ | $14 / P^3 < 2^{-188}$ |
| Replica Link 44-table MLE equivalence | $\sum_{t=0}^{43} \log_2 L_t / P^3$ | $< 900 / P^3 < 2^{-182}$ |
| `BAT-sigma` linear claim batching ($\chi \in \mathbb{E}$, $C \le 10^5$) | $(C - 1) / P^3$ | $< 2^{-175}$ |
| Cross-tree Row-Merge & blinding scalar combinations | $(2 T_{\text{trees}} + \sum_t R_t) / (P^3 - 1)$ | $\le 28 / (P^3 - 1) < 2^{-187}$ |
| Row-Merge & `16x` Code-Switch ZK Sum-Checks | $(\sum_t 2\ell_{R,t} + 8\sum_t R_t) / P^3$ | $\le 360 / P^3 < 2^{-183}$ |
| Public-Shape `Jagged PCS` Sum-Check ($\ell_{\text{dense}} \le 36$) | $(2\ell_{\text{dense}} + 2) / P^3$ | $\le 74 / P^3 < 2^{-185.7}$ |
| Delayed-Extension Gruen `ZeroCheck` ($\ell \le 53$, $d \le 3$) | $(d\ell + d_Y + 1 + \ell) / P^3$ per call | $< 2^{-184}$ per call |
| ZK-Masked `LogUp-GKR` (Unified `T_u16`) + `LogUp*` (`lu_fn`) | $(N_q + N_{\text{fn}} + \sum_s (2\ell_s^2 + 6\ell_s) + 10K + 52) / P^3$ | $< 2^{-155}$ |
| **V3 `Batch = B` Stage-B Univariate Folding ($\chi^b$ in `BatSigmaPcsSession`)** | **$(B - 1) / P^3$** | **$< 2^{-176.0}$ ($B \le 65{,}536$) / $< 2^{-184.0}$ ($B \le 256$)** |
| **Subtotal A — Joint 3-Proof IOP Algebraic Error $\varepsilon_{\text{IOP}}$** | Sum of all Setup + Link + Online IOP terms | **`< 2^{-154}`** |
| **Subtotal B1 — PCS Folding Error (`ca` / `d3`)** | $9 \cdot 32 \cdot 2^{32} / (P^3 - 1)$ | **`< 2^{-151.8}`** |
| **Subtotal B2 — PCS Layered MCA + 1-OOD + Static Anchor (`johnson`, $m = 8$)** | Static `1/8` ($\rho_{\max} \le 0.135, L=60$) + Online `1/4` ($\rho_{\max} \le 0.257324, L=32$) | **`< 2^{-131.5}`** (`> 131.5 b`, single req) / **`< 2^{-128.2}`** ($B \le 256$, $n \le 2^{30}$) |
| **Combined Algebraic Error $\varepsilon_{\text{alg}}$ (`ca`/`d3` vs `johnson`)** | $\varepsilon_{\text{IOP}} + \varepsilon_{\text{PCS}}$ | **`< 2^{-151.6}` (`ca`/`d3`) / `< 2^{-131.5}` (`johnson` single) $\ll 2^{-128}$** |

---

## 6. Computational Zero-Knowledge Summary (Static, Online & `T_bridge`)

Zero-knowledge in `ARCHZKP-PROD-V3` follows the three computational hybrids (keyed `BLAKE3` PRF $\to$ 128-bit salted Merkle RO $\to$ Ideal-PRF Simulator):
1. **Ephemeral Online Trees (`Tree 1..3`, `online_rs_rate_inv = 4`, `b_tail = online_q_pcs + num_ood_samples`)**: Each tree is opened once; $b_{\text{tail}} \ge q_{\text{pcs,online}} + 1$ independent blinding coefficients mask all $q_{\text{pcs,online}}$ base-field column queries (full-rank Vandermonde), while `ood_evals` is independently one-time-padded by fresh `ExtField` $B_{0,t}$ (length $L_0 \ge 4096$).
2. **Reusable Static `Tree 0` (`rs_rate_inv = 8`, `b_tail = max_openings * (q_pcs + num_ood_samples) + 3 * num_ood_samples`)**: By the exact Rank-$(N + 3)$ CRT theorem over $\mathbb{F}_P[X]$ (since $m_{z_{\text{static}}}(X)$ is irreducible cubic over $\mathbb{F}_P$, coprime to $X^{k_{\text{msg}}} \prod_{i=1}^N (X - x_i)$), `(static_ood_evals, all N opened base-field columns)` is uniformly random and statistically independent of all static weights $A_{\text{data}}$. At `pow_bits = 28` under `--regime=johnson` ($m = 8$, `q_pcs = 79`, `80` slots/opening + `3` static-anchor slots), `Q_rep = 6,554` openings per replica fit within the same `524,416` tail budget — and with `Batch = B` ($B \le 256$), each replica serves up to **$6{,}554 \times B$** inference requests!
3. **Batch Bridge Tree `T_bridge` (`online_rs_rate_inv = 4`, `has_static_ood_anchor = (num_ood_samples > 0)`, `b_tail = (B + 1) * (online_q_pcs + num_ood_samples) + (has_static_ood_anchor ? 3 * num_ood_samples : 0)`)**: By Theorem 3 (§4.3), `T_bridge` maintains exact full rank across all $B + 1$ openings plus its static OOD anchor `t_bridge_static_ood` and information-theoretically hides every $S_0^{(b)}$ (`0-bit` leakage).
4. **Periodic Mask Row (`Tree 1` & `T_stage_b_mask`, `k_zk - N_slots >= online_q_pcs + num_ood_samples`)**: Reserves $\ge 120$ (`johnson` $m = 8$) unused top coefficients of $M_{\text{short}}(Y)$ so all opened periodic evaluations + OOD mask evaluation remain conditionally independent of the $N_{\text{slots}}$ scalar masks (protecting both Stage-A IOP/PCS masks and Stage-B `Tree 0` Row-Merge SumCheck & `row_sum_shown` across all $B \ge 1$).
