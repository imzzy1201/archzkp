# `archzkp` Deterministic Binary Wire Format Specification (`ARCHZKP-PROD-V2`)

All binary structures in `ARCHZKP-PROD-V2` use **canonical little-endian encoding** with **100% deterministic, public-parameter-determined byte lengths** determined solely by the public tuple `(tier_id, V_tok, T, K_pad, max_openings, regime, pow_bits)` (where `max_openings` is `master_max_openings` for $C_{M,0}$ / $\pi_{\text{setup}}$, `(master_max_openings, replica_max_openings)` for $\pi_{\text{link}}$, and `replica_max_openings` for $\pi_{\text{infer}}$). No variable-length deduplicated Merkle paths, sparse witness encodings, or private occupancy-dependent payloads (`is_real`) appear anywhere on the wire. Every file loader validates exact symbolic byte counts (`BinaryReader::load_file_exact`) or strict size ceilings (`load_file_bounded`) **before** allocating buffers, rejects trailing/truncated bytes, and rejects any non-canonical field limb `raw >= P` (`P = 0xFFFFFFFF00000001`).

**Protocol Version & Domain-Separation Tags (`V2`)**:
- `PROTOCOL_VERSION`: `"ARCHZKP-PROD-V2"`
- `DOMAIN_SETUP_TRANSCRIPT`: `"AZKP_PROD_SU2"`
- `DOMAIN_LINK_TRANSCRIPT`: `"AZKP_PROD_LK2"`
- `DOMAIN_INFER_TRANSCRIPT`: `"AZKP_PROD_IN2"`
- `DOMAIN_CM_DIGEST`: `"AZKP_PROD_CMDIG2"`

**Tokenizer Scope Boundary**: The arithmetic proof circuit authenticates integer token-ID sequences (`prompt_ids`, `response_ids`) against the committed `TokenizerSpec` (`V_tok`, `D`, `B_tok`, `B_V`, `V_pad`, `valid_vocab`, `is_eos`, and `tokenizer_digest`), while UTF-8 text string $\leftrightarrow$ token-ID encoding/decoding (`tokenizer.json`) is verified and executed deterministically by the client outside the proof circuit.

---

## 1. Primitive Types & Canonical Validation

| Type | Byte Size | Encoding & Canonicality Rule |
| :--- | :---: | :--- |
| `u8` / `u32` / `u64` | `1` / `4` / `8` | Unsigned little-endian integer. |
| `Fp` | `8` | Little-endian `u64` strictly `< 0xFFFFFFFF00000001` (`P = 2^64 - 2^32 + 1`). Values `>= P` MUST cause immediate deserialization rejection. |
| `ExtField` | `24` | `c0 (8B Fp) || c1 (8B Fp) || c2 (8B Fp)` representing `c0 + c1*v + c2*v^2` in `F_P[v]/(v^3 - 2)`. All 3 limbs MUST be `< P`. |
| `Digest256` | `32` | Raw 32-byte `BLAKE3-256` digest (`II.6`). |
| `Salt128` | `16` | Raw 16-byte column salt derived via keyed `BLAKE3` PRF `PrfDeriver::derive_column_salt(tree_id, col_idx)`. |
| `Seed256` | `32` | Private 32-byte CSPRNG PRF master seed (vault-only; NEVER placed on wire). |

---

## 2. Domain-Separated `BLAKE3-256` Merkle Hashing (`II.6`)

All Merkle trees are 1-indexed complete binary trees over `n_code = 2^D` leaves (`tree[1]` = root, `tree[n_code .. 2*n_code - 1]` = leaves). Prefix byte `0x00` (leaf) vs. `0x01` (internal node) strictly prevents second-preimage and tree-height confusion attacks.

### 2.1 Internal Node Hash
```text
InternalNode(L, R) = BLAKE3-256( 0x01 (1B) || L (32B) || R (32B) )
```

### 2.2 Joint Master Tree Leaf Hash (`AZKPLF2`)
For column `col_idx in [0, n_code)` of a `JointMatrixLayout` (or Jagged packed master matrix):
```text
MasterLeaf(col_idx) = BLAKE3-256(
    0x00                      (1B)   // Leaf domain separator
 || "AZKPLF2"                 (7B)   // V2 ASCII tag
 || tree_id                   (4B u32 LE)
 || flags                     (4B u32 LE)  // bit 0: is_ext, bit 1: has_periodic_mask, bit 2: is_jagged
 || m_rows                    (8B u64 LE)
 || k_msg                     (8B u64 LE)
 || n_code                    (8B u64 LE)
 || col_idx                   (8B u64 LE)
 || salt_128                  (16B)
 || [M_periodic[col_idx mod n_zk_code] (24B ExtField, iff has_periodic_mask)]
 || col_val[0] .. col_val[m_rows - 1]  (m_rows * 8B if !is_ext, else m_rows * 24B)
)
```

### 2.3 Auxiliary Tree Leaf Hash (`AZKPAX2` — Blinding `B_0/B_1` & Code-Switch Trees)
For column `col_idx in [0, n_code)` of an auxiliary `num_rows`-row `ExtField` tree (`B_0/B_1` has `tree_tag = 0x20000000 | tree_idx`, `num_rows in {1, 2}`; Code-Switch round `r` has `tree_tag = 0x50000000 | (tree_idx << 8) | r`, `num_rows = fold_factor + 1 = 17`):
```text
AuxLeaf(col_idx) = BLAKE3-256(
    0x00                      (1B)   // Leaf domain separator
 || "AZKPAX2"                 (7B)   // V2 ASCII tag
 || tree_tag                  (4B u32 LE)
 || num_rows                  (4B u32 LE)
 || n_code                    (8B u64 LE)
 || col_idx                   (8B u64 LE)
 || salt_128                  (16B)
 || col_val[0] .. col_val[num_rows - 1]  (num_rows * 24B ExtField)
)
```

### 2.4 Disjoint 1-Byte Unkeyed `BLAKE3-256` Domain Prefixes
Every unkeyed `BLAKE3` hash in `ARCHZKP-PROD-V2` begins with a strictly disjoint byte at offset `0`:
- `0x00`: Merkle tree leaf (`AZKPLF2`, `AZKPAX2`, `blake3_merkle_leaf`)
- `0x01`: Merkle tree internal node (`blake3_merkle_node`)
- `0x02`: Fiat–Shamir `Transcript` (`init`, `absorb_*`, `squeeze_*`, `squeeze_u64`, `derive_pow_seed`)
- `0x03`: 41-byte Fiat–Shamir PoW work hash (`0x03 || pow_seed[32B] || LE64(pow_nonce)`)
- `0x41` (`'A'`): ASCII commitment digest header (`"AZKP_PROD_CMDIG2"` in `PublicStaticCommitment::commitment_digest()`)

---

## 3. Fixed-Depth `Cap-Layer` Merkle Opening (`CapMerkleOpening`)

Let `D = log2(n_code)`, `h = min(regime.cap_depth, D)` (`h = 6` for `--regime=johnson` with `q = 75`; `h = 7` for `--regime=ca` with `q = 128`; `h = 7` for `--regime=d3` with `q = 214` at `pow_bits = 28`), and `q = regime.q_pcs`.

```text
CapMerkleOpening:
  cap_nodes[0 .. 2^h - 1]             : 32 * 2^h bytes          (all internal digests at depth h)
  col_salts[0 .. q - 1]               : 16 * q bytes            (16B salt per opened column)
  sibling_hashes[0 .. q*(D - h) - 1]  : 32 * q * (D - h) bytes  (bottom D - h siblings per column)
```

**Exact Wire Size**:
$$\text{Bytes}(\text{CapMerkleOpening}) = 32 \cdot 2^h + q \cdot \bigl(16 + 32 (D - h)\bigr)$$
This size is **100% invariant** to index collisions or private model architecture differences.

---

## 4. `BAT-sigma`, `[BCHKS25]` Masked OOD (`II.1`) & Recursive `16x Fold + Code-Switch` PCS Proof

### 4.1 `RowMergeSumCheckProof`
For a tree with `log2_m_rows = log2(next_pow2(m_rows))`, `is_masked = has_mask_tree_in_session`, `has_row_sum_shown = (tree_idx < num_trees - 1)`:
```text
RowMergeSumCheckProof:
  [row_sum_shown : 24B ExtField]                   (present iff has_row_sum_shown)
  if log2_m_rows > 0:
    [hs : 24B ExtField]                            (present iff is_masked)
    round_evals[0 .. log2_m_rows - 1] : each 48B   (h(0) || h(2); h(1) = cur - h(0) omitted!)
```

### 4.2 `CodeSwitchRoundProof` & Variable Recursive Schedule
The recursive `16x Fold + Code-Switch` schedule is determined purely from public `(K_msg, q_pcs)`: starting at `k_0 = K_msg`, each round sets `k_{r+1} = k_r / 16` while `k_r > 4096` (`code_switch_base_limit`) and `k_r / 16 >= q_pcs + 2`. This produces **3 rounds** for standard geometries ($K_{\text{msg}} \in [2^{21}, 2^{24}]$) and **up to 5 rounds** at $K_{\text{msg}} = 2^{29}$ ($n_{\text{code}} = 2^{32}$), bounding worst-case RS domain counts at `Setup: 11`, `Link: 15`, `Online: 20` (**`46` joint domains total**).

For recursive round `r` with `F = fold_factor` (`16`), `logF = log2(F)` (`4`), `n_next = n_cur / F`, `D_next = log2(n_next)`:
```text
CodeSwitchRoundProof:
  root                     : 32B Digest256                  (Merkle root of (F + 1)-row tree)
  fold_sc_evals[0..logF-1] : logF * 48B                     (h(0) || h(2); h(1) omitted!)
  tau_r                    : 24B ExtField                   (<B^(r), q^(r+1)>)
  merkle                   : CapMerkleOpening(D_next, h, q)
  opened_cols              : q * (F + 1) * 24B ExtField     (U_0..U_{F-1}, B^(r) per opened col)
```

### 4.3 `TreeOpeningProof` (with Commitment-Time Static OOD Anchor & Masked OOD for `--regime=johnson`)
For tree `t` with `R` recursive code-switch rounds ending at `K_base` (`<= code_switch_base_limit`), `S = layout.has_static_ood_anchor ? 1 : 0` (`1` on reusable static commitments `C_{M,0}` / `C_{M,j}` under `--regime=johnson`, `0` on ephemeral trees and `ca`/`d3`), and `O = regime.num_ood_samples` (`0` for `ca`/`d3`, `1` for `johnson`):
```text
TreeOpeningProof:
  row_merge_sc             : RowMergeSumCheckProof
  b0_root                  : 32B Digest256
  [b0_static_ood           : S * 24B ExtField]              (present iff S == 1; B_{0,t}(z_static), absorbed BEFORE lambda_init!)
  [v0_claim                : 24B ExtField]                  (present iff t < num_trees - 1)
  [ood_evals[0 .. O - 1]   : O * 24B ExtField]              (present iff O > 0; masked u_t^(0)(z_{ood,t})!)
  rounds[0 .. R - 1]       : CodeSwitchRoundProof[r]
  base_poly[0 .. K_base-1] : K_base * 24B ExtField
  master_merkle            : CapMerkleOpening(D_0, h, q)
  master_opened_cells      : q * m_rows * (is_ext ? 24 : 8) bytes
  [master_opened_periodic  : q * 24B ExtField]              (present iff has_periodic_mask)
  b0_merkle                : CapMerkleOpening(D_0, h, q)
  b0_opened                : q * 24B ExtField
  [b1_opened               : q * 24B ExtField]              (present iff has_periodic_mask)
```
**OOD Overhead**: `ood_evals` adds `+24 bytes` per tree (`+96 bytes` across 4 online trees) and `b0_static_ood` adds `+24 bytes` on `Tree 0` (`+24B` total on `|\pi_infer|` and `|\pi_setup|`, `+48B` on `|\pi_link|`), while cutting `q` from `128 -> 75` and `h` from `7 -> 6` saves **`~1.0–1.7 MiB`** (`-35%`)!

### 4.4 Top-Level `BatSigmaPcsProof`
```text
BatSigmaPcsProof:
  tau_init                 : 24B ExtField                   (sum_t <B_{0,t}, q_t> + <B_1, MC_all>)
  m_blind[0 .. K_zk - 1]   : K_zk * 24B ExtField            (0 bytes if no periodic-mask tree)
  pow_nonce                : 8B u64 LE                      (leading_zero_bits(BLAKE3-256(0x03 || pow_seed || LE64(pow_nonce))) >= pow_bits; pow_nonce == 0 when pow_bits == 0)
  tree_proofs[0 .. T - 1]  : TreeOpeningProof[t]
```

### 4.5 `PublicStaticCommitment` (`AZKPCM01`, Reusable Static Master `C_{M,0}` & Replica `C_{M,j}`)
Let `M_static = static_master_m_rows(tier)` (`35` on `TINY`, `36` on `SMALL`, `514` on `1B`, `1026` on `8B`). Under `--regime=johnson`, `PublicStaticCommitment` pins `static_ood_evals[r] = A_0[r](z_static)` at `z_static = derive_static_ood_point(layout, static_master_root) in F_{P^3} \ F_P` (bound into `commitment_digest()`, transcripts, and `load_from_file` exact-size checks):
```text
PublicStaticCommitment:
  magic                     : "AZKPCM01" (8B)
  protocol_version          : u32_le(len) || "ARCHZKP-PROD-V2"
  tier_id                   : u32_le(len) || utf8_bytes
  regime                    : u8 (0 = CA_D2, 1 = STRICT_D3, 2 = JOHNSON_OOD)
  pow_bits                  : u32_le (<= 32)
  is_replica                : u8 (0 = master C_{M,0}, 1 = replica C_{M,j})
  max_openings              : u64_le (>= 1; >= 2 for replicas)
  tokenizer_digest          : 32B Digest256
  static_master_root        : 32B Digest256
  linked_master_digest      : 32B Digest256 (all-zero on C_{M,0}; C_{M,0}.commitment_digest() on C_{M,j})
  [static_ood_evals[0..M-1] : M_static * 24B ExtField] (present iff regime == JOHNSON_OOD; 0 bytes for ca / d3)
```

---

## 5. V2 IOP Subprotocol Wire Extensions (`II.3` Jagged PCS & `II.4` Unified `T_u16` + `LogUp*`)

### 5.1 Delayed-Extension Gruen `ZeroCheckProof` & `LogUpGkrProof`
Unchanged canonical layouts from V1:
- **`ZeroCheckProof`**: `24 * (1 + ell * d + d_Y + n_end)` bytes (`hs || round_scalars || y_coeffs || end_values`).
- **`LogUpGkrProof`**: `(K - 1) * 168B + 168B + 24B (z_nz) + 168B (root_nonzero_gate) + sum_s GkrTreeProof(k_s) + GkrTreeProof(m)`, where `GkrTreeProof(L) = 24 * L * (L + 6)` bytes.

### 5.2 Public-Shape `Jagged PCS` Reduction Proof (`JaggedReductionProof`, `II.3`)
For a jagged-packed master tree with dense domain `2^{ell_dense} = m_rows_pow2 * k_data` (where all table intervals `[start_offset_t, end_offset_t)` are computed deterministically from public `(TierConfig, V_tok, T, K_pad)` via `JaggedPackPlan::build` — **zero interval descriptors on the wire!**):
```text
JaggedReductionProof:
  dense_sc_proof           : ZeroCheckProof(SUM, ell=ell_dense, d=2, d_Y=2, n_end=1)
                             // Proves sum_x D[x] * W_dense(x) == sum_c gamma^c * v_c
                             // Verifier computes W_dense(r_dense) in O(C * ell_dense) via eval_jagged_interval_eq
                             // and registers 1 dense tensor claim D(r_dense) into BAT-sigma!
```
**Exact Wire Size**: `24 * (1 + 2 * ell_dense + 2 + 1) = 24 * (2 * ell_dense + 4)` bytes (`~1.6 KiB` at $\ell_{\text{dense}} = 32$, saving **`0.35–0.65 MiB`** on `Tree 1` Pass-0 openings!).

### 5.3 Unified `T_u16` & `LogUp*` Pushforward Proof (`LogUpStarProof`, `II.4`)
- **Unified `T_u16`**: `LU[10]` (`T_u12`) and `LU[11]` (`T_u8`) are removed from the online proof stream; their range queries `(x, 16*x)` and `(x, 256*x)` are folded into `LU[12]` (`T_u16`).
- **`LogUpStarProof`** (replaces committed `fn_val` chunks in `Tree 1` for `LU[9]` `lu_fn`, $N_{\text{fn}} = 2^{19}$):
  ```text
  LogUpStarProof:
    pushforward_gkr        : LogUpGkrProof(query_log2_sizes, table_log2_size=19)
                             // Proves sum_j eq(r_q, j)/(gamma - idx(j)) == sum_k M_{r_q}[k]/(gamma - k)
    eval_sc_proof          : ZeroCheckProof(SUM, ell=19, d=2, d_Y=2, n_end=1)
                             // Proves sum_{k=0}^{2^19 - 1} M_{r_q}[k] * T_fn[k] == f_val(r_q)
  ```
  `eval_sc_proof` adds only `24 * (1 + 38 + 2 + 1) = 1,008 bytes` while eliminating 100% of committed `fn_val` columns from `Tree 1`.

---

## 6. 32-Byte PRF Seed `ModelVault` On-Disk Persistence Format (`V2`)

Stored inside a non-symlink vault directory (`0700` on POSIX) as two atomically renamed regular files (`0600` POSIX-`fsync`ed with `O_NOFOLLOW | O_CLOEXEC` and `.vault.lock` `flock` on POSIX; exclusive `CreateFileW` + `LockFileEx` interprocess lock on Windows):

### 6.1 `vault_header.bin`
```text
  magic       : "AZKPVLT2" (8B)
  prf_seed    : 32B Seed256
  tier_id     : u32_le(len) || utf8_bytes
  regime      : u8 (0 = CA_D2, 1 = STRICT_D3, 2 = JOHNSON_OOD)
  pow_bits    : u32_le (<= 32)
  max_queries : u64_le (0 => permanently sealed master C_{M,0})
  cap_depth   : u32_le (h <= 20)
  root        : 32B Digest256
  cap_nodes   : 2^h * 32B Digest256 (verified to hash to root on load!)
  mac         : 32B keyed BLAKE3-256(key=prf_seed, "AZKP_VLT_HMAC2" || preceding_bytes)
```

### 6.2 `quota_state.bin` (88 bytes fixed, rewritten atomically pre-prove)
```text
  magic        : "AZKPQTA2" (8B)
  used_queries : u64_le
  max_queries  : u64_le
  root         : 32B Digest256 (bound to vault_header.bin)
  mac          : 32B keyed BLAKE3-256(key=prf_seed, "AZKP_VLT_QMAC2" || preceding_56_bytes)
```

---

## 7. Production Proof-Size Budgets (`ARCHZKP-PROD-V2`, `1B` & `8B`, `T = 512`, `pow_bits = 28`)

| Component | `1B` `johnson` (`q=75, h=6, ood=1`) | `1B` `ca` (`q=128, h=7`) | `8B` `johnson` (`q=75, h=6, ood=1`) | `8B` `ca` (`q=128, h=7`) |
| :--- | :---: | :---: | :---: | :---: |
| Static Master Opening (`Tree 0`, `M=512 / 1024`) | `0.61 MiB` | `1.03 MiB` | `0.94 MiB` | `1.60 MiB` |
| Online Master Opening (`Tree 1..3`, w/ `II.3` Jagged + `II.4` `LogUp*`) | `0.78–1.02 MiB` | `1.34–1.73 MiB` | `1.32–1.71 MiB` | `2.25–2.92 MiB` |
| IOP Sum-Checks (`Gruen` + Unified `T_u16` GKR + `LogUp*` + `Jagged`) | `~0.09 MiB` | `~0.10 MiB` | `~0.16 MiB` | `~0.18 MiB` |
| **Total Online Proof `\|\pi_infer\|`** | **`~1.48–1.72 MiB`** | **`~2.47–2.86 MiB`** | **`~2.42–2.81 MiB`** | **`~4.03–4.70 MiB`** |
