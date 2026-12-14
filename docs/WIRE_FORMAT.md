# `archzkp` Deterministic Binary Wire Format Specification (`ARCHZKP-PROD-V1`)

All binary structures in `archzkp` use **canonical little-endian encoding** with **100% deterministic, public-parameter-determined byte lengths** determined solely by the public tuple `(tier_id, B_V, T, K_pad, max_openings, regime, pow_bits)` (where `max_openings` is `master_max_openings` for $C_{M,0}$ / $\pi_{\text{setup}}$, `(master_max_openings, replica_max_openings)` for $\pi_{\text{link}}$, and `replica_max_openings` for $\pi_{\text{infer}}$). No variable-length deduplicated Merkle paths, sparse witness encodings, or occupancy-dependent payloads appear anywhere on the wire. Every file loader validates exact symbolic byte counts (`BinaryReader::load_file_exact`) or strict size ceilings (`load_file_bounded`) **before** allocating buffers, rejects trailing/truncated bytes, and rejects any non-canonical field limb `raw >= P` (`P = 0xFFFFFFFF00000001`).

**Tokenizer Scope Boundary**: The arithmetic proof circuit authenticates integer token-ID sequences (`prompt_ids`, `response_ids`) against the committed `TokenizerSpec` (`V_tok`, `D`, `B_tok`, `B_V`, `V_pad`, `valid_vocab`, `is_eos`, and `tokenizer_digest`), while UTF-8 text string $\leftrightarrow$ token-ID encoding/decoding (`tokenizer.json`) is verified and executed deterministically by the client outside the proof circuit.

---

## 1. Primitive Types & Canonical Validation

| Type | Byte Size | Encoding & Canonicality Rule |
| :--- | :---: | :--- |
| `u8` / `u32` / `u64` | `1` / `4` / `8` | Unsigned little-endian integer. |
| `Fp` | `8` | Little-endian `u64` strictly `< 0xFFFFFFFF00000001` (`P = 2^64 - 2^32 + 1`). Values `>= P` MUST cause immediate deserialization rejection. |
| `ExtField` | `24` | `c0 (8B Fp) || c1 (8B Fp) || c2 (8B Fp)` representing `c0 + c1*v + c2*v^2` in `F_P[v]/(v^3 - 2)`. All 3 limbs MUST be `< P`. |
| `Digest256` | `32` | Raw 32-byte BLAKE2b-256 digest. |
| `Salt128` | `16` | Raw 16-byte column salt derived via `PrfDeriver::derive_column_salt(tree_id, col_idx)`. |
| `Seed256` | `32` | Private 32-byte CSPRNG PRF master seed (vault-only; NEVER placed on wire). |

---

## 2. Domain-Separated BLAKE2b-256 Merkle Hashing

All Merkle trees are 1-indexed complete binary trees over `n_code = 2^D` leaves (`tree[1]` = root, `tree[n_code .. 2*n_code - 1]` = leaves). Prefix byte `0x00` (leaf) vs. `0x01` (internal node) strictly prevents second-preimage and tree-height confusion attacks.

### 2.1 Internal Node Hash
```text
InternalNode(L, R) = BLAKE2b-256( 0x01 (1B) || L (32B) || R (32B) )
```

### 2.2 Joint Master Tree Leaf Hash (`AZKPLF1`)
For column `col_idx in [0, n_code)` of a `JointMatrixLayout`:
```text
MasterLeaf(col_idx) = BLAKE2b-256(
    0x00                      (1B)   // Leaf domain separator
 || "AZKPLF1"                 (7B)   // ASCII tag
 || tree_id                   (4B u32 LE)
 || flags                     (4B u32 LE)  // bit 0: is_ext, bit 1: has_periodic_mask
 || m_rows                    (8B u64 LE)
 || k_msg                     (8B u64 LE)
 || n_code                    (8B u64 LE)
 || col_idx                   (8B u64 LE)
 || salt_128                  (16B)
 || [M_periodic[col_idx mod n_zk_code] (24B ExtField, iff has_periodic_mask)]
 || col_val[0] .. col_val[m_rows - 1]  (m_rows * 8B if !is_ext, else m_rows * 24B)
)
```

### 2.3 Auxiliary Tree Leaf Hash (`AZKPAX1` — Blinding `B_0/B_1` & Code-Switch Trees)
For column `col_idx in [0, n_code)` of an auxiliary `num_rows`-row `ExtField` tree (`B_0/B_1` has `tree_tag = 0x20000000 | tree_idx`, `num_rows in {1, 2}`; Code-Switch round `r` has `tree_tag = 0x50000000 | (tree_idx << 8) | r`, `num_rows = fold_factor + 1 = 17`):
```text
AuxLeaf(col_idx) = BLAKE2b-256(
    0x00                      (1B)   // Leaf domain separator
 || "AZKPAX1"                 (7B)   // ASCII tag
 || tree_tag                  (4B u32 LE)
 || num_rows                  (4B u32 LE)
 || n_code                    (8B u64 LE)
 || col_idx                   (8B u64 LE)
 || salt_128                  (16B)
 || col_val[0] .. col_val[num_rows - 1]  (num_rows * 24B ExtField)
)
```

### 2.4 Disjoint 1-Byte Unkeyed BLAKE2b Domain Prefixes
Every unkeyed BLAKE2b hash in `archzkp` begins with a strictly disjoint byte at offset `0`:
- `0x00`: Merkle tree leaf (`AZKPLF1`, `AZKPAX1`, `blake2b_merkle_leaf`)
- `0x01`: Merkle tree internal node (`blake2b_merkle_node`)
- `0x02`: Fiat–Shamir `Transcript` (`init`, `absorb_*`, `squeeze_*`, `squeeze_u64`, `derive_pow_seed`)
- `0x03`: 41-byte Fiat–Shamir PoW work hash (`0x03 || pow_seed[32B] || LE64(pow_nonce)`)
- `0x41` (`'A'`): ASCII commitment digest header (`"AZKP_PROD_CMDIG1"` in `PublicStaticCommitment::commitment_digest()`)

---

## 3. Fixed-Depth `Cap-Layer` Merkle Opening (`CapMerkleOpening`)

Let `D = log2(n_code)`, `h = min(regime.cap_depth, D)` (`h = 7` for `--regime=ca` with `q = 128`; `h = 7` for `--regime=d3` with `q = 214` at `pow_bits = 28`), and `q = regime.q_pcs`.

```text
CapMerkleOpening:
  cap_nodes[0 .. 2^h - 1]             : 32 * 2^h bytes          (all internal digests at depth h)
  col_salts[0 .. q - 1]               : 16 * q bytes            (16B salt per opened column)
  sibling_hashes[0 .. q*(D - h) - 1]  : 32 * q * (D - h) bytes  (bottom D - h siblings per column)
```

**Exact Wire Size**:
$$\text{Bytes}(\text{CapMerkleOpening}) = 32 \cdot 2^h + q \cdot \bigl(16 + 32 (D - h)\bigr)$$
This size is **100% invariant** to index collisions or architecture differences.

---

## 4. `BAT-sigma` & Recursive `16x Fold + Code-Switch` PCS Proof (`BatSigmaPcsProof`)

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
The recursive `16x Fold + Code-Switch` schedule is determined purely from public `(K_msg, q_pcs)`: starting at `k_0 = K_msg`, each round sets `k_{r+1} = k_r / 16` while `k_r > 4096` (`code_switch_base_limit`) and `k_r / 16 >= q_pcs + 2`. This produces **3 rounds** for standard geometries ($K_{\text{msg}} \in [2^{21}, 2^{24}]$) and **up to 5 rounds** at the maximum supported width $K_{\text{msg}} = 2^{29}$ ($n_{\text{code}} = 2^{32}$), bounding worst-case RS domain counts (`1 + R_t` + `1_{n_zk}`) at `Setup: 6 + 5 = 11`, `Link: 6 + 6 + 3 = 15`, and `Online: 6 + 6 + 5 + 3 = 20` (**`46` joint domains total**).

For recursive round `r` with `F = fold_factor` (`16`), `logF = log2(F)` (`4`), `n_next = n_cur / F`, `D_next = log2(n_next)`:
```text
CodeSwitchRoundProof:
  root                     : 32B Digest256                  (Merkle root of (F + 1)-row tree)
  fold_sc_evals[0..logF-1] : logF * 48B                     (h(0) || h(2); h(1) omitted!)
  tau_r                    : 24B ExtField                   (<B^(r), q^(r+1)>)
  merkle                   : CapMerkleOpening(D_next, h, q)
  opened_cols              : q * (F + 1) * 24B ExtField     (U_0..U_{F-1}, B^(r) per opened col)
```

### 4.3 `TreeOpeningProof`
For tree `t` with `R` recursive code-switch rounds ending at `K_base` (`<= code_switch_base_limit`):
```text
TreeOpeningProof:
  row_merge_sc             : RowMergeSumCheckProof
  b0_root                  : 32B Digest256
  [v0_claim                : 24B ExtField]                  (present iff t < num_trees - 1)
  rounds[0 .. R - 1]       : CodeSwitchRoundProof[r]
  base_poly[0 .. K_base-1] : K_base * 24B ExtField
  master_merkle            : CapMerkleOpening(D_0, h, q)
  master_opened_cells      : q * m_rows * (is_ext ? 24 : 8) bytes
  [master_opened_periodic  : q * 24B ExtField]              (present iff has_periodic_mask)
  b0_merkle                : CapMerkleOpening(D_0, h, q)
  b0_opened                : q * 24B ExtField
  [b1_opened               : q * 24B ExtField]              (present iff has_periodic_mask)
```

### 4.4 Top-Level `BatSigmaPcsProof`
```text
BatSigmaPcsProof:
  tau_init                 : 24B ExtField                   (sum_t <B_{0,t}, q_t> + <B_1, MC_all>)
  m_blind[0 .. K_zk - 1]   : K_zk * 24B ExtField            (0 bytes if no periodic-mask tree)
  pow_nonce                : 8B u64 LE                      (leading_zero_bits(BLAKE2b-256(0x03 || pow_seed || LE64(pow_nonce))) >= pow_bits; pow_nonce == 0 when pow_bits == 0)
  tree_proofs[0 .. T - 1]  : TreeOpeningProof[t]
```

---

## 5. IOP Subprotocol Proof Layouts

### 5.1 Delayed-Extension Gruen `ZeroCheckProof`
For `ell = num_vars`, `d = degree in {1, 2, 3}`, `d_Y = priv_degree in {0..3}`, `n_end = (d_Y > 0 ? num_priv_cols : 0)`:
```text
ZeroCheckProof:
  hs                       : 24B ExtField                   (hiding polynomial sum)
  round_scalars[0..ell*d-1]: ell * d * 24B ExtField
      - SUM mode:          per round sends (h(0), h(2), [h(3)]), reconstructing h(1) = cur - h(0)
      - POINTWISE/EQ_EVAL: per round sends monomial (g_1, ..., g_d), reconstructing g_0 = cur - tau_r * sum(g_k)
  y_coeffs[0 .. d_Y - 1]   : d_Y * 24B ExtField             (PSC Y coefficients q_1..q_{d_Y}; q_0 = cur omitted)
  end_values[0 .. n_end-1] : n_end * 24B ExtField           (masked end values v_hat_a = v_a + beta * mask[slot_a])
```
**Exact Wire Size**: `24 * (1 + ell * d + d_Y + n_end)` bytes.

### 5.2 ZK-Masked `LogUpGkrProof`
For `K >= 1` query segments of sizes `2^{k_0}, ..., 2^{k_{K-1}}` and target table of size `2^m`:
```text
LogUpGkrProof:
  root_merge_gates[0..K-2] : (K - 1) * ZeroCheckProof(ell=0, d=2, d_Y=2, n_end=4)  // 168B each
  root_zero_gate           : ZeroCheckProof(ell=0, d=2, d_Y=2, n_end=4)            // 168B
  z_nz                     : 24B ExtField                                          // B_Q * B_T * mask[s_rm] != 0
  root_nonzero_gate        : ZeroCheckProof(ell=0, d=3, d_Y=3, n_end=3)            // 168B (B_Q * B_T * mask[s_rm] == z_nz)
  query_trees[0 .. K - 1]  : GkrTreeProof(k_s)
  table_tree               : GkrTreeProof(m)

where GkrTreeProof(L) = concat_{k=0}^{L-1} ZeroCheckProof(ell=k, d=2, d_Y=2, n_end=4):
  Exact Wire Size of GkrTreeProof(L) = sum_{k=0}^{L-1} 24 * (7 + 2*k) = 24 * L * (L + 6) bytes.
```
(Example: a 65,536-row `T_u16` GKR tree `L = 16` takes only `24 * 16 * 22 = 8,448 bytes` = `8.25 KiB`, with **0** committed reciprocal tables!)

### 5.3 Single-Pass 1/2-Axis `AuthFold`, `SumBridgeProof`, and `SatRoundShift12Proof`
- **`AuthFold`**: **`0 bytes`** on the wire! Records 1 cross-tree linear claim `eval(folded, tau_kept) - eval(src, interleave(tau_kept, alpha_fold)) == 0` into `BAT-sigma`.
- **`SumBridgeProof`**:
  ```text
  SumBridgeProof:
    s_bridge_shown : 24B ExtField                           (S_br + mask[slot])
    lhs_proof      : ZeroCheckProof(SUM, lhs_shape)
    rhs_proof      : ZeroCheckProof(SUM, rhs_shape)
  ```
- **`SatRoundShift12Proof`** (for domain size `2^L`):
  ```text
  SatRoundShift12Proof:
    zc_proof       : ZeroCheckProof(POINTWISE, ell=L, d=3, d_Y=3, n_end=8)
    u16_proof      : LogUpGkrProof(queries=[L]*8, table=16)
  ```

---

## 6. 32-Byte PRF Seed `ModelVault` On-Disk Persistence Format

Stored inside a non-symlink vault directory (`0700` on POSIX) as two atomically renamed regular files (`0600` POSIX-`fsync`ed with `O_NOFOLLOW | O_CLOEXEC` and `.vault.lock` `flock` on POSIX; exclusive `CreateFileW` + `LockFileEx` interprocess lock on Windows):

### 6.1 `vault_header.bin`
```text
  magic       : "AZKPVLT1" (8B)
  prf_seed    : 32B Seed256
  tier_id     : u32_le(len) || utf8_bytes
  regime      : u8 (0 = CA_D2, 1 = STRICT_D3)
  pow_bits    : u32_le (<= 32)
  max_queries : u64_le (0 => permanently sealed master C_{M,0})
  cap_depth   : u32_le (h <= 20)
  root        : 32B Digest256
  cap_nodes   : 2^h * 32B Digest256 (verified to hash to root on load!)
  mac         : 32B keyed BLAKE2b-256(key=prf_seed, "AZKP_VLT_HMAC1" || preceding_bytes)
```

### 6.2 `quota_state.bin` (88 bytes fixed, rewritten atomically pre-prove)
```text
  magic        : "AZKPQTA1" (8B)
  used_queries : u64_le
  max_queries  : u64_le
  root         : 32B Digest256 (bound to vault_header.bin)
  mac          : 32B keyed BLAKE2b-256(key=prf_seed, "AZKP_VLT_QMAC1" || preceding_56_bytes)
```
Note: Extension-field master tree row blinding tails derive each limb via rejection-free keyed BLAKE2b-512 with disjoint 12-byte domain tag `"AZKP_PRF_ER1"` over the full `(uint32_t tree_id, uint64_t row_idx, uint64_t blinder_idx, uint8_t limb_idx)` tuple, eliminating any stream-ID collision with `"AZKP_PRF_FP1"`, `"AZKP_PRF_EX1"`, or `"AZKP_PRF_SL1"`.

---

## 7. Production Proof-Size Budgets (`1B` & `8B`, `T = 512`, 28-bit PoW)

| Component | `1B` `--regime=ca` (`q=128, h=7`) | `1B` `--regime=d3` (`q=214, h=7`) | `8B` `--regime=ca` (`q=128, h=7`) | `8B` `--regime=d3` (`q=214, h=7`) |
| :--- | :---: | :---: | :---: | :---: |
| Static Master Opening (`M=512 / 1024`, `n=2^26 / 2^27`) | `1.03 MiB` | `1.70 MiB` | `1.60 MiB` | `2.65 MiB` |
| Online Master Opening (`M=1024 / 2048` + `mask row`) | `1.73 MiB` | `2.76 MiB` | `2.92 MiB` | `4.68 MiB` |
| IOP Sum-Checks (`Gruen` + `LogUp-GKR` + `AuthFold`) | `~0.10 MiB` | `~0.10 MiB` | `~0.18 MiB` | `~0.18 MiB` |
| **Total Online Proof `\|\pi_infer\|`** | **`~2.86 MiB`** | **`~4.56 MiB`** | **`~4.70 MiB`** | **`~7.51 MiB`** |
