# `archzkp` Deterministic Binary Wire Format Specification (`ARCHZKP-PROD-V3`)

All binary structures in `ARCHZKP-PROD-V3` use **canonical little-endian encoding** with **100% deterministic, public-parameter-determined byte lengths** determined solely by the public tuple `(tier_id, V_tok, T / sdims[0..B-1], max_openings, regime, pow_bits)`. No variable-length deduplicated Merkle paths, sparse witness encodings, or private occupancy-dependent payloads (`is_real`) appear anywhere on the wire (`0-bit` architecture leakage). Every file loader validates exact symbolic byte counts (`BinaryReader::load_file_exact`) or strict size ceilings (`load_file_bounded`) **before** allocating buffers, rejects trailing/truncated bytes, and rejects any non-canonical field limb `raw >= P` (`P = 0xFFFFFFFF00000001`).

**Protocol Version & Domain-Separation Tags (`ARCHZKP-PROD-V3`)**:
- `PROTOCOL_VERSION`: `"ARCHZKP-PROD-V3"` (bound inside all wire containers & transcripts; blocks V2/V3 cross-version replay)
- `DOMAIN_SETUP_TRANSCRIPT`: `"AZKP_PROD_SU2"`
- `DOMAIN_LINK_TRANSCRIPT`: `"AZKP_PROD_LK2"`
- `DOMAIN_INFER_TRANSCRIPT`: `"AZKP_PROD_IN2"`
- `DOMAIN_CM_DIGEST`: `"AZKP_PROD_CMDIG2"`
- Static OOD anchor point derivation (`derive_static_ood_point`): `"AZKP_STATIC_OOD_V2"`
- Batch inference transcripts (`AZKPBT03`):
  - Header transcript: `"AZKP_BATCH_INFER_V3"`
  - Stage-A per-request transcript: `"AZKP_BATCH_STAGE_A_V3"`
  - Stage-B shared opening transcript: `"AZKP_BATCH_STAGE_B_V3"`

**Backward-Compatible `.azkp_model` (`AZKPMDL1`) & `.azkp_tok` (`AZKPTOK1`)**:
- The offline model container format (`AZKPMDL1`) and tokenizer container format (`AZKPTOK1`) are unchanged in layout. `tools/compile_hf_model.py` emits `protocol_version = "ARCHZKP-PROD-V3"` in new `.azkp_model` files, and the C++ `StaticModelBundle::load_from_file` loader accepts **both** `"ARCHZKP-PROD-V2"` and `"ARCHZKP-PROD-V3"` `.azkp_model` containers cleanly without recompiling existing quantized weights.

**Tokenizer Scope Boundary**: The arithmetic proof circuit authenticates integer token-ID sequences (`prompt_ids`, `response_ids`) against the committed `TokenizerSpec` (`V_tok`, `D`, `B_tok`, `B_V`, `V_pad`, `valid_vocab`, `is_eos`, and `tokenizer_digest`), while UTF-8 text string $\leftrightarrow$ token-ID encoding/decoding (`tokenizer.json`) is verified and executed deterministically by the client outside the proof circuit.

---

## 1. Primitive Types & Canonical Validation

| Type | Byte Size | Encoding & Canonicality Rule |
| :--- | :---: | :--- |
| `u8` / `u32` / `u64` | `1` / `4` / `8` | Unsigned little-endian integer. |
| `Fp` | `8` | Little-endian `u64` strictly `< 0xFFFFFFFF00000001` (`P = 2^64 - 2^32 + 1`). Values `>= P` MUST cause immediate deserialization rejection. |
| `ExtField` | `24` | `c0 (8B Fp) || c1 (8B Fp) || c2 (8B Fp)` representing `c0 + c1*v + c2*v^2` in `F_P[v]/(v^3 - 2)`. All 3 limbs MUST be `< P`. |
| `Digest256` | `32` | Raw 32-byte `BLAKE3-256` digest. |
| `Salt128` | `16` | Raw 16-byte column salt derived via keyed `BLAKE3` PRF `PrfDeriver::derive_column_salt(tree_id, col_idx)`. |
| `Seed256` | `32` | Private 32-byte CSPRNG PRF master seed (vault-only; NEVER placed on wire). |

---

## 2. Domain-Separated `BLAKE3-256` Merkle Hashing

All Merkle trees are 1-indexed complete binary trees over `n_code = rate_inv * k_msg = 2^D` leaves (`tree[1]` = root, `tree[n_code .. 2*n_code - 1]` = leaves). Prefix byte `0x00` (leaf) vs. `0x01` (internal node) strictly prevents second-preimage and tree-height confusion attacks.

### 2.1 Internal Node Hash
```text
InternalNode(L, R) = BLAKE3-256( 0x01 (1B) || L (32B) || R (32B) )
```

### 2.2 Joint Master Tree Leaf Hash (`AZKPLF2`)
For column `col_idx in [0, n_code)` of a `JointMatrixLayout` (Coset-Folded Tail Blinding polynomial $P_r(X) = A_r(X) + X^{k_{\text{msg}}} R_r(X)$ of degree $< k_{\text{msg}} + b_{\text{tail}}$; `b_tail`, `rate_inv`, and `has_static_ood_anchor` are bound in the Fiat–Shamir transcript via `JointMatrixLayout::absorb_into`):
```text
MasterLeaf(col_idx) = BLAKE3-256(
    0x00                      (1B)   // Leaf domain separator
 || "AZKPLF2"                 (7B)   // ASCII tag
 || tree_id                   (4B u32 LE)
 || flags                     (4B u32 LE)  // bit 0: is_ext, bit 1: has_periodic_mask
 || m_rows                    (8B u64 LE)
 || k_msg                     (8B u64 LE)  // max(k_data, k_zk, next_pow2(b_tail)) == k_data on TINY..8B
 || n_code                    (8B u64 LE)  // rate_inv * k_msg (8*k_msg static, 4*k_msg online)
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
 || "AZKPAX2"                 (7B)   // ASCII tag
 || tree_tag                  (4B u32 LE)
 || num_rows                  (4B u32 LE)
 || n_code                    (8B u64 LE)
 || col_idx                   (8B u64 LE)
 || salt_128                  (16B)
 || col_val[0] .. col_val[num_rows - 1]  (num_rows * 24B ExtField)
)
```

### 2.4 Disjoint 1-Byte Unkeyed `BLAKE3-256` Domain Prefixes
- `0x00`: Merkle tree leaf (`AZKPLF2`, `AZKPAX2`, `blake3_merkle_leaf`)
- `0x01`: Merkle tree internal node (`blake3_merkle_node`)
- `0x02`: Fiat–Shamir `Transcript` (`init`, `absorb_*`, `squeeze_*`, `squeeze_u64`, `derive_pow_seed`)
- `0x03`: 41-byte Fiat–Shamir PoW work hash (`0x03 || pow_seed[32B] || LE64(pow_nonce)`)
- `0x41` (`'A'`): ASCII commitment digest header (`"AZKP_PROD_CMDIG2"` in `PublicStaticCommitment::commitment_digest()`)

---

## 3. Per-Tree Layered Rate Parameters & Fixed-Depth `CapMerkleOpening`

In `ARCHZKP-PROD-V3`, each tree $t$ carries its own public `layout.rate_inv` (`8` for static `Tree 0`; `4` for online `Tree 1, 2, 3`, `T_bridge`, and `T_stage_b_mask`), which deterministically selects its per-tree query count `q_t` and cap depth `cap_t = min(regime.cap_depth_for_rate(layout.rate_inv), D_t)`:

| Tree Class | `layout.rate_inv` | `johnson` ($m=8$, `pow_bits=28`) | `ca` (`pow_bits=28`) | `d3` (`pow_bits=28`) |
| :--- | :---: | :---: | :---: | :---: |
| Static `Tree 0` | `8` | `q_t = 79`, `cap_t = 6`, `ood = 1` | `q_t = 130`, `cap_t = 7`, `ood = 0` | `q_t = 217`, `cap_t = 7`, `ood = 0` |
| Online `Tree 1..3`, `T_bridge`, `T_stage_b_mask` | `4` | `q_t = 119`, `cap_t = 6`, `ood = 1` | `q_t = 159`, `cap_t = 7`, `ood = 0` | `q_t = 262`, `cap_t = 8`, `ood = 0` |

```text
CapMerkleOpening(D, cap_t, q_t):
  cap_nodes[0 .. 2^cap_t - 1]                 : 32 * 2^cap_t bytes          (internal digests at depth cap_t)
  col_salts[0 .. q_t - 1]                     : 16 * q_t bytes              (16B salt per opened column)
  sibling_hashes[0 .. q_t * (D - cap_t) - 1]  : 32 * q_t * (D - cap_t) bytes
```
$$\text{Bytes}\bigl(\text{CapMerkleOpening}(D, \text{cap}_t, q_t)\bigr) \;=\; 32 \cdot 2^{\text{cap}_t} + q_t \cdot \bigl(16 + 32 (D - \text{cap}_t)\bigr)$$

---

## 4. `BAT-sigma` & Coset-Folded Recursive `16x CodeSwitch` PCS Proof (`V3`)

### 4.1 `RowMergeSumCheckProof`
For a tree with `log2_m_rows = log2(next_pow2(m_rows))`, `is_masked = has_mask_tree_in_session`, `has_row_sum_shown = (tree_idx < num_trees - 1)`:
```text
RowMergeSumCheckProof:
  [row_sum_shown : 24B ExtField]                   (present iff has_row_sum_shown)
  if log2_m_rows > 0:
    [hs : 24B ExtField]                            (present iff is_masked)
    round_evals[0 .. log2_m_rows - 1] : each 48B   (h(0) || h(2); h(1) = cur - h(0) omitted)
```

### 4.2 `CodeSwitchRoundProof` & Degree Progression
Starting from `(k_0, b_0) = (layout.k_msg, layout.b_tail)` (`L_0 = k_0 + b_0`, `n_0 = layout.rate_inv * k_0`), each recursive `16x` round `r` executes while `k_r > code_switch_base_limit` (`4096`) and `k_r / 16 >= max(q_t + 2, ceil(4096 / rate_inv))` (guaranteeing $n_{r+1} = \text{rate\_inv} \cdot k_{r+1} \ge 4096$ across every fold round for both static `1/8` and online `1/4` trees), updating:
$$k_{r+1} = k_r / 16, \qquad b_{r+1} = \lceil b_r / 16 \rceil, \qquad L_{r+1} = k_{r+1} + b_{r+1}, \qquad n_{r+1} = n_r / 16$$
For round `r` with `F = 16`, `logF = 4`, `D_next = log2(n_{r+1})`:
```text
CodeSwitchRoundProof:
  root                     : 32B Digest256                      (Merkle root of (F + 1)-row tree)
  fold_sc_evals[0..logF-1] : logF * 48B                         (h(0) || h(2); h(1) omitted)
  tau_r                    : 24B ExtField                       (<B^(r), q^(r+1)>)
  merkle                   : CapMerkleOpening(D_next, cap_t, q_t)
  opened_cols              : q_t * (F + 1) * 24B ExtField       (U_0..U_{F-1}, B^(r) per opened col)
```

### 4.3 `TreeOpeningProof` (Coset-Folded `base_poly` Length `l_base = k_base + b_base`)
For tree `t` with `R` code-switch rounds ending at `(k_base, b_base)` (`l_base = k_base + b_base`, e.g. `4097` on online trees after $\ge 2$ rounds), per-tree `(q_t, cap_t)` determined by `layout.rate_inv`, `S = layout.has_static_ood_anchor ? 1 : 0`, and `O = regime.num_ood_samples`:
```text
TreeOpeningProof:
  row_merge_sc             : RowMergeSumCheckProof
  b0_root                  : 32B Digest256
  [b0_static_ood           : S * 24B ExtField]                  (present iff S == 1; absorbed BEFORE lambda_init)
  [v0_claim                : 24B ExtField]                      (present iff t < num_trees - 1)
  [ood_evals[0 .. O - 1]   : O * 24B ExtField]                  (present iff O > 0; masked u_t^(0)(z_{ood,t}))
  rounds[0 .. R - 1]       : CodeSwitchRoundProof[r]
  base_poly[0 .. l_base-1] : l_base * 24B ExtField              (exact length l_base = k_base + b_base!)
  master_merkle            : CapMerkleOpening(D_0, cap_t, q_t)
  master_opened_cells      : q_t * m_rows * (is_ext ? 24 : 8) bytes
  [master_opened_periodic  : q_t * 24B ExtField]                (present iff has_periodic_mask)
  b0_merkle                : CapMerkleOpening(D_0, cap_t, q_t)
  b0_opened                : q_t * 24B ExtField
  [b1_opened               : q_t * 24B ExtField]                (present iff has_periodic_mask)
```

### 4.4 Top-Level `BatSigmaPcsProof`
```text
BatSigmaPcsProof:
  tau_init                 : 24B ExtField                       (sum_t <B_{0,t}, q_t> + <B_1, MC_all>)
  m_blind[0 .. K_zk - 1]   : K_zk * 24B ExtField                (0 bytes if no periodic-mask tree)
  pow_nonce                : 8B u64 LE                          (leading_zero_bits(BLAKE3-256(0x03 || pow_seed || LE64(pow_nonce))) >= pow_bits)
  tree_proofs[0 .. T - 1]  : TreeOpeningProof[t]
```

### 4.5 `PublicStaticCommitment` (`AZKPCM01`)
```text
PublicStaticCommitment:
  magic                     : "AZKPCM01" (8B)
  protocol_version          : u32_le(len) || "ARCHZKP-PROD-V3"
  tier_id                   : u32_le(len) || utf8_bytes
  regime                    : u8 (0 = CA_D2, 1 = STRICT_D3, 2 = JOHNSON_OOD)
  pow_bits                  : u32_le (<= 32)
  is_replica                : u8 (0 = master C_{M,0}, 1 = replica C_{M,j})
  max_openings              : u64_le (>= 1; >= 2 for replicas)
  tokenizer_digest          : 32B Digest256
  static_master_root        : 32B Digest256
  linked_master_digest      : 32B Digest256 (all-zero on C_{M,0}; C_{M,0}.commitment_digest() on C_{M,j})
  [static_ood_evals[0..M-1] : M_static * 24B ExtField] (present iff regime == JOHNSON_OOD)
```

---

## 5. Single-Request `InferenceProof` (`AZKPIN03`)

Single-request proofs use magic **`AZKPIN03`** and open all four trees `(Tree 0, Tree 1, Tree 2, Tree 3)` in one `BatSigmaPcsProof` with layered per-tree rates (`Tree 0`: `rate_inv = 8`, `q_0 = q_pcs`; `Tree 1..3`: `rate_inv = 4`, `q_t = online_q_pcs`) and coset-folded `base_poly` lengths `l_base = k_base + b_base`:

```text
InferenceProof (AZKPIN03):
  magic                     : "AZKPIN03" (8B)
  protocol_version          : u32_le(len) || "ARCHZKP-PROD-V3"
  tier_id                   : u32_le(len) || utf8_bytes
  regime                    : u8 (0 = CA_D2, 1 = STRICT_D3, 2 = JOHNSON_OOD)
  pow_bits                  : u32_le (<= 32)
  replica_max_openings      : u64_le
  B_V                       : u32_le
  prompt_len                : u32_le
  response_len              : u32_le
  online_pools_proof        : OnlinePoolsProof
      tree1_root            : 32B Digest256
      tree2_root            : 32B Digest256
      tree3_root            : 32B Digest256
      s_logit_bridge_shown  : 24B ExtField
      s_attn_diag_shown     : 24B ExtField
      zerochecks[0..23]     : 24 * ZeroCheckProof
      logups[0..9]          : 10 * LogUpGkrProof (LU[0..8] + unified LU[9] T_u16)
      lu_fn_proof           : LogUpStarProof (T_fn 2^19 pushforward GKR + 19-round eval SC)
      tree1_jagged_proof    : JaggedReductionProof (Tree 1 dense Sum-Check)
      pcs_proof             : BatSigmaPcsProof over (Tree 0 [rate_inv=8], Tree 1..3 [rate_inv=4])
```

Exact byte size is computed symbolically before allocation by `compute_symbolic_inference_bytes(tier, tok_dims, sdims, replica_max_openings, regime)`.

---

## 6. Direct `Batch = B` Aggregated `BatchInferenceProof` (`AZKPBT03`)

`BatchInferenceProof` (**`AZKPBT03`**) is a **single self-contained aggregated proof for the entire batch of $B \ge 1$ requests** (it is **NOT** split into $B$ standalone sub-proofs), enforcing $1 \le B \le \texttt{MAX\_BATCH\_INFER\_SIZE\_JOHNSON} = 256$ for 128-bit production `--regime=johnson` and $1 \le B \le \texttt{MAX\_BATCH\_INFER\_SIZE} = 65{,}536$ for `--regime=ca`, `--regime=d3`, and `--fast-test`. Each request $b \in [0, B)$ has its own Stage-A online IOP + `(Tree 1^(b), Tree 2^(b), Tree 3^(b), T_bridge)` PCS opening and bridge-masked scalar `shown_0[b]`, while all $B$ requests share **one** Stage-B `BatSigmaPcsProof` opening `(Tree 0, T_bridge, T_stage_b_mask)` (folding the $B$ claims via univariate powers $\chi^b$ inside `BatSigmaPcsSession`, amortizing static `Tree 0` opening size, preserving 0-bit ZK on `Tree 0`'s Row-Merge SumCheck and `row_sum_shown` even at `B = 1`, and consuming only `1` `ModelVault` quota unit).

### 6.1 Exact Binary Wire Layout (`AZKPBT03`)

```text
BatchInferenceProof (AZKPBT03):
  // ---- Batch Header ----
  magic                     : "AZKPBT03" (8B)
  protocol_version          : u32_le(len) || "ARCHZKP-PROD-V3"
  tier_id                   : u32_le(len) || utf8_bytes
  regime                    : u8 (0 = CA_D2, 1 = STRICT_D3, 2 = JOHNSON_OOD)
  pow_bits                  : u32_le (<= 32)
  replica_max_openings      : u64_le
  B_V                       : u32_le
  batch_size                : u32_le (1 <= B <= 256 for 128-bit JOHNSON_OOD; 1 <= B <= 65536 otherwise)
  req_dims[0 .. B - 1]      : B * (prompt_len: u32_le || response_len: u32_le)   // 8 * B bytes
  t_bridge_root             : 32B Digest256                                      // 1-row ExtField bridge tree (rate_inv=4)
  [t_bridge_static_ood      : 24B ExtField]                                      // present iff num_ood_samples > 0 (JOHNSON_OOD); pins T_bridge across all B+1 openings
  stage_b_mask_root         : 32B Digest256                                      // 1-element periodic-mask carrier tree (rate_inv=4, periodic_mask=true)

  // ---- Stage A: B Per-Request Online Proof Payloads + Bridge-Masked Scalars ----
  stage_a[0 .. B - 1]:
    tree1_root              : 32B Digest256
    tree2_root              : 32B Digest256
    tree3_root              : 32B Digest256
    s_logit_bridge_shown    : 24B ExtField
    s_attn_diag_shown       : 24B ExtField
    zerochecks[0..23]       : 24 * ZeroCheckProof (for sdims[b])
    logups[0..9]            : 10 * LogUpGkrProof  (for sdims[b])
    lu_fn_proof             : LogUpStarProof      (for sdims[b])
    tree1_jagged_proof      : JaggedReductionProof (Tree 1^(b) dense SC)
    shown_0                 : 24B ExtField        (S_0^(b) + M_bridge[b])
    online_pcs_proof        : BatSigmaPcsProof over (Tree 1^(b), Tree 2^(b), Tree 3^(b), T_bridge)
                              // All 4 trees at online_rs_rate_inv = 4 (q_t = online_q_pcs, cap_t = online_cap_depth)
                              // T_bridge carries b0_static_ood (24B) inside its TreeOpeningProof iff num_ood_samples > 0

  // ---- Stage B: Single Shared Static + Bridge + Periodic-Mask Opening ----
  stage_b_pcs_proof         : BatSigmaPcsProof over (Tree 0 [rate_inv=8], T_bridge [rate_inv=4], T_stage_b_mask [rate_inv=4, periodic_mask=true])
                              // BatSigmaPcsSession folds all B claims via univariate powers chi^b:
                              //   sum_{b=0}^{B-1} chi^b * (S_0^(b) + M_bridge[b] - shown_0[b]) == 0
                              // T_bridge carries b0_static_ood (24B) iff num_ood_samples > 0
                              // T_stage_b_mask supplies the periodic mask bank so Tree 0 Row-Merge SC & row_sum_shown have 0-bit ZK leakage even at B = 1
```

### 6.2 Symbolic Byte-Exact Manifest Formula (`compute_symbolic_batch_inference_bytes`)

Let:
- $H_{\text{hdr}}(B, \text{tier\_id}, \text{regime}) = 8 + (4 + 15) + (4 + |\text{tier\_id}|) + 1 + 4 + 8 + 4 + 4 + 8B + 32 + (24 \text{ if } \text{num\_ood\_samples} > 0 \text{ else } 0) + 32 = 116 + |\text{tier\_id}| + 8B + 24 \cdot \mathbf{1}[\text{num\_ood\_samples} > 0]$ bytes.
- $L_{\text{bridge}}(B, \text{regime})$ be the deterministic `JointMatrixLayout` of the 1-row `ExtField` bridge tree `T_bridge` (`tree_id = 4`, `m_rows = 1`, `is_ext = true`, `rate_inv = 4`, `has_static_ood_anchor = (num_ood_samples > 0)`, `k_data = max(64, next_pow2(B))`, `b_tail = (B + 1) * (online_q_pcs + num_ood_samples) + (has_static_ood_anchor ? 3 * num_ood_samples : 0)`, and `k_msg >= max(k_data, next_pow2(b_tail))` scaled to satisfy proximity soundness at `online_q_pcs`).
- $L_{\text{mask},B}(\text{regime})$ be the deterministic `JointMatrixLayout` of the tiny 1-element periodic-mask carrier tree `T_stage_b_mask` (`build_batch_stage_b_mask_layout(regime)`, `tree_id = 5`, `rate_inv = 4`, `has_periodic_mask = true`).
- $L_0(\text{tier}, \text{tok\_dims}, \text{replica\_max\_openings}, \text{regime})$ be the deterministic static `Tree 0` layout (`rate_inv = 8`, `has_static_ood_anchor = (num_ood_samples > 0)`).
- $L_{1..3}^{(b)}(\text{tier}, \text{tok\_dims}, \text{sdims}[b], \text{regime})$ be the deterministic online layouts (`rate_inv = 4`) for request $b$.
- $\mathrm{Bytes}_{\text{IOP}}^{(b)}$ be the exact symbolic byte size of the 3 roots (`96B`) + 2 masked scalars (`s_logit_bridge_shown`, `s_attn_diag_shown`, `48B`) + 24 `ZeroCheckProof`s + 10 `LogUpGkrProof`s + `lu_fn_proof` (`LogUpStarProof`) + `tree1_jagged_proof` (`JaggedReductionProof`) for `sdims[b]`.
- $\mathrm{Bytes}_{\text{PCS}}(\mathcal{L}, \text{regime})$ be the exact symbolic byte size of `BatSigmaPcsProof` over tree layout tuple $\mathcal{L}$ (which automatically includes `TreeOpeningProof::b0_static_ood` (24B) for each anchored tree `Tree 0` and `T_bridge` when `num_ood_samples > 0`).

Then the exact wire length of `BatchInferenceProof` is:
$$\mathrm{compute\_symbolic\_batch\_inference\_bytes}\bigl(\text{tier}, \text{tok\_dims}, \text{sdims}[0..B-1], \text{replica\_max\_openings}, \text{regime}\bigr)$$
$$=\; H_{\text{hdr}}(B, \text{tier\_id}, \text{regime}) \;+\; \sum_{b=0}^{B-1} \Bigl(\mathrm{Bytes}_{\text{IOP}}^{(b)} \;+\; 24 \;+\; \mathrm{Bytes}_{\text{PCS}}\bigl(\{L_1^{(b)}, L_2^{(b)}, L_3^{(b)}, L_{\text{bridge}}\}, \text{regime}\bigr)\Bigr) \;+\; \mathrm{Bytes}_{\text{PCS}}\bigl(\{L_0, L_{\text{bridge}}, L_{\text{mask},B}\}, \text{regime}\bigr)$$

**Zero Architecture Leakage**: Every term in `compute_symbolic_batch_inference_bytes` depends **exclusively** on the public tuple `(tier, tok_dims, sdims[0..B-1], replica_max_openings, regime)`. Two distinct private models (e.g. `Llama-3.1-8B` vs. `Qwen3-8B` vs. `Mistral-7B`) compiled into the same tier produce **byte-for-byte identical** proof sizes for both `AZKPIN03` and `AZKPBT03` (`0-bit` architectural leakage).

---

## 7. 32-Byte PRF Seed `ModelVault` On-Disk Persistence Format (`V3`)

Stored inside a non-symlink vault directory (`0700` on POSIX) as two atomically renamed regular files (`0600` POSIX-`fsync`ed with `.vault.lock` `flock` on POSIX; exclusive `CreateFileW` + `LockFileEx` interprocess lock on Windows):
- `vault_header.bin`: magic `"AZKPVLT2"` (8B), `prf_seed` (32B), `tier_id`, `regime`, `pow_bits`, `max_queries`, `cap_depth`, `root` (32B), `cap_nodes` (`2^cap_depth * 32B`), and 32B keyed `BLAKE3-256(key=prf_seed, "AZKP_VLT_HMAC2" || preceding_bytes)`.
- `quota_state.bin` (88 bytes fixed, rewritten atomically pre-prove; decremented by **1** per single-request `AZKPIN03` proof OR per entire `Batch = B` `AZKPBT03` proof!): magic `"AZKPQTA2"` (8B), `used_queries` (8B), `max_queries` (8B), `root` (32B), and 32B keyed `BLAKE3-256(key=prf_seed, "AZKP_VLT_QMAC2" || preceding_56_bytes)`.

---

## 8. Production Proof-Size Budgets (`ARCHZKP-PROD-V3`, `8B`, `T = 128`, `pow_bits = 28`)

| Scenario (`--regime=johnson`, $m=8$, `pow_bits = 28`) | Static `Tree 0` Opening (`1/8`, `q=79`) | Online `Tree 1..3` + `T_bridge` (`1/4`, `q=119`) | IOP Sum-Checks | Average Proof Size / Request |
| :--- | :---: | :---: | :---: | :---: |
| **`8B, T=128, Batch=1` (`AZKPIN03`)** | `~0.99 MiB` | `~2.75 MiB` | `~0.16 MiB` | **`~3.90 MiB / req`** |
| **`8B, T=128, Batch=32` (`AZKPBT03`)** | `~0.03 MiB / req` *(shared 1×)* | `~2.91 MiB / req` | `~0.16 MiB / req` | **`~3.10 MiB / req`** |
| **`8B, T=256, Batch=16` (`AZKPBT03`)** | `~0.06 MiB / req` *(shared 1×)* | `~3.02 MiB / req` | `~0.17 MiB / req` | **`~3.25 MiB / req`** |
