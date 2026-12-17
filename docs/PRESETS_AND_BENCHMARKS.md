# `archzkp` Preset Hyperparameters & Five-Stage H100 Benchmarks

## 1. Preset Hyperparameters

### 1.1 Six Container Presets (`TierConfig`)

All pool capacities (`S_cap`..`B_emb_max`) are powers of two; `F_max = 65536 / D`, `C_norm_max = 32768 / D`.

| Preset | `S_cap` | `D` | `R_cap` | `I_mm` | `N_lin` | `B_norm` | `G_norm` | `B_swiglu` | `B_rope` | `B_attn` | `B_emb_max` | `T_max` | `Q_rep_default` | `.azkp_model` | Target Models |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TINY`** | `128` | `16` | `2,048` | `2,048` | `128` | `32` | `32` | `32` | `16` | `8` | `16` | `256` | `64` | `1.55 MiB` | `archzkp-toy` parity & synthetic fixtures |
| **`SMALL`** | `512` | `16` | `2,048` | `2,048` | `512` | `128` | `128` | `64` | `64` | `64` | `16` | `512` | `256` | `1.60 MiB` | `karpathy/tinyllamas` (`stories260K.bin`) |
| **`0.5B`** | `8,192` | `128` | `65,536` | `65,536` | `8,192` | `2,048` | `2,048` | `1,024` | `1,024` | `512` | `32` | `262,144` | `4,096` | `3.01 GiB` | `SmolLM2-135M/360M`, `Qwen2.5-0.5B`, `Qwen3-0.6B` |
| **`1.5B`** | `16,384` | `128` | `131,072` | `131,072` | `8,192` | `2,048` | `2,048` | `2,048` | `1,024` | `512` | `32` | `262,144` | `4,096` | `6.01 GiB` | `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Qwen3-1.7B` |
| **`3B`** | `16,384` | `128` | `262,144` | `262,144` | `16,384` | `2,048` | `2,048` | `4,096` | `2,048` | `1,024` | `32` | `262,144` | `4,096` | `12.01 GiB` | `Qwen2.5-3B`, `Llama-3.2-3B`, `Ministral-3-3B` |
| **`8B`** | `32,768` | `128` | `524,288` | `524,288` | `16,384` | `4,096` | `4,096` | `8,192` | `2,048` | `2,048` | `64` | `262,144` | `4,096` | `24.02 GiB` | `Qwen3-4B/8B`, `Qwen2.5-7B`, `Llama-2-7B / 3.1-8B`, `Mistral-7B`, `Ministral-8B` |

### 1.2 Protocol, Arithmetic & PCS Regime Hyperparameters (`RegimeParams`)

Fixed parameters: Goldilocks $P = 2^{64} - 2^{32} + 1$, $\mathbb{E} = \mathbb{F}_P[v]/(v^3 - 2)$, `BLAKE3-256`, saturating `Q12.12` (`int20` weights, `int24` biases/activations), `T_u16` ($2^{16}$), `T_fn` ($3 \cdot 2^{16}$), RS rate $\rho = 1/8$ (`rs_rate_inv = 8`), `code_switch_fold = 16`, `code_switch_base_limit = 4,096`, `periodic_mask_n_zk = 8,192`, default `pow_bits = 28` (128-bit concrete ROM security).

| `--regime` | Proximity $\delta$ | `q_pcs` (`pow=28`) | `cap_depth` ($h$) | `num_ood_samples` | Blinding Slots / Opening |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`johnson`** *(default V2)* | $1 - 1.05\sqrt{1/8} \approx 0.6288$ | `75` | `6` | `1` | `76` (`+3` static anchor slots) |
| **`ca`** | $(1 - \rho)/2 = 0.4375$ | `128` | `7` | `0` | `128` |
| **`d3`** | $(1 - \rho)/3 \approx 0.2917$ | `214` | `7` | `0` | `214` |

---

## 2. Six-Preset × Five-Stage Benchmarks (Single NVIDIA H100 80GB)

Environment: single **NVIDIA H100 80GB HBM3**, 48-core Xeon Platinum 8468 (`OMP_NUM_THREADS=48`), `256 GiB` RAM, `--regime johnson --pow-bits 28`.
- **Five Stages**: **`1. Setup`** (register model) $\to$ **`2. Link`** (rolling replica commitment) $\to$ **`3. Infer`** (greedy `Q12.12` decode) $\to$ **`4. Prove`** (online ZK proof) $\to$ **`5. Verify`** (pure CPU verification: **`0 GiB` VRAM, `0.11 GiB` RAM** across all cases).
- `prove_s` / `ms` is in-process core execution time; values in parentheses (`wall`) are full cold-start CLI subprocess wall times.

### 2.1 Stage `1. Setup`, Stage `2. Link`, and Stage `5. Verify (Setup / Link)`

| Preset (Model, `.azkp_model`) | Stage | Core `prove_s` (`wall`) | Commitment / Proof Size | Peak VRAM | Peak RAM | `5. Verify` (`wall`) / VRAM / RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`TINY`** (`1.55 MiB`) | `1. Setup` | **`0.52 s`** (`1.08 s`) | `\|C_M\| = 985 B`, `0.99 MiB` | `0.67 GiB` | `0.39 GiB` | **`45.6 ms`** (`488 ms`) / `0` / `0.11 GiB` |
| **`TINY`** | `2. Link` | **`0.32 s`** (`0.89 s`) | `\|C_R\| = 985 B`, `0.67 MiB` | `0.58 GiB` | `0.31 GiB` | **`6.6 ms`** (`323 ms`) / `0` / `0.11 GiB` |
| **`SMALL`** (`1.60 MiB`) | `1. Setup` | **`0.53 s`** (`1.07 s`) | `\|C_M\| = 1,010 B`, `1.11 MiB` | `0.84 GiB` | `0.41 GiB` | **`52.1 ms`** (`438 ms`) / `0` / `0.11 GiB` |
| **`SMALL`** | `2. Link` | **`0.29 s`** (`0.86 s`) | `\|C_R\| = 1,010 B`, `0.77 MiB` | `0.84 GiB` | `0.34 GiB` | **`8.0 ms`** (`367 ms`) / `0` / `0.11 GiB` |
| **`0.5B`** (`Qwen3-0.6B`, `3.01 GiB`) | `1. Setup` | **`6.47 s`** (`7.05 s`) | `\|C_M\| = 12,505 B`, `2.52 MiB` | `57.72 GiB` | `3.35 GiB` | **`79.3 ms`** (`443 ms`) / `0` / `0.11 GiB` |
| **`0.5B`** | `2. Link` | **`3.19 s`** (`3.70 s`) | `\|C_R\| = 12,505 B`, `1.48 MiB` | `27.11 GiB` | `3.33 GiB` | **`8.6 ms`** (`339 ms`) / `0` / `0.11 GiB` |
| **`1.5B`** (`Qwen3-1.7B`, `6.01 GiB`) | `1. Setup` | **`11.29 s`** (`11.87 s`) | `\|C_M\| = 12,481 B`, `2.64 MiB` | `69.54 GiB` | `6.40 GiB` | **`81.3 ms`** (`438 ms`) / `0` / `0.11 GiB` |
| **`1.5B`** | `2. Link` | **`6.10 s`** (`6.65 s`) | `\|C_R\| = 12,481 B`, `1.55 MiB` | `53.61 GiB` | `6.41 GiB` | **`10.1 ms`** (`344 ms`) / `0` / `0.11 GiB` |
| **`3B`** (`Qwen2.5-3B`, `12.01 GiB`) | `1. Setup` | **`22.53 s`** (`23.09 s`) | `\|C_M\| = 12,479 B`, `3.03 MiB` | `76.74 GiB` | `12.44 GiB` | **`86.2 ms`** (`502 ms`) / `0` / `0.11 GiB` |
| **`3B`** | `2. Link` | **`11.91 s`** (`12.41 s`) | `\|C_R\| = 12,479 B`, `1.66 MiB` | `71.59 GiB` | `12.43 GiB` | **`10.7 ms`** (`316 ms`) / `0` / `0.11 GiB` |
| **`8B`** (`Qwen3-8B`, `24.02 GiB`) | `1. Setup` | **`53.86 s`** (`54.42 s`) | `\|C_M\| = 24,767 B`, `3.97 MiB` | `75.57 GiB` | `26.37 GiB` | **`93.4 ms`** (`468 ms`) / `0` / `0.11 GiB` |
| **`8B`** | `2. Link` | **`16.57 s`** (`17.11 s`) | `\|C_R\| = 24,767 B`, `2.25 MiB` | `71.60 GiB` | `24.47 GiB` | **`12.5 ms`** (`319 ms`) / `0` / `0.11 GiB` |

### 2.2 Stage `3. Infer`, Stage `4. Prove`, and Stage `5. Verify (Infer)`

| Preset | `P:R` (`T`) | `3. Infer` Speed (`tok/s`, `wall`) | `3. Infer` VRAM / RAM | `4. Prove` `prove_s` (`T/prove_s`, `wall`) | `4. Prove` Size `\|\pi\|` | `4. Prove` Peak VRAM | `4. Prove` Peak RAM | `5. Verify` (`wall`) / VRAM / RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TINY`** | `4:12` (`T=16`) | `1.01 ms` (`11,881 tok/s`, `0.88 s`) | `0.52 / 0.14 GiB` | **`0.41 s`** (`38.78 tok/s`, `1.18 s`) | `1.05 MiB` | `0.76 GiB` | `0.54 GiB` | **`41.7 ms`** (`448 ms`) / `0` / `0.11 GiB` |
| **`SMALL`** | `16:48` (`T=64`) | `3.94 ms` (`12,183 tok/s`, `0.70 s`) | `0.52 / 0.14 GiB` | **`0.54 s`** (`119.15 tok/s`, `1.27 s`) | `1.43 MiB` | `4.68 GiB` | `0.51 GiB` | **`51.2 ms`** (`379 ms`) / `0` / `0.11 GiB` |
| **`SMALL`** | `64:192` (`T=256`) | `18.38 ms` (`10,446 tok/s`, `0.78 s`) | `0.51 / 0.14 GiB` | **`0.85 s`** (`299.51 tok/s`, `1.69 s`) | `1.51 MiB` | `18.94 GiB` | `0.55 GiB` | **`55.3 ms`** (`416 ms`) / `0` / `0.11 GiB` |
| **`0.5B`** | `4:12` (`T=16`) | `32.90 ms` (`364.7 tok/s`, `0.96 s`) | `3.78 / 3.23 GiB` | **`2.09 s`** (`7.65 tok/s`, `3.70 s`) | `2.18 MiB` | `45.49 GiB` | `4.49 GiB` | **`72.9 ms`** (`468 ms`) / `0` / `0.11 GiB` |
| **`0.5B`** | `48:16` (`T=64`) | `50.20 ms` (`318.7 tok/s`, `0.95 s`) | `3.78 / 3.23 GiB` | **`4.71 s`** (`13.59 tok/s`, `6.46 s`) | `2.32 MiB` | `71.49 GiB` | `5.35 GiB` | **`75.7 ms`** (`426 ms`) / `0` / `0.11 GiB` |
| **`0.5B`** | `96:32` (`T=128`) | `103.83 ms` (`308.2 tok/s`, `1.15 s`) | `4.03 / 3.23 GiB` | **`11.48 s`** (`11.15 tok/s`, `13.25 s`) | `2.68 MiB` | `77.25 GiB` | `24.36 GiB` | **`83.5 ms`** (`438 ms`) / `0` / `0.11 GiB` |
| **`0.5B`** | `192:64` (`T=256`) | `231.13 ms` (`276.9 tok/s`, `1.19 s`) | `4.53 / 3.22 GiB` | **`20.70 s`** (`12.37 tok/s`, `22.80 s`) | `2.78 MiB` | `76.93 GiB` | `24.81 GiB` | **`86.6 ms`** (`430 ms`) / `0` / `0.11 GiB` |
| **`1.5B`** | `4:12` (`T=16`) | `54.97 ms` (`218.3 tok/s`, `1.17 s`) | `7.03 / 6.25 GiB` | **`2.49 s`** (`6.43 tok/s`, `4.48 s`) | `2.27 MiB` | `48.66 GiB` | `8.19 GiB` | **`74.9 ms`** (`431 ms`) / `0` / `0.11 GiB` |
| **`1.5B`** | `48:16` (`T=64`) | `82.86 ms` (`193.1 tok/s`, `1.16 s`) | `7.03 / 6.25 GiB` | **`5.66 s`** (`11.31 tok/s`, `7.79 s`) | `2.42 MiB` | `70.10 GiB` | `9.30 GiB` | **`77.5 ms`** (`421 ms`) / `0` / `0.11 GiB` |
| **`1.5B`** | `96:32` (`T=128`) | `166.14 ms` (`192.6 tok/s`, `1.22 s`) | `7.53 / 6.25 GiB` | **`12.92 s`** (`9.91 tok/s`, `15.20 s`) | `2.77 MiB` | `76.18 GiB` | `27.76 GiB` | **`84.7 ms`** (`475 ms`) / `0` / `0.11 GiB` |
| **`1.5B`** | `192:64` (`T=256`) | `355.79 ms` (`179.9 tok/s`, `1.39 s`) | `8.53 / 6.25 GiB` | **`23.27 s`** (`11.00 tok/s`, `25.89 s`) | `2.90 MiB` | `78.02 GiB` | `29.79 GiB` | **`90.2 ms`** (`507 ms`) / `0` / `0.11 GiB` |
| **`3B`** | `4:12` (`T=16`) | `80.06 ms` (`149.9 tok/s`, `1.45 s`) | `13.04 / 12.23 GiB` | **`4.80 s`** (`3.33 tok/s`, `7.81 s`) | `2.51 MiB` | `73.19 GiB` | `17.94 GiB` | **`78.3 ms`** (`480 ms`) / `0` / `0.11 GiB` |
| **`3B`** | `48:16` (`T=64`) | `122.51 ms` (`130.6 tok/s`, `1.40 s`) | `13.04 / 12.23 GiB` | **`13.36 s`** (`4.79 tok/s`, `16.47 s`) | `2.94 MiB` | `74.70 GiB` | `50.97 GiB` | **`86.2 ms`** (`490 ms`) / `0` / `0.11 GiB` |
| **`3B`** | `96:32` (`T=128`) | `244.02 ms` (`131.1 tok/s`, `1.53 s`) | `13.54 / 12.23 GiB` | **`22.78 s`** (`5.62 tok/s`, `26.17 s`) | `3.04 MiB` | `77.27 GiB` | `52.82 GiB` | **`90.7 ms`** (`419 ms`) / `0` / `0.11 GiB` |
| **`8B`** | `4:12` (`T=16`) | `156.81 ms` (`76.5 tok/s`, `2.08 s`) | `25.54 / 24.27 GiB` | **`7.47 s`** (`2.14 tok/s`, `12.39 s`) | `3.30 MiB` | `77.40 GiB` | `36.30 GiB` | **`83.9 ms`** (`458 ms`) / `0` / `0.11 GiB` |
| **`8B`** | `48:16` (`T=64`) | `232.36 ms` (`68.9 tok/s`, `2.19 s`) | `25.54 / 24.27 GiB` | **`18.86 s`** (`3.39 tok/s`, `23.93 s`) | `3.35 MiB` | `77.46 GiB` | `71.15 GiB` | **`87.6 ms`** (`427 ms`) / `0` / `0.11 GiB` |
| **`8B`** | `96:32` (`T=128`) | `467.04 ms` (`68.5 tok/s`, `2.32 s`) | `26.54 / 24.27 GiB` | **`42.57 s`** (`3.01 tok/s`, `47.86 s`) | `3.48 MiB` | `74.79 GiB` | `105.13 GiB` | **`94.1 ms`** (`498 ms`) / `0` / `0.11 GiB` |
