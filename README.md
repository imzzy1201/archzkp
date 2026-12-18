# `archzkp` — 128-Bit Production Zero-Knowledge Architecture-Hiding LLM Inference System (`ARCHZKP-PROD-V3`)

Production-scale **C++20 / CUDA (`sm_90a` H100)** prover, verifier, and decoupled `INT8 Tensor Core` (`Q12.12`) inference engine for **Blind Tile-Bus Zero-Knowledge Architecture-Hiding Dense LLM Inference** with **Coset-Folded Tail Blinding**, **Layered `1/8` Static + `1/4` Online RS Rates**, **`InPlaceOneSlotCv` GPU Half-Merkle & Persistent Arena**, **`sm_90a` INT8 IMMA PCS / AuthFold / Jagged**, **Idle-Slot Precomputation/Skipping**, and **Direct `Batch = B` Aggregated Proving (`AZKPBT03`)**.

- **Preset Hyperparameters & Five-Stage H100 Benchmarks**: [`docs/PRESETS_AND_BENCHMARKS.md`](docs/PRESETS_AND_BENCHMARKS.md)
- **Wire Format / Soundness / Design**: [`docs/WIRE_FORMAT.md`](docs/WIRE_FORMAT.md) · [`docs/SOUNDNESS_ACCOUNTING.md`](docs/SOUNDNESS_ACCOUNTING.md) · [`docs/PRODUCTION_PLAN.md`](docs/PRODUCTION_PLAN.md)

---

## 1. Six Container Presets (`TierConfig`)

| Preset | `S_cap` | `D` | `R_cap` = `I_mm` | `N_lin` | `B_norm` = `G_norm` | `B_swiglu` | `B_rope` | `B_attn` | `B_emb_max` | `T_max` | `Q_rep_default` | `.azkp_model` | Target Models |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TINY`** | `128` | `16` | `2,048` | `128` | `32` | `32` | `16` | `8` | `16` | `256` | `64` | `1.55 MiB` | `archzkp-toy` parity & synthetic fixtures |
| **`SMALL`** | `512` | `16` | `2,048` | `512` | `128` | `64` | `64` | `64` | `16` | `512` | `256` | `1.60 MiB` | `karpathy/tinyllamas` (`stories260K.bin`) |
| **`0.5B`** | `8,192` | `128` | `65,536` | `8,192` | `2,048` | `1,024` | `1,024` | `512` | `32` | `262,144` | `4,096` | `3.01 GiB` | `SmolLM2-135M/360M`, `Qwen2.5-0.5B`, `Qwen3-0.6B` |
| **`1.5B`** | `16,384` | `128` | `131,072` | `8,192` | `2,048` | `2,048` | `1,024` | `512` | `32` | `262,144` | `4,096` | `6.01 GiB` | `Llama-3.2-1B`, `Qwen2.5-1.5B`, `Qwen3-1.7B` |
| **`3B`** | `16,384` | `128` | `262,144` | `16,384` | `2,048` | `4,096` | `2,048` | `1,024` | `32` | `262,144` | `4,096` | `12.01 GiB` | `Qwen2.5-3B`, `Llama-3.2-3B`, `Ministral-3-3B` |
| **`8B`** | `32,768` | `128` | `524,288` | `16,384` | `4,096` | `8,192` | `2,048` | `2,048` | `64` | `262,144` | `4,096` | `24.02 GiB` | `Qwen3-4B/8B`, `Qwen2.5-7B`, `Llama-2-7B / 3.1-8B`, `Mistral-7B`, `Ministral-8B` |

---

## 2. Five-Stage Single-H100 Benchmarks (`--regime johnson --pow-bits 28`, `--gpu-arena`)

Single **NVIDIA H100 80GB HBM3** (`ARCHZKP_RESERVE_H100_80G=1`). Core time is shown first; parentheses (`wall`) include cold CLI startup & file I/O.

### 2.1 `1. Setup`, `2. Link`, and `5. Verify (Setup / Link)`

| Preset (Model, `.azkp_model`) | Stage | Core `prove_s` (`wall`) | Commitment / Proof Size | Peak VRAM | Peak RAM | `5. Verify` (`wall`) / VRAM / RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`TINY`** (`1.55 MiB`) | `1. Setup` | **`0.65 s`** (`2.07 s`) | `\|C_M\| = 985 B`, `1.04 MiB` | `0.59 GiB` | `0.42 GiB` | **`46.4 ms`** (`1,018 ms`) / `0` / `0.14 GiB` |
| **`TINY`** | `2. Link` | **`0.41 s`** (`1.57 s`) | `\|C_R\| = 985 B`, `0.81 MiB` | `0.58 GiB` | `0.34 GiB` | **`8.3 ms`** (`761 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** (`1.60 MiB`) | `1. Setup` | **`0.67 s`** (`1.85 s`) | `\|C_M\| = 1,010 B`, `1.09 MiB` | `0.84 GiB` | `0.39 GiB` | **`50.8 ms`** (`884 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** | `2. Link` | **`0.37 s`** (`1.35 s`) | `\|C_R\| = 1,010 B`, `0.79 MiB` | `0.84 GiB` | `0.33 GiB` | **`6.6 ms`** (`870 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** (`Qwen3-0.6B`, `3.01 GiB`) | `1. Setup` | **`7.29 s`** (`8.58 s`) | `\|C_M\| = 12,505 B`, `2.55 MiB` | `55.72 GiB` | `3.41 GiB` | **`78.3 ms`** (`967 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `2. Link` | **`3.61 s`** (`4.57 s`) | `\|C_R\| = 12,505 B`, `1.54 MiB` | `19.19 GiB` | `3.33 GiB` | **`8.8 ms`** (`826 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** (`Qwen3-1.7B`, `6.01 GiB`) | `1. Setup` | **`14.02 s`** (`15.24 s`) | `\|C_M\| = 12,481 B`, `2.60 MiB` | `60.73 GiB` | `6.41 GiB` | **`80.4 ms`** (`956 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `2. Link` | **`4.19 s`** (`5.21 s`) | `\|C_R\| = 12,481 B`, `1.54 MiB` | `22.69 GiB` | `6.32 GiB` | **`8.8 ms`** (`878 ms`) / `0` / `0.14 GiB` |
| **`3B`** (`Qwen2.5-3B`, `12.01 GiB`) | `1. Setup` | **`27.96 s`** (`29.32 s`) | `\|C_M\| = 12,479 B`, `3.00 MiB` | `68.74 GiB` | `12.47 GiB` | **`85.4 ms`** (`1,148 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `2. Link` | **`7.83 s`** (`8.95 s`) | `\|C_R\| = 12,479 B`, `1.61 MiB` | `44.71 GiB` | `12.42 GiB` | **`9.6 ms`** (`874 ms`) / `0` / `0.14 GiB` |
| **`8B`** (`Qwen3-8B`, `24.02 GiB`) | `1. Setup` | **`66.75 s`** (`68.19 s`) | `\|C_M\| = 24,767 B`, `3.98 MiB` | `64.63 GiB` | `24.51 GiB` | **`92.7 ms`** (`1,036 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `2. Link` | **`15.96 s`** (`19.05 s`) | `\|C_R\| = 24,767 B`, `2.23 MiB` | `58.72 GiB` | `24.40 GiB` | **`11.5 ms`** (`840 ms`) / `0` / `0.14 GiB` |

### 2.2 `3. Infer`, `4. Prove` (`B = 1`, `T = 16..1024`), and `5. Verify (Infer)`

| Preset | `P:R` (`T`) | `3. Infer` Speed (`tok/s`, `wall`) | `3. Infer` VRAM / RAM | `4. Prove` `prove_s` (`T/prove_s`, `wall`) | `4. Prove` Size `\|\pi\|` | `4. Prove` Peak VRAM | `4. Prove` Peak RAM | `5. Verify` (`wall`) / VRAM / RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TINY`** | `4:12` (`T=16`) | `1.00 ms` (`12,371 tok/s`, `1.48 s`) | `0.52 / 0.14 GiB` | **`0.39 s`** (`40.94 tok/s`, `2.00 s`) | `1.31 MiB` | `0.78 GiB` | `0.59 GiB` | **`45.1 ms`** (`922 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** | `16:48` (`T=64`) | `3.83 ms` (`12,533 tok/s`, `1.28 s`) | `0.52 / 0.14 GiB` | **`0.51 s`** (`124.31 tok/s`, `1.75 s`) | `1.66 MiB` | `1.93 GiB` | `0.62 GiB` | **`52.6 ms`** (`915 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** | `64:192` (`T=256`) | `18.20 ms` (`10,549 tok/s`, `1.51 s`) | `0.52 / 0.14 GiB` | **`0.67 s`** (`379.95 tok/s`, `2.01 s`) | `1.82 MiB` | `5.70 GiB` | `0.90 GiB` | **`58.1 ms`** (`976 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `4:12` (`T=16`) | `32.72 ms` (`366.7 tok/s`, `1.57 s`) | `3.78 / 3.26 GiB` | **`1.52 s`** (`10.49 tok/s`, `3.90 s`) | `2.65 MiB` | `28.71 GiB` | `4.78 GiB` | **`76.8 ms`** (`987 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `48:16` (`T=64`) | `50.05 ms` (`319.7 tok/s`, `1.66 s`) | `3.78 / 3.26 GiB` | **`2.66 s`** (`24.08 tok/s`, `5.09 s`) | `2.81 MiB` | `40.39 GiB` | `6.11 GiB` | **`79.4 ms`** (`992 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `96:32` (`T=128`) | `103.63 ms` (`308.8 tok/s`, `1.57 s`) | `4.03 / 3.26 GiB` | **`4.13 s`** (`30.97 tok/s`, `6.85 s`) | `3.32 MiB` | `69.78 GiB` | `8.15 GiB` | **`86.3 ms`** (`994 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `192:64` (`T=256`) | `230.88 ms` (`277.2 tok/s`, `1.98 s`) | `4.53 / 3.25 GiB` | **`7.33 s`** (`34.94 tok/s`, `10.07 s`) | `3.45 MiB` | `66.74 GiB` | `12.97 GiB` | **`91.1 ms`** (`914 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `480:32` (`T=512`) | `167.71 ms` (`190.8 tok/s`, `1.77 s`) | `5.53 / 3.25 GiB` | **`14.87 s`** (`34.44 tok/s`, `18.29 s`) | `3.52 MiB` | `72.74 GiB` | `23.99 GiB` | **`98.4 ms`** (`955 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `992:32` (`T=1024`) | `273.74 ms` (`116.9 tok/s`, `2.03 s`) | `7.53 / 3.25 GiB` | **`49.63 s`** (`20.63 tok/s`, `54.30 s`) | `4.76 MiB` | `77.67 GiB` | `87.06 GiB` | **`128.6 ms`** (`1,006 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `4:12` (`T=16`) | `54.69 ms` (`219.4 tok/s`, `1.63 s`) | `7.03 / 6.25 GiB` | **`1.59 s`** (`10.08 tok/s`, `4.79 s`) | `2.82 MiB` | `35.85 GiB` | `8.44 GiB` | **`79.7 ms`** (`1,079 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `48:16` (`T=64`) | `82.56 ms` (`193.8 tok/s`, `1.99 s`) | `7.03 / 6.25 GiB` | **`3.01 s`** (`21.28 tok/s`, `6.58 s`) | `2.98 MiB` | `76.13 GiB` | `10.05 GiB` | **`83.1 ms`** (`1,036 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `96:32` (`T=128`) | `165.20 ms` (`193.7 tok/s`, `2.06 s`) | `7.53 / 6.26 GiB` | **`4.58 s`** (`27.96 tok/s`, `8.04 s`) | `3.48 MiB` | `77.69 GiB` | `12.49 GiB` | **`89.0 ms`** (`969 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `192:64` (`T=256`) | `355.95 ms` (`179.8 tok/s`, `2.39 s`) | `8.53 / 6.25 GiB` | **`8.01 s`** (`31.95 tok/s`, `11.61 s`) | `3.64 MiB` | `75.80 GiB` | `18.05 GiB` | **`94.5 ms`** (`863 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `480:32` (`T=512`) | `253.77 ms` (`126.1 tok/s`, `2.30 s`) | `10.53 / 6.25 GiB` | **`17.00 s`** (`30.11 tok/s`, `21.45 s`) | `3.71 MiB` | `78.33 GiB` | `29.98 GiB` | **`102.5 ms`** (`957 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `992:32` (`T=1024`) | `392.64 ms` (`81.5 tok/s`, `2.44 s`) | `14.53 / 6.26 GiB` | **`60.79 s`** (`16.84 tok/s`, `66.36 s`) | `4.98 MiB` | `78.29 GiB` | `107.59 GiB` | **`132.0 ms`** (`997 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `4:12` (`T=16`) | `79.68 ms` (`150.6 tok/s`, `2.31 s`) | `12.52 / 12.26 GiB` | **`2.49 s`** (`6.44 tok/s`, `7.00 s`) | `2.75 MiB` | `60.14 GiB` | `16.14 GiB` | **`76.7 ms`** (`1,023 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `48:16` (`T=64`) | `122.42 ms` (`130.7 tok/s`, `2.13 s`) | `13.03 / 12.26 GiB` | **`4.67 s`** (`13.70 tok/s`, `9.08 s`) | `3.36 MiB` | `66.14 GiB` | `18.64 GiB` | **`83.9 ms`** (`943 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `96:32` (`T=128`) | `244.27 ms` (`131.0 tok/s`, `2.32 s`) | `13.53 / 12.26 GiB` | **`7.67 s`** (`16.69 tok/s`, `12.31 s`) | `3.49 MiB` | `74.96 GiB` | `22.47 GiB` | **`87.8 ms`** (`1,040 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `192:64` (`T=256`) | `514.47 ms` (`124.4 tok/s`, `3.06 s`) | `14.53 / 12.27 GiB` | **`14.68 s`** (`17.44 tok/s`, `19.82 s`) | `3.53 MiB` | `77.65 GiB` | `40.23 GiB` | **`95.3 ms`** (`1,067 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `480:32` (`T=512`) | `374.27 ms` (`85.5 tok/s`, `2.82 s`) | `16.53 / 12.26 GiB` | **`42.38 s`** (`12.08 tok/s`, `48.14 s`) | `4.72 MiB` | `77.79 GiB` | `70.36 GiB` | **`122.6 ms`** (`1,046 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `992:32` (`T=1024`) | `572.45 ms` (`55.9 tok/s`, `3.42 s`) | `20.53 / 12.26 GiB` | **`166.76 s`** (`6.14 tok/s`, `174.9 s`) | `5.10 MiB` | `77.67 GiB` | `250.57 GiB` | **`146.1 ms`** (`1,154 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `4:12` (`T=16`) | `156.86 ms` (`76.5 tok/s`, `3.04 s`) | `25.54 / 24.27 GiB` | **`3.44 s`** (`4.65 tok/s`, `10.20 s`) | `3.57 MiB` | `73.19 GiB` | `30.81 GiB` | **`82.7 ms`** (`940 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `48:16` (`T=64`) | `232.90 ms` (`68.7 tok/s`, `2.95 s`) | `25.54 / 24.27 GiB` | **`6.55 s`** (`9.77 tok/s`, `13.63 s`) | `3.80 MiB` | `74.79 GiB` | `34.70 GiB` | **`87.4 ms`** (`966 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `96:32` (`T=128`) | `466.47 ms` (`68.6 tok/s`, `3.44 s`) | `26.54 / 24.27 GiB` | **`11.55 s`** (`11.08 tok/s`, `18.75 s`) | `3.81 MiB` | `77.39 GiB` | `48.58 GiB` | **`92.3 ms`** (`986 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `192:64` (`T=256`) | `977.10 ms` (`65.5 tok/s`, `4.36 s`) | `28.54 / 24.27 GiB` | **`25.03 s`** (`10.23 tok/s`, `32.63 s`) | `4.10 MiB` | `78.17 GiB` | `55.66 GiB` | **`106.0 ms`** (`912 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `480:32` (`T=512`) | `706.96 ms` (`45.3 tok/s`, `4.71 s`) | `32.54 / 24.27 GiB` | **`111.50 s`** (`4.59 tok/s`, `121.27 s`) | `5.21 MiB` | `76.35 GiB` | `173.65 GiB` | **`138.2 ms`** (`1,106 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `992:32` (`T=1024`) | `1,062.44 ms` (`30.1 tok/s`, `5.52 s`) | `40.54 / 24.27 GiB` | **`236.81 s`** (`4.32 tok/s`, `248.6 s`) | `7.54 MiB` | `77.36 GiB` | `399.17 GiB` | **`203.2 ms`** (`1,120 ms`) / `0` / `0.14 GiB` |

### 2.3 Direct `Batch = B` Aggregated Proving (`AZKPBT03`, `96:32` `T = 128`)

| Preset | Batch `B` (`B * T` tok) | `4. Prove` `prove_s` (`s/req`, `B*T/prove_s`, `wall`) | `Stage A` / `Stage B` | Aggregated `\|\pi\|` (`\|\pi\|/B`) | Peak VRAM | Peak RAM | `5. Verify` (`wall`) / VRAM / RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.5B`** | `B = 8` (`1,024 tok`) | **`31.88 s`** (`3.99 s`, `32.12 tok/s`, `36.57 s`) | `31.46 s` / `0.40 s` | `25.15 MiB` (`3.14 MiB`) | `78.60 GiB` | `34.36 GiB` | **`624.7 ms`** (`1.55 s`) / `0` / `0.14 GiB` |
| **`0.5B`** | `B = 16` (`2,048 tok`) | **`62.72 s`** (`3.92 s`, `32.65 tok/s`, `69.72 s`) | `62.22 s` / `0.48 s` | `50.75 MiB` (`3.17 MiB`) | `78.04 GiB` | `49.33 GiB` | **`1,322.7 ms`** (`2.26 s`) / `0` / `0.14 GiB` |
| **`0.5B`** | `B = 32` (`4,096 tok`) | **`125.22 s`** (`3.91 s`, `32.71 tok/s`, `136.64 s`) | `124.38 s` / `0.82 s` | `100.13 MiB` (`3.13 MiB`) | `78.04 GiB` | `53.12 GiB` | **`2,598.3 ms`** (`3.62 s`) / `0` / `0.21 GiB` |
| **`1.5B`** | `B = 8` (`1,024 tok`) | **`35.51 s`** (`4.44 s`, `28.84 tok/s`, `40.96 s`) | `35.16 s` / `0.33 s` | `26.42 MiB` (`3.30 MiB`) | `77.69 GiB` | `43.92 GiB` | **`643.4 ms`** (`1.58 s`) / `0` / `0.14 GiB` |
| **`1.5B`** | `B = 16` (`2,048 tok`) | **`71.67 s`** (`4.48 s`, `28.58 tok/s`, `79.83 s`) | `71.06 s` / `0.60 s` | `53.30 MiB` (`3.33 MiB`) | `77.70 GiB` | `52.91 GiB` | **`1,336.3 ms`** (`2.31 s`) / `0` / `0.14 GiB` |
| **`1.5B`** | `B = 32` (`4,096 tok`) | **`141.56 s`** (`4.42 s`, `28.93 tok/s`, `154.57 s`) | `140.61 s` / `0.93 s` | `105.23 MiB` (`3.29 MiB`) | `78.45 GiB` | `56.63 GiB` | **`2,678.6 ms`** (`3.70 s`) / `0` / `0.22 GiB` |
| **`3B`** | `B = 8` (`1,024 tok`) | **`58.88 s`** (`7.36 s`, `17.39 tok/s`, `67.14 s`) | `58.41 s` / `0.45 s` | `26.27 MiB` (`3.28 MiB`) | `77.82 GiB` | `57.91 GiB` | **`643.4 ms`** (`1.59 s`) / `0` / `0.14 GiB` |
| **`3B`** | `B = 16` (`2,048 tok`) | **`115.54 s`** (`7.22 s`, `17.72 tok/s`, `127.47 s`) | `114.82 s` / `0.71 s` | `52.94 MiB` (`3.31 MiB`) | `77.89 GiB` | `63.93 GiB` | **`1,338.2 ms`** (`2.25 s`) / `0` / `0.14 GiB` |
| **`3B`** | `B = 32` (`4,096 tok`) | **`233.59 s`** (`7.30 s`, `17.53 tok/s`, `253.01 s`) | `232.33 s` / `1.23 s` | `104.49 MiB` (`3.27 MiB`) | `77.89 GiB` | `64.00 GiB` | **`2,666.9 ms`** (`3.80 s`) / `0` / `0.21 GiB` |
| **`8B`** | `B = 8` (`1,024 tok`) | **`87.06 s`** (`10.88 s`, `11.76 tok/s`, `99.09 s`) | `86.33 s` / `0.72 s` | `26.68 MiB` (`3.33 MiB`) | `77.65 GiB` | `78.33 GiB` | **`684.0 ms`** (`1.52 s`) / `0` / `0.14 GiB` |
| **`8B`** | `B = 16` (`2,048 tok`) | **`173.10 s`** (`10.82 s`, `11.83 tok/s`, `191.03 s`) | `171.96 s` / `1.12 s` | `53.46 MiB` (`3.34 MiB`) | `78.12 GiB` | `78.41 GiB` | **`1,440.4 ms`** (`2.40 s`) / `0` / `0.14 GiB` |
| **`8B`** | `B = 32` (`4,096 tok`) | **`347.20 s`** (`10.85 s`, `11.80 tok/s`, `377.54 s`) | `345.20 s` / `1.98 s` | `105.20 MiB` (`3.29 MiB`) | `78.12 GiB` | `78.46 GiB` | **`2,819.9 ms`** (`3.83 s`) / `0` / `0.22 GiB` |

---

## 3. Binaries & Offline Compiler

- **`tools/compile_hf_model.py`**: Quantizes HF `.safetensors` (`Qwen2.5`, `Qwen3`, `Llama`, `Mistral/Ministral`, `SmolLM2`) and `tinyllamas` to `Q12.12` (`int20` weights, `int24` biases) `.azkp_model` & `.azkp_tok` bundles.
- **`archzkp_setup`**: Stage `1. Setup` — commits sealed master $C_{M,0}$ and generates $\pi_{\text{setup}}$ (`AZKPSU03`).
- **`archzkp_link`**: Stage `2. Link` — derives re-blinded replica $C_{M,j}$ and generates $\pi_{\text{link}}$ (`AZKPLK03`).
- **`archzkp_serve_q12`**: Stage `3. Infer` — `3×3` `u8/s8` PTX `IMMA` Tensor Core bit-exact `Q12.12` greedy decoder.
- **`archzkp_prove`**: Stage `4. Prove` — single-H100 streaming zero-knowledge online prover (`--regime johnson|ca|d3`, `--gpu-arena`, `--batch-manifest` / `--batch-repeat B` producing a single aggregated `AZKPBT03` proof).
- **`archzkp_verify`**: Stage `5. Verify` — standalone pure-CPU verifier for $\pi_{\text{setup}}$ (`AZKPSU03`), $\pi_{\text{link}}$ (`AZKPLK03`), $\pi_{\text{infer}}$ (`AZKPIN03`), and aggregated $\pi_{\text{batch}}$ (`AZKPBT03`, `--mode batch`).
