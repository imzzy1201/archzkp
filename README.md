# `archzkp` — 128-Bit Production Zero-Knowledge Architecture-Hiding LLM Inference System (`ARCHZKP-PROD-V3`)

Production-scale **C++20 / CUDA (`sm_90a` H100)** prover, verifier, and decoupled `INT8 Tensor Core` (`Q12.12`) inference engine for **Blind Tile-Bus Zero-Knowledge Architecture-Hiding Dense LLM Inference** with **Coset-Folded Tail Blinding**, **Layered `1/8` Static + `1/4` Online RS Rates**, **GPU Half-Merkle & Persistent Arena**, **`sm_90a` INT8 IMMA Compact Jagged SumCheck**, and **Direct `Batch = B` Aggregated Proving (`AZKPBT03`)**.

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
| **`TINY`** (`1.55 MiB`) | `1. Setup` | **`0.59 s`** (`1.74 s`) | `\|C_M\| = 985 B`, `1.04 MiB` | `0.67 GiB` | `0.40 GiB` | **`47.8 ms`** (`920 ms`) / `0` / `0.14 GiB` |
| **`TINY`** | `2. Link` | **`0.37 s`** (`1.49 s`) | `\|C_R\| = 985 B`, `0.81 MiB` | `0.58 GiB` | `0.34 GiB` | **`8.3 ms`** (`801 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** (`1.60 MiB`) | `1. Setup` | **`0.60 s`** (`1.68 s`) | `\|C_M\| = 1,010 B`, `1.09 MiB` | `0.84 GiB` | `0.37 GiB` | **`51.2 ms`** (`806 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** | `2. Link` | **`0.35 s`** (`1.38 s`) | `\|C_R\| = 1,010 B`, `0.79 MiB` | `0.84 GiB` | `0.33 GiB` | **`6.7 ms`** (`768 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** (`Qwen3-0.6B`, `3.01 GiB`) | `1. Setup` | **`8.04 s`** (`9.35 s`) | `\|C_M\| = 12,505 B`, `2.55 MiB` | `55.72 GiB` | `3.38 GiB` | **`81.1 ms`** (`826 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `2. Link` | **`3.45 s`** (`4.53 s`) | `\|C_R\| = 12,505 B`, `1.54 MiB` | `20.69 GiB` | `3.33 GiB` | **`8.8 ms`** (`700 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** (`Qwen3-1.7B`, `6.01 GiB`) | `1. Setup` | **`16.22 s`** (`17.39 s`) | `\|C_M\| = 12,481 B`, `2.60 MiB` | `60.73 GiB` | `6.39 GiB` | **`81.7 ms`** (`912 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `2. Link` | **`4.38 s`** (`5.38 s`) | `\|C_R\| = 12,481 B`, `1.54 MiB` | `24.69 GiB` | `6.32 GiB` | **`8.9 ms`** (`1,179 ms`) / `0` / `0.14 GiB` |
| **`3B`** (`Qwen2.5-3B`, `12.01 GiB`) | `1. Setup` | **`27.81 s`** (`28.96 s`) | `\|C_M\| = 12,479 B`, `3.00 MiB` | `68.74 GiB` | `12.45 GiB` | **`85.4 ms`** (`804 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `2. Link` | **`7.82 s`** (`8.84 s`) | `\|C_R\| = 12,479 B`, `1.61 MiB` | `48.71 GiB` | `12.41 GiB` | **`9.6 ms`** (`789 ms`) / `0` / `0.14 GiB` |
| **`8B`** (`Qwen3-8B`, `24.02 GiB`) | `1. Setup` | **`46.90 s`** (`47.99 s`) | `\|C_M\| = 24,767 B`, `3.98 MiB` | `68.57 GiB` | `24.48 GiB` | **`92.6 ms`** (`904 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `2. Link` | **`12.05 s`** (`13.12 s`) | `\|C_R\| = 24,767 B`, `2.23 MiB` | `62.72 GiB` | `24.39 GiB` | **`11.5 ms`** (`683 ms`) / `0` / `0.14 GiB` |

### 2.2 `3. Infer`, `4. Prove` (`B = 1`, `T = 16..1024`), and `5. Verify (Infer)`

| Preset | `P:R` (`T`) | `3. Infer` Speed (`tok/s`, `wall`) | `3. Infer` VRAM / RAM | `4. Prove` `prove_s` (`T/prove_s`, `wall`) | `4. Prove` Size `\|\pi\|` | `4. Prove` Peak VRAM | `4. Prove` Peak RAM | `5. Verify` (`wall`) / VRAM / RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TINY`** | `4:12` (`T=16`) | `0.94 ms` (`12,717 tok/s`, `1.60 s`) | `0.52 / 0.14 GiB` | **`0.37 s`** (`43.74 tok/s`, `1.68 s`) | `1.31 MiB` | `0.80 GiB` | `0.57 GiB` | **`45.7 ms`** (`714 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** | `16:48` (`T=64`) | `3.86 ms` (`12,439 tok/s`, `1.47 s`) | `0.52 / 0.14 GiB` | **`0.49 s`** (`131.57 tok/s`, `1.78 s`) | `1.66 MiB` | `1.93 GiB` | `0.58 GiB` | **`52.4 ms`** (`794 ms`) / `0` / `0.14 GiB` |
| **`SMALL`** | `64:192` (`T=256`) | `18.31 ms` (`10,489 tok/s`, `1.17 s`) | `0.52 / 0.14 GiB` | **`0.71 s`** (`358.30 tok/s`, `2.28 s`) | `1.82 MiB` | `1.14 GiB` | `0.60 GiB` | **`58.1 ms`** (`841 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `4:12` (`T=16`) | `32.66 ms` (`367.4 tok/s`, `1.50 s`) | `3.78 / 3.25 GiB` | **`1.54 s`** (`10.38 tok/s`, `4.04 s`) | `2.65 MiB` | `31.64 GiB` | `4.52 GiB` | **`77.3 ms`** (`851 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `48:16` (`T=64`) | `49.98 ms` (`320.1 tok/s`, `1.62 s`) | `3.78 / 3.25 GiB` | **`3.50 s`** (`18.26 tok/s`, `5.76 s`) | `2.81 MiB` | `58.15 GiB` | `5.38 GiB` | **`82.2 ms`** (`788 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `96:32` (`T=128`) | `103.82 ms` (`308.2 tok/s`, `1.59 s`) | `4.03 / 3.25 GiB` | **`6.46 s`** (`19.80 tok/s`, `9.08 s`) | `3.32 MiB` | `67.60 GiB` | `7.18 GiB` | **`87.1 ms`** (`819 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `192:64` (`T=256`) | `231.36 ms` (`276.6 tok/s`, `1.92 s`) | `4.53 / 3.25 GiB` | **`11.75 s`** (`21.79 tok/s`, `14.64 s`) | `3.45 MiB` | `76.77 GiB` | `11.87 GiB` | **`93.8 ms`** (`866 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `480:32` (`T=512`) | `167.81 ms` (`190.7 tok/s`, `1.92 s`) | `5.53 / 3.25 GiB` | **`32.81 s`** (`15.61 tok/s`, `36.22 s`) | `3.52 MiB` | `78.19 GiB` | `24.02 GiB` | **`102.1 ms`** (`826 ms`) / `0` / `0.14 GiB` |
| **`0.5B`** | `992:32` (`T=1024`) | `273.75 ms` (`116.9 tok/s`, `1.97 s`) | `7.53 / 3.25 GiB` | **`73.60 s`** (`13.91 tok/s`, `78.38 s`) | `4.76 MiB` | `77.72 GiB` | `86.31 GiB` | **`129.6 ms`** (`961 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `4:12` (`T=16`) | `54.74 ms` (`219.2 tok/s`, `2.09 s`) | `7.03 / 6.25 GiB` | **`1.77 s`** (`9.02 tok/s`, `4.92 s`) | `2.82 MiB` | `41.46 GiB` | `8.19 GiB` | **`80.2 ms`** (`900 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `48:16` (`T=64`) | `82.64 ms` (`193.6 tok/s`, `2.44 s`) | `7.03 / 6.26 GiB` | **`4.22 s`** (`15.16 tok/s`, `7.32 s`) | `2.98 MiB` | `74.53 GiB` | `9.30 GiB` | **`82.1 ms`** (`864 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `96:32` (`T=128`) | `165.67 ms` (`193.2 tok/s`, `2.28 s`) | `7.53 / 6.25 GiB` | **`7.31 s`** (`17.51 tok/s`, `10.73 s`) | `3.48 MiB` | `72.14 GiB` | `10.95 GiB` | **`90.9 ms`** (`843 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `192:64` (`T=256`) | `355.66 ms` (`180.0 tok/s`, `2.71 s`) | `8.53 / 6.26 GiB` | **`12.72 s`** (`20.13 tok/s`, `16.48 s`) | `3.64 MiB` | `73.45 GiB` | `16.40 GiB` | **`98.1 ms`** (`920 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `480:32` (`T=512`) | `254.16 ms` (`125.9 tok/s`, `2.43 s`) | `10.53 / 6.25 GiB` | **`32.36 s`** (`15.82 tok/s`, `36.46 s`) | `3.71 MiB` | `78.45 GiB` | `30.04 GiB` | **`102.9 ms`** (`891 ms`) / `0` / `0.14 GiB` |
| **`1.5B`** | `992:32` (`T=1024`) | `391.53 ms` (`81.7 tok/s`, `2.63 s`) | `14.53 / 6.26 GiB` | **`94.59 s`** (`10.83 tok/s`, `100.51 s`) | `4.98 MiB` | `77.99 GiB` | `106.87 GiB` | **`164.3 ms`** (`957 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `4:12` (`T=16`) | `79.66 ms` (`150.6 tok/s`, `2.01 s`) | `12.52 / 12.26 GiB` | **`2.95 s`** (`5.42 tok/s`, `7.44 s`) | `2.75 MiB` | `64.14 GiB` | `15.84 GiB` | **`77.2 ms`** (`731 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `48:16` (`T=64`) | `122.31 ms` (`130.8 tok/s`, `2.01 s`) | `13.04 / 12.26 GiB` | **`7.26 s`** (`8.82 tok/s`, `11.59 s`) | `3.36 MiB` | `77.48 GiB` | `17.60 GiB` | **`84.4 ms`** (`801 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `96:32` (`T=128`) | `243.95 ms` (`131.2 tok/s`, `2.45 s`) | `13.54 / 12.27 GiB` | **`11.96 s`** (`10.70 tok/s`, `16.19 s`) | `3.49 MiB` | `76.69 GiB` | `19.95 GiB` | **`95.9 ms`** (`856 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `192:64` (`T=256`) | `514.08 ms` (`124.5 tok/s`, `2.81 s`) | `14.54 / 12.26 GiB` | **`26.44 s`** (`9.68 tok/s`, `31.03 s`) | `3.53 MiB` | `76.53 GiB` | `32.66 GiB` | **`95.8 ms`** (`973 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `480:32` (`T=512`) | `373.99 ms` (`85.6 tok/s`, `2.50 s`) | `16.54 / 12.26 GiB` | **`66.31 s`** (`7.72 tok/s`, `72.17 s`) | `4.72 MiB` | `78.52 GiB` | `69.69 GiB` | **`123.4 ms`** (`964 ms`) / `0` / `0.14 GiB` |
| **`3B`** | `992:32` (`T=1024`) | `572.23 ms` (`55.9 tok/s`, `3.05 s`) | `20.54 / 12.26 GiB` | **`209.98 s`** (`4.88 tok/s`, `219.25 s`) | `5.10 MiB` | `77.14 GiB` | `250.66 GiB` | **`145.8 ms`** (`787 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `4:12` (`T=16`) | `156.50 ms` (`76.7 tok/s`, `2.40 s`) | `25.54 / 24.27 GiB` | **`4.28 s`** (`3.74 tok/s`, `10.60 s`) | `3.57 MiB` | `62.18 GiB` | `30.45 GiB` | **`82.7 ms`** (`822 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `48:16` (`T=64`) | `232.62 ms` (`68.8 tok/s`, `2.57 s`) | `25.54 / 24.27 GiB` | **`10.63 s`** (`6.02 tok/s`, `17.37 s`) | `3.80 MiB` | `77.77 GiB` | `33.12 GiB` | **`88.5 ms`** (`792 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `96:32` (`T=128`) | `466.45 ms` (`68.6 tok/s`, `3.55 s`) | `26.54 / 24.27 GiB` | **`23.21 s`** (`5.51 tok/s`, `30.83 s`) | `3.81 MiB` | `77.32 GiB` | `44.69 GiB` | **`119.6 ms`** (`978 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `192:64` (`T=256`) | `976.27 ms` (`65.6 tok/s`, `4.40 s`) | `28.54 / 24.27 GiB` | **`50.43 s`** (`5.08 tok/s`, `59.13 s`) | `4.10 MiB` | `77.10 GiB` | `50.68 GiB` | **`143.6 ms`** (`1,024 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `480:32` (`T=512`) | `704.97 ms` (`45.4 tok/s`, `3.74 s`) | `32.54 / 24.27 GiB` | **`186.16 s`** (`2.75 tok/s`, `195.70 s`) | `5.21 MiB` | `77.56 GiB` | `173.88 GiB` | **`164.5 ms`** (`907 ms`) / `0` / `0.14 GiB` |
| **`8B`** | `992:32` (`T=1024`) | `1,062.74 ms` (`30.1 tok/s`, `4.61 s`) | `40.54 / 24.28 GiB` | **`302.62 s`** (`3.38 tok/s`, `313.38 s`) | `7.54 MiB` | `77.36 GiB` | `399.39 GiB` | **`203.3 ms`** (`1,049 ms`) / `0` / `0.14 GiB` |

### 2.3 Direct `Batch = B` Aggregated Proving (`AZKPBT03`, `96:32` `T = 128`)

| Preset | Batch `B` (`B * T` tok) | `4. Prove` `prove_s` (`s/req`, `B*T/prove_s`, `wall`) | `Stage A` / `Stage B` | Aggregated `\|\pi\|` (`\|\pi\|/B`) | Peak VRAM | Peak RAM | `5. Verify` (`wall`) / VRAM / RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.5B`** | `B = 8` (`1,024 tok`) | **`50.76 s`** (`6.34 s`, `20.17 tok/s`, `56.93 s`) | `50.29 s` / `0.46 s` | `25.15 MiB` (`3.14 MiB`) | `67.60 GiB` | `7.64 GiB` | **`624.0 ms`** (`1.39 s`) / `0` / `0.14 GiB` |
| **`0.5B`** | `B = 16` (`2,048 tok`) | **`99.56 s`** (`6.22 s`, `20.57 tok/s`, `109.54 s`) | `98.81 s` / `0.74 s` | `50.75 MiB` (`3.17 MiB`) | `67.60 GiB` | `7.66 GiB` | **`1,335.3 ms`** (`2.16 s`) / `0` / `0.14 GiB` |
| **`0.5B`** | `B = 32` (`4,096 tok`) | **`203.40 s`** (`6.36 s`, `20.14 tok/s`, `221.73 s`) | `202.02 s` / `1.35 s` | `100.13 MiB` (`3.13 MiB`) | `73.63 GiB` | `7.71 GiB` | **`2,609.0 ms`** (`3.52 s`) / `0` / `0.21 GiB` |
| **`1.5B`** | `B = 8` (`1,024 tok`) | **`59.32 s`** (`7.41 s`, `17.26 tok/s`, `68.25 s`) | `58.69 s` / `0.61 s` | `26.42 MiB` (`3.30 MiB`) | `72.14 GiB` | `11.35 GiB` | **`647.3 ms`** (`1.44 s`) / `0` / `0.14 GiB` |
| **`1.5B`** | `B = 16` (`2,048 tok`) | **`114.65 s`** (`7.17 s`, `17.86 tok/s`, `127.32 s`) | `113.60 s` / `1.03 s` | `53.30 MiB` (`3.33 MiB`) | `72.93 GiB` | `11.39 GiB` | **`1,377.1 ms`** (`2.28 s`) / `0` / `0.14 GiB` |
| **`1.5B`** | `B = 32` (`4,096 tok`) | **`228.96 s`** (`7.15 s`, `17.89 tok/s`, `252.14 s`) | `226.87 s` / `1.92 s` | `105.23 MiB` (`3.29 MiB`) | `72.14 GiB` | `11.44 GiB` | **`2,730.4 ms`** (`3.65 s`) / `0` / `0.22 GiB` |
| **`3B`** | `B = 8` (`1,024 tok`) | **`89.83 s`** (`11.23 s`, `11.40 tok/s`, `100.64 s`) | `88.84 s` / `0.98 s` | `26.27 MiB` (`3.28 MiB`) | `76.95 GiB` | `20.01 GiB` | **`643.0 ms`** (`1.41 s`) / `0` / `0.14 GiB` |
| **`3B`** | `B = 16` (`2,048 tok`) | **`181.03 s`** (`11.31 s`, `11.31 tok/s`, `199.47 s`) | `179.33 s` / `1.69 s` | `52.94 MiB` (`3.31 MiB`) | `76.95 GiB` | `20.05 GiB` | **`1,358.7 ms`** (`2.13 s`) / `0` / `0.14 GiB` |
| **`3B`** | `B = 32` (`4,096 tok`) | **`359.38 s`** (`11.23 s`, `11.40 tok/s`, `392.78 s`) | `356.20 s` / `3.16 s` | `104.49 MiB` (`3.27 MiB`) | `76.95 GiB` | `20.10 GiB` | **`2,689.5 ms`** (`3.68 s`) / `0` / `0.21 GiB` |
| **`8B`** | `B = 8` (`1,024 tok`) | **`214.93 s`** (`26.87 s`, `4.76 tok/s`, `233.04 s`) | `213.04 s` / `1.82 s` | `26.68 MiB` (`3.33 MiB`) | `77.90 GiB` | `57.43 GiB` | **`684.3 ms`** (`1.71 s`) / `0` / `0.14 GiB` |
| **`8B`** | `B = 16` (`2,048 tok`) | **`427.69 s`** (`26.73 s`, `4.79 tok/s`, `457.87 s`) | `424.50 s` / `3.17 s` | `53.46 MiB` (`3.34 MiB`) | `77.92 GiB` | `69.46 GiB` | **`1,437.4 ms`** (`2.29 s`) / `0` / `0.14 GiB` |
| **`8B`** | `B = 32` (`4,096 tok`) | **`856.56 s`** (`26.77 s`, `4.78 tok/s`, `910.80 s`) | `850.64 s` / `5.90 s` | `105.20 MiB` (`3.29 MiB`) | `78.63 GiB` | `93.52 GiB` | **`2,837.2 ms`** (`3.74 s`) / `0` / `0.22 GiB` |

---

## 3. Binaries & Offline Compiler

- **`tools/compile_hf_model.py`**: Quantizes HF `.safetensors` (`Qwen2.5`, `Qwen3`, `Llama`, `Mistral/Ministral`, `SmolLM2`) and `tinyllamas` to `Q12.12` (`int20` weights, `int24` biases) `.azkp_model` & `.azkp_tok` bundles.
- **`archzkp_setup`**: Stage `1. Setup` — commits sealed master $C_{M,0}$ and generates $\pi_{\text{setup}}$ (`AZKPSU03`).
- **`archzkp_link`**: Stage `2. Link` — derives re-blinded replica $C_{M,j}$ and generates $\pi_{\text{link}}$ (`AZKPLK03`).
- **`archzkp_serve_q12`**: Stage `3. Infer` — `3×3` `u8/s8` PTX `IMMA` Tensor Core bit-exact `Q12.12` greedy decoder.
- **`archzkp_prove`**: Stage `4. Prove` — single-H100 streaming zero-knowledge online prover (`--regime johnson|ca|d3`, `--gpu-arena`, `--batch-size B --batch-traces ...` producing a single aggregated `AZKPBT03` proof).
- **`archzkp_verify`**: Stage `5. Verify` — standalone pure-CPU verifier for $\pi_{\text{setup}}$ (`AZKPSU03`), $\pi_{\text{link}}$ (`AZKPLK03`), $\pi_{\text{infer}}$ (`AZKPIN03`), and aggregated $\pi_{\text{batch}}$ (`AZKPBT03`, `--mode batch`).
