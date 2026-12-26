# KV Cache Quantization Benchmark Suite

KV cache quantization benchmark suite and empirical results at 8K-128K context on Qwen4-35B-A3B (40 layers: 30 gated delta-net + 10 sparse attention layers with a 1 B/val indexer cache) running on an 8 GB VRAM consumer GPU.

## Key Empirical Findings

### 128K KV Memory Footprint

| Format | B/token | GiB @128K (incl. 102.68 MiB fixed state) | GPU expert-cache slots | Native 128K prefill throughput (tok/s) |
|--------|---------|------------------------------------------|------------------------|----------------------------------------|
| fp16   | 21,760  | 2.76                                     | 1159                   | 1962                                   |
| int8   | 11,840  | 1.55                                     | 1922                   | 2583 (+31.7%)                          |
| k8v5   | 10,560  | 1.39                                     | 2021                   | -                                      |
| k8v4   | 9,440   | 1.25                                     | 2107                   | -                                      |
| nvfp4  | 7,040   | 0.96                                     | 2292                   | 2461 (+25.4%)                          |

### 16-Scheme 128K PG-19 Perplexity & Top-1 Agreement Ablation

| Scheme              | Category         | PPL    | ΔNLL vs fp16 | Top-1 vs fp16 (%) |
|---------------------|------------------|--------|--------------|-------------------|
| fp16                | native           | 5.3218 | 0.0          | 100.0             |
| int8                | native           | 5.3030 | -0.00353     | 96.24             |
| nvfp4               | native           | 5.3066 | -0.00287     | 94.57             |
| sim_int8            | sim-parity       | 5.3114 | -0.00196     | 96.63             |
| fp8_e4m3            | sim-8bit         | 5.3138 | -0.00150     | 96.02             |
| sim_nvfp4           | sim-4bit-rot     | 5.2988 | -0.00433     | 95.14             |
| hadamard_int4       | sim-4bit-rot     | 5.3006 | -0.00399     | 94.55             |
| pre_rope_nvfp4      | sim-4bit-pre-rope| 5.3347 | 0.00242      | 95.21             |
| nvfp4_unrot         | sim-4bit-unrot   | 5.3164 | -0.00100     | 95.09             |
| mxfp4               | sim-4bit-unrot   | 5.3036 | -0.00343     | 94.28             |
| nf4                 | sim-4bit-unrot   | 5.3122 | -0.00181     | 94.79             |
| int4_tok_asym       | sim-4bit-unrot   | 5.2965 | -0.00477     | 95.21             |
| int4_tok_sym        | sim-4bit-unrot   | 5.3173 | -0.00085     | 94.55             |
| int4_tok_sym_g256   | sim-4bit-unrot   | 5.3302 | 0.00159      | 94.01             |
| int4_ch_asym        | sim-4bit-kivi    | 5.2991 | -0.00427     | 95.99             |
| int4_ch_sym         | sim-4bit-kivi    | 5.3119 | -0.00186     | 95.99             |

Native schemes: fp16, int8, nvfp4. Simulated schemes: all others.

### 30-Task 128K NIAH Retrieval Sweep (7 Schemes)

| Scheme              | Correct | Total | Acc (%) | Avg time (s) |
|---------------------|---------|-------|---------|--------------|
| fp16                | 22      | 30    | 73.3    | 60.3         |
| int8                | 23      | 30    | 76.7    | 54.3         |
| nvfp4               | 23      | 30    | 76.7    | 55.4         |
| int4_ch_asym        | 23      | 30    | 76.7    | 63.9         |
| mxfp4               | 24      | 30    | 80.0    | 59.7         |
| int4_tok_sym_g256   | 22      | 30    | 73.3    | 64.4         |
| pre_rope_nvfp4      | 22      | 30    | 73.3    | 59.9         |

Avg time (s) reflects real systems latency only for native schemes (fp16, int8, nvfp4); simulated schemes run on the fp16 buffer.

## Figures

![VRAM prefill cliff](results/figures/fig1_vram_prefill_cliff.png)
![16-scheme 128K ablation](results/figures/fig2_16scheme_128k_ablation.png)
![Context length curves](results/figures/fig3_context_length_curves.png)
![NIAH 128K retrieval](results/figures/fig4_niah_128k_retrieval.png)

## Repository Layout

```
config/
harness/
results/
tests/
requirements.txt
```

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run unit tests:

```bash
python3 -m unittest discover -s tests -v
```

Print the footprint table:

```bash
python3 harness/kv_footprint.py
```

Regenerate figures:

```bash
python3 harness/plot_results.py
```

Run PPL and NIAH with `BASALT_ENGINE_DIR` set:

```bash
export BASALT_ENGINE_DIR=/path/to/engine
python3 harness/ppl.py run --kv int8 --size 131072
python3 harness/ppl.py diff --kv-a fp16 --kv-b int8 --size 131072
python3 harness/niah.py evaluate --set final --kv int8 --base http://localhost:8081
```