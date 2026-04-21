# GPU TLB Covert Channel — Experiment-Ready Implementation

A CUDA implementation of a covert timing channel exploiting the shared L3 Translation Lookaside Buffer (TLB) in NVIDIA GPUs. Every run produces a unique experiment with its own seed, timestamped output directory, and full metadata — designed for generating multiple experiments for a project report.

---

## How "Every Run is a Different Experiment" Works

Each binary in this project uses an **Experiment Framework** (`src/common/experiment.cuh`) that automatically:

1. **Generates a unique random seed** from the system clock (or accepts `--seed N` for reproducibility).
2. **Creates a timestamped directory** under `experiments/` — e.g. `experiments/data_leakage_20260418_143022_8347291/`.
3. **Writes `metadata.txt`** recording the seed, GPU model, all parameters, and timestamp.
4. **Saves all CSV/TXT results** inside that directory.

Because the seed controls pointer-chain shuffling, secret message generation, candidate pool ordering, and buffer initialisation — and because GPU thermal noise and scheduler jitter vary naturally — **no two runs produce identical numbers**.

You can run the same binary 5 times and get 5 distinct experiment directories, each with different latency values, different BER, different bandwidth — perfect for a multi-experiment report.

---

## Repository Structure

```
gpu-tlb-covert-channel/
│
├── Makefile                           # Build system (edit -arch=sm_XX)
├── README.md                          # This file
├── .gitignore
│
├── src/
│   ├── common/                        # Shared infrastructure
│   │   ├── config.h                   #   Hardware constants & defaults
│   │   ├── timer.cuh                  #   GPU cycle counter + CUDA events
│   │   ├── utils.cuh                  #   UVM alloc, pointer chains, CSV, calibration
│   │   └── experiment.cuh             #   Experiment framework (seeds, dirs, CLI parsing)
│   │
│   ├── benchmark/                     # TLB reverse-engineering
│   │   ├── pointer_chase.cu           #   Task 2: latency vs working-set size
│   │   └── tlb_hierarchy.cu           #   Task 3: stride × size TLB level detection
│   │
│   ├── eviction/                      # Eviction sets & shared TLB proof
│   │   ├── eviction_set.cu            #   Tasks 4-5: find eviction sets + index bits
│   │   └── shared_tlb.cu              #   Task 6: cross-SM interference detection
│   │
│   ├── attack/                        # Covert channel primitives
│   │   ├── sync.cuh                   #   Task 9: Trojan↔Spy synchronisation
│   │   ├── prime_probe.cu             #   Task 7: standalone Prime+Probe test
│   │   ├── trojan.cu                  #   Task 8: sender (standalone test)
│   │   └── spy.cu                     #   Task 8: receiver (standalone test)
│   │
│   └── demo/                          # End-to-end demonstration
│       └── data_leakage.cu            #   Tasks 8-11: full covert channel
│
├── scripts/
│   ├── setup_env.sh                   # Check CUDA, driver, UVM, detect GPU arch
│   ├── enable_mps.sh                  # Start/stop MPS daemon (Task 10)
│   ├── run_all_experiments.sh         # Master runner: 5+ experiments in sequence
│   └── compare_experiments.py         # Compare results across runs
│
└── experiments/                       # Auto-created: one subdir per run
    ├── pointer_chase_20260418_143022_8347291/
    │   ├── metadata.txt
    │   └── latency_vs_pages.csv
    ├── data_leakage_20260418_143155_1029384/
    │   ├── metadata.txt
    │   ├── leakage_latencies.csv
    │   ├── leakage_report.txt
    │   ├── secret_sent.hex
    │   └── secret_received.hex
    └── ...
```

**16 source files total** — 4 headers, 8 CUDA binaries, 4 scripts.

---

## Prerequisites

| Requirement | Minimum |
|---|---|
| NVIDIA GPU | Compute capability ≥ 6.0 (Pascal or newer) |
| CUDA Toolkit | 11.0+ |
| NVIDIA Driver | 450+ |
| OS | Linux (Ubuntu 20.04+) |
| Build tools | `make`, `g++` |
| Python 3 | For `compare_experiments.py` (optional) |

---

## Step-by-Step Setup

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd gpu-tlb-covert-channel

# 2. Make scripts executable
chmod +x scripts/*.sh

# 3. Check your environment
./scripts/setup_env.sh
# This will print your GPU's compute capability, e.g.:
#   Recommended Makefile flag:   -arch=sm_86

# 4. Edit the Makefile — change the -arch flag
#    Open Makefile, find this line:
#      NVCC_FLAGS := -std=c++17 -O2 -arch=sm_75 ...
#    Change sm_75 to whatever setup_env.sh told you (sm_60/sm_70/sm_80/sm_86/sm_89)

# 5. Build everything
make all
```

If the build succeeds, you'll have 8 binaries in `build/`.

---

## Running Experiments

### Option A: Run Everything at Once (Recommended for Report)

```bash
./scripts/run_all_experiments.sh
```

This executes **7 experiment runs** in sequence:
1. Pointer-chase benchmark (Task 2)
2. TLB hierarchy detection (Task 3)
3. Eviction set construction (Tasks 4-5)
4. Shared TLB verification (Task 6)
5. Prime+Probe validation (Task 7)
6. Covert channel — 256 bits, 5 probe iterations (Tasks 8-11)
7. Covert channel — 512 bits, 10 probe iterations (Tasks 8-11)

Each creates its own directory under `experiments/`.

### Option B: Run Individual Experiments

Every binary accepts the same CLI flags:

| Flag | Effect | Default |
|---|---|---|
| `--seed N` | Fix the random seed (for reproducibility) | Random from clock |
| `--repeat N` | Number of measurement repeats | 20 |
| `--max-pages N` | Largest working-set size to test | 4096 |
| `--msg-bits N` | Covert channel message length (bits) | 256 |
| `--probe-iters N` | Prime+Probe averaging depth | 5 |

**Examples:**

```bash
# Task 2: Basic benchmark
./build/benchmark/pointer_chase

# Task 2: Same experiment with a fixed seed (reproducible)
./build/benchmark/pointer_chase --seed 42

# Task 2: Noisier measurement (fewer repeats)
./build/benchmark/pointer_chase --repeat 5

# Task 3: Larger sweep range
./build/benchmark/tlb_hierarchy --max-pages 8192

# Tasks 4-5: Eviction set
./build/eviction/eviction_set --seed 999

# Task 6: Shared TLB proof (more averaging)
./build/eviction/shared_tlb --repeat 50

# Task 7: Prime+Probe with many trials
./build/attack/prime_probe --repeat 100

# Tasks 8-11: Covert channel — fast but noisy
./build/demo/data_leakage --msg-bits 128 --probe-iters 1

# Tasks 8-11: Covert channel — slow but accurate
./build/demo/data_leakage --msg-bits 1024 --probe-iters 20

# Tasks 8-11: Reproduce a previous experiment exactly
./build/demo/data_leakage --seed 12345 --msg-bits 256 --probe-iters 5
```

### Option C: Generate Multiple Experiments for Comparison

Run the same binary multiple times — each run automatically gets a unique directory:

```bash
# 5 runs of the covert channel with different random seeds
for i in 1 2 3 4 5; do
    ./build/demo/data_leakage --msg-bits 256 --probe-iters 5
    sleep 2   # small gap so timestamps differ
done

# Or: sweep probe_iters to study the accuracy/speed tradeoff
for pi in 1 3 5 10 20; do
    ./build/demo/data_leakage --msg-bits 256 --probe-iters $pi
done

# Or: sweep message length
for bits in 64 128 256 512 1024; do
    ./build/demo/data_leakage --msg-bits $bits --probe-iters 5
done
```

---

## Comparing Experiments

After running multiple experiments:

```bash
python3 scripts/compare_experiments.py
```

This scans all directories under `experiments/`, groups them by type, and prints a comparison table:

```
══════════════════════════════════════════════════════════════════════
  EXPERIMENT COMPARISON
══════════════════════════════════════════════════════════════════════

  Type: data_leakage  (5 runs)
  Seed         Bits     Probe    BER          Bandwidth      Elapsed      Dir
  8347291      256      5        0.007812     5298.68        48.32        data_leakage_20260418_143155_8347291
  1029384      256      5        0.011719     4987.21        51.30        data_leakage_20260418_143302_1029384
  5571002      512      10       0.003906     2145.80        238.62       data_leakage_20260418_143510_5571002
  ...
```

Filter by experiment type:

```bash
python3 scripts/compare_experiments.py --type data_leakage
python3 scripts/compare_experiments.py --type pointer_chase
python3 scripts/compare_experiments.py --type prime_probe
```

---

## What Each Experiment Produces

### pointer_chase (Task 2)
| File | Contents |
|---|---|
| `metadata.txt` | Seed, GPU, repeat count, max pages |
| `latency_vs_pages.csv` | Columns: `num_pages`, `avg_cycles_per_hop` |

Use the CSV to plot **latency vs working-set size**. The "steps" in the curve reveal TLB level boundaries.

### tlb_hierarchy (Task 3)
| File | Contents |
|---|---|
| `metadata.txt` | Seed, GPU, parameters |
| `tlb_hierarchy.csv` | Columns: `num_pages`, `stride_pages`, `avg_cycles_per_access` |

Plot as a **heatmap or 3D surface** — each plateau corresponds to a TLB level.

### eviction_set (Tasks 4-5)
| File | Contents |
|---|---|
| `metadata.txt` | Seed, GPU, parameters |
| `eviction_set.csv` | Member addresses and page-frame numbers |
| `indexing_analysis.txt` | XOR analysis of PFNs, candidate set-index bits |

### shared_tlb (Task 6)
| File | Contents |
|---|---|
| `metadata.txt` | Seed, GPU, parameters |
| `shared_tlb.csv` | Per-SM-pair: baseline latency, interfered latency, delta |

Positive delta when evictor and probe are on **different** SMs proves shared L3 TLB.

### prime_probe (Task 7)
| File | Contents |
|---|---|
| `metadata.txt` | Seed, GPU, parameters |
| `prime_probe.csv` | Per-trial: scenario (`no_victim`/`with_victim`), probe latency |
| `prime_probe_summary.txt` | Mean, std, delta, conclusion |

Plot as **overlapping histograms** — two distributions should be clearly separated.

### data_leakage (Tasks 8-11)
| File | Contents |
|---|---|
| `metadata.txt` | Seed, GPU, all channel parameters |
| `leakage_report.txt` | BER, bandwidth, latency stats, sent vs received hex |
| `leakage_latencies.csv` | Per-bit: latency, sent bit, received bit, correct flag |
| `secret_sent.hex` | Raw hex of the transmitted secret |
| `secret_received.hex` | Raw hex of the decoded message |

---

## Suggested Experiments for Your Report

Here is a concrete plan to generate a compelling multi-experiment report section:

### Experiment Set 1: TLB Characterisation (run 3 times)

```bash
./build/benchmark/pointer_chase --repeat 10
./build/benchmark/pointer_chase --repeat 20
./build/benchmark/pointer_chase --repeat 50
```

**Report angle:** Show that latency plateaus are consistent across runs (proving they reflect real hardware boundaries, not noise). Show how more repeats reduce variance.

### Experiment Set 2: Eviction Reliability (run 3 times)

```bash
./build/eviction/eviction_set
./build/eviction/eviction_set
./build/eviction/eviction_set
```

**Report angle:** Compare eviction set sizes across seeds. If all find the same size (= TLB ways), the construction algorithm is robust.

### Experiment Set 3: Prime+Probe Signal Quality (run 3 times)

```bash
./build/attack/prime_probe --repeat 50
./build/attack/prime_probe --repeat 50
./build/attack/prime_probe --repeat 50
```

**Report angle:** Overlay the three runs' histograms. Consistent separation = reliable detection.

### Experiment Set 4: BER vs Probe Iterations (5 runs)

```bash
for pi in 1 3 5 10 20; do
    ./build/demo/data_leakage --msg-bits 256 --probe-iters $pi
done
```

**Report angle:** Plot BER and bandwidth vs `probe_iters`. Shows the fundamental accuracy/speed tradeoff.

### Experiment Set 5: BER vs Message Length (4 runs)

```bash
for bits in 64 128 256 512; do
    ./build/demo/data_leakage --msg-bits $bits --probe-iters 5
done
```

**Report angle:** BER should stabilise with larger messages (law of large numbers).

After all runs, generate the comparison:

```bash
python3 scripts/compare_experiments.py
```

---

## Module Reference

### `src/common/config.h`
All hardware-dependent constants (page size, TLB geometry, ways/sets per level) and default parameter values. Edit this to match your GPU.

### `src/common/timer.cuh`
Device-side `tic()` reads the 64-bit SM clock via inline PTX. Host-side `CudaTimer` wraps CUDA events for wall-clock timing. `CUDA_CHECK` macro for error handling.

### `src/common/utils.cuh`
`uvm_alloc<T>(count)` / `uvm_free(ptr)` — managed-memory wrappers. `build_pointer_chain()` builds a seed-dependent randomised linked list across GPU pages. `calibrate_threshold(seed)` measures a TLB hit and miss and returns the midpoint.

### `src/common/experiment.cuh`
The experiment framework. `Experiment::init()` parses CLI args, generates seed, creates output directory, writes metadata. `Experiment::open_csv()` creates files inside the experiment directory. Every binary uses this.

### `src/attack/sync.cuh`
`ChannelCtrl` struct in UVM with `ready`/`ack`/`done` flags. Device-side `spin_wait()` busy-loops with `__threadfence_system()` for cross-stream visibility.

### `src/benchmark/pointer_chase.cu` (Task 2)
Single-thread pointer-chase kernel. Sweeps working-set size from 4 to `max_pages`. Outputs `latency_vs_pages.csv`.

### `src/benchmark/tlb_hierarchy.cu` (Task 3)
Stride × size sweep. Outputs a 3-column CSV for heatmap plotting.

### `src/eviction/eviction_set.cu` (Tasks 4-5)
Group-testing reduction to find minimal eviction sets. XOR analysis of page-frame numbers to infer TLB set-index bits.

### `src/eviction/shared_tlb.cu` (Task 6)
SM-pinned probe and evictor kernels. Measures cross-SM interference.

### `src/attack/prime_probe.cu` (Task 7)
50+ trials of Prime (fill TLB) → optional Victim → Probe (measure). Outputs per-trial latencies and summary statistics.

### `src/attack/trojan.cu` (Task 8)
Standalone sender test. Generates a random secret from the seed, logs it to file. Useful for verifying encoding logic independently.

### `src/attack/spy.cu` (Task 8)
Standalone receiver test. Runs probe-only measurements to characterise baseline spy latency.

### `src/demo/data_leakage.cu` (Tasks 8-11)
End-to-end covert channel. Calibrates → generates random secret → launches Trojan and Spy on separate streams → compares sent/received → computes BER and bandwidth → writes full report.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| `nvcc not found` | Install CUDA Toolkit from [nvidia.com](https://developer.nvidia.com/cuda-downloads) |
| `cudaMallocManaged not supported` | Update driver to 450+, ensure GPU is CC ≥ 6.0 |
| `error: sm_75 is not supported` | Change `-arch=sm_75` in Makefile to match your GPU |
| Eviction set too large or too small | Run benchmarks first, update `L3_TLB_WAYS` in `config.h` |
| BER > 10% | Increase `--probe-iters`, ensure no background GPU load |
| Spy hangs | Trojan and Spy must run concurrently — use `data_leakage` binary (separate streams), not standalone binaries |
| `compare_experiments.py` shows nothing | Run some experiments first — `experiments/` starts empty |

---

## References

- Nael Abu-Ghazaleh et al., "Exploiting GPU TLBs for Covert Communication"
- NVIDIA CUDA Programming Guide — Unified Memory, Multi-Process Service
- Osvik, Shamir, Tromer, "Cache Attacks and Countermeasures" (2006) — Prime+Probe methodology
