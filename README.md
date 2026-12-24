# SGEMM from scratch on an RTX 4050 Laptop GPU

Hand-written CUDA SGEMM (C = A x B, FP32, square matrices), built up one optimization at a time and measured against cuBLAS. The structure follows Simon Boehm's worklog ("How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance"). Every kernel here was written and measured independently on one laptop GPU, and the later kernels were chosen from profiler findings on the earlier ones.

**Headline:** at N = 4096, the best kernel (vectorized memory access) reaches **6,046 GFLOPS, 82.8% of cuBLAS and about 59x the naive kernel.**

| # | Kernel | File | GFLOPS (N = 4096) | % of cuBLAS | Speedup vs previous |
|---|---|---|---|---|---|
| 1 | Naive (uncoalesced) | `1_naive_gemm.cu` | 102.7 | 1.4% | - |
| 2 | Global memory coalescing | `2_coalesced_gemm.cu` | 838.0 | 11.5% | 8.2x |
| 3 | Shared-memory tiling | `3_sharedmem_gemm.cu` | 951.3 | 13.0% | 1.14x |
| 4 | 1D blocktiling | `4_1D_Tiling_gemm.cu` | 2,799.3 | 38.3% | 2.94x |
| 5 | 2D blocktiling | `5_2D_Tiling_gemm.cu` | 4,170.1 | 57.1% | 1.49x |
| 6 | Vectorized memory access | `6_Vectorized_gemm.cu` | 6,045.8 | 82.8% | 1.45x |
| - | cuBLAS (`cublasSgemm`) | `cublas_gemm.cu` | 7,305.0 | 100% | - |

## Hardware and toolchain

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop (Ada Lovelace, compute capability 8.9) |
| SMs / CUDA cores | 20 / 2,560 |
| Max threads per block / per SM | 1,024 / 1,536 (queried with `cudaGetDeviceProperties`) |
| Registers per SM | 65,536 |
| Memory | 6 GB GDDR6, 192 GB/s, 12 MB L2 |
| Sustained clock under load | about 2.3 GHz (sampled with `nvidia-smi`); Nsight Compute reported 2.35 GHz during the Kernel 5 profile |
| Estimated FP32 peak | about 11.8 TFLOPS (20 SMs x 128 cores x 2 FLOPs x 2.3 GHz; an estimate, laptop clocks vary; 2.35 GHz would give 12.0) |
| Software | CUDA 13.4, MSVC (Visual Studio 18 Build Tools), Windows. Driver: 621.24 |

## Method

- **Size:** N = 4096 (about 137 GFLOP per multiply), FP32, unless stated otherwise.
- **Timing:** `cudaEvent`, warmup launch(es), then the average over repeated launches (10 for the kernels, 20 for cuBLAS at N >= 2048). Kernel time only, no host-device copies.
- **GFLOPS** = 2 * N^3 / time.
- **Build:** `nvcc -arch=native -O3 -Xptxas -v <file>.cu -o <name>.exe` (`-lcublas` for the cuBLAS benchmark). Kernel 3 uses `#define TILE`; the headline result is `TILE 16`.
- **cuBLAS reference:** `cublas_gemm.cu` calls `cublasSgemm` (default math mode) with the same inputs, timing method, and correctness check as Kernels 3-6: 18.814 ms, 7,305.0 GFLOPS at N = 4096, `Check OK`. An earlier cuBLAS measurement from a separate program with random inputs gave 7,387 to 7,460 GFLOPS (1 to 2% higher); I use the same-input number.
- **Run-to-run noise:** about 1%, since laptop clocks drift.
- **Inputs and correctness check differ between kernels** (see Limitations):
  - Kernels 1-2: constant inputs (A = 1, B = 2); check is `C[0] == 2N`.
  - Kernels 3-6 and cuBLAS: integer-valued varying inputs (`A[i] = i % 7 - 3`, `B[i] = i % 5 - 2`) so every sum is exact in FP32; the check compares 25 sampled elements (corners, edges, middle) exactly against a double-precision CPU reference.

## Kernel 1 to 2: global memory coalescing

The only change is which thread index selects the row and which selects the column. Neighboring threads in a warp then read neighboring addresses of B and C, so a warp's loads become one memory transaction instead of 32.

```cpp
// Kernel 1: uncoalesced
int row = blockIdx.x * blockDim.x + threadIdx.x;
int col = blockIdx.y * blockDim.y + threadIdx.y;

// Kernel 2: coalesced
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
```

Same arithmetic, same result, **8.2x faster** (102.7 to 838.0 GFLOPS at N = 4096; 93 to 734 GFLOPS at N = 1024).

Cross-check: Boehm's own naive kernel, built from his repo and run on this GPU, gave 101.7 GFLOPS at N = 4096, in line with my 102.7.

### Kernel 2: block-shape sweep

Kernels 1 and 2 use 40 registers per thread with no spills (`-Xptxas -v`). At 40 registers, a block size that divides 1,536 can fill all 1,536 thread slots of an SM (theoretical occupancy).

| Block | Threads | Blocks per SM | Resident threads per SM | Time (ms) | GFLOPS |
|---|---|---|---|---|---|
| 32x32 | 1,024 | 1 | 1,024 (67%) | 186.9 | 735.4 |
| 16x16 | 256 | 6 | 1,536 (100%) | 185.0 | 742.9 |
| 32x8 | 256 | 6 | 1,536 (100%) | 201.7 | 681.4 |
| 32x16 | 512 | 3 | 1,536 (100%) | 165.4 | 830.9 |
| **32x24** | 768 | 2 | 1,536 (100%) | **164.0** | **838.0** |

- 32x24 is 14% faster than 32x32. Blocks of 512 and 768 threads fill the SM and perform best.
- Occupancy is not the whole story: 16x16 and 32x8 both fill the SM yet differ by 9%, and 16x16 is no faster than the 67%-occupancy 32x32.
- Hypothesis (not verified with Nsight Compute): larger blocks ask the caches for fewer distinct values per output, so block shape affects reuse as well as occupancy.

## Kernel 3: shared-memory tiling

Each block loads a TILE x TILE tile of A and of B into `__shared__` memory, synchronizes, accumulates TILE products from the shared copy, then synchronizes again before the next tile overwrites it. Both tile loads are coalesced, and out-of-range threads load 0 so sizes that are not multiples of the tile size work.

| Tile / block | Threads per block | N = 1024 (GFLOPS) | N = 4096 (GFLOPS) | % of cuBLAS (4096) |
|---|---|---|---|---|
| 32x32 | 1,024 (1 per SM) | 933.4 | 940.6 | 12.9% |
| **16x16** | 256 (6 per SM) | **967.9** | **951.3** | **13.0%** |

- The two tile sizes are within about 1% at N = 4096, even though 16x16 raises theoretical occupancy from 67% to 100%. Smaller tiles halve the reuse per global load, which appears to cancel the occupancy gain (hypothesis, not profiled).
- `-Xptxas -v` for the 16x16 build: 37 registers per thread, 0 spills, 2,048 bytes of shared memory, 1 barrier.
- Each multiply-add in the inner loop needs two shared-memory reads, so the kernel is likely limited by shared-memory traffic rather than global memory. Kernel 3 plateaus near 950 GFLOPS (about 8% of estimated peak).
- The headline table uses the 16x16 result (best version) as Kernel 3.

## Kernel 4: 1D blocktiling

Each thread computes a strip of 8 outputs (8 rows of one column), keeping 8 accumulators in registers. In each K step a thread reads one value of `Bs` and reuses it for 8 values of `As`.

| Parameter | Configuration |
|---|---|
| Output tile per block | 64 x 64 |
| K step (BK) | 8 |
| Threads per block | 512 (1D) |
| Outputs per thread (TM) | 8 |
| Shared memory per block | 4 KB (`As[64][8]`, `Bs[8][64]`) |
| Registers per thread | 52 (0 spills, 1 barrier) |
| Theoretical occupancy | 2 blocks per SM, 1,024 resident threads (67%), limited by registers |
| N = 4096 | 49.097 ms, **2,799.3 GFLOPS**, 38.3% of cuBLAS |

- Each tile has 512 values, so each of the 512 threads loads exactly one value of each tile.
- Thread mapping: `threadCol = tid % 64`, `threadRow = tid / 64`; a thread owns rows `threadRow*8 ... +7` of column `threadCol` inside the tile.
- 2.94x Kernel 3 and 3.34x Kernel 2.
- Derived from the loop structure (not profiled): shared-memory reads per multiply-add fall from 2 to 1.125, and global loads per multiply-add from 0.125 (16x16 tile) to 0.031 (64x64 tile).

## Kernel 5: 2D blocktiling

Each thread computes an 8x8 patch (64 outputs). In each K step it loads 8 values of `As` and 8 of `Bs` into registers and multiplies every pair (an outer product): 64 multiply-adds for 16 shared-memory reads. The 128x128 tiles hold 1,024 values each, so each of the 256 threads loads four values per tile in strided passes.

| Parameter | Configuration |
|---|---|
| Output tile per block | 128 x 128 |
| K step (BK) | 8 |
| Threads per block | 256 (1D) |
| Outputs per thread | 8 x 8 = 64 |
| Shared memory per block | 8 KB (`As[128][8]`, `Bs[8][128]`) |
| Registers per thread | 96 (0 spills, 1 barrier) |
| Theoretical occupancy | 2 blocks per SM, 512 resident threads (33%), limited by registers |
| N = 4096 | 32.958 ms, **4,170.1 GFLOPS**, 57.1% of cuBLAS |

- 1.49x Kernel 4, 4.4x Kernel 3, and about 41x the naive kernel.
- Derived from the loop structure: shared-memory reads per multiply-add fall to 0.25, and global loads per multiply-add to 0.016.
- The register cost: 96 registers per thread (64 of them accumulators) allows only 2 blocks of 256 threads per SM.

### Kernel 5: Nsight Compute profile (N = 4096, one launch, `--set full`)

| Hypothesis | Measured | Verdict |
|---|---|---|
| Occupancy limited to 33% by registers | Theoretical 33.33%, achieved 33.05%; 96 registers/thread, block limit by registers = 2 | Confirmed |
| DRAM or L2 is the bottleneck | DRAM 17%, L2 12% of peak throughput | Rejected |
| FP32 pipeline saturated | Kernel reaches 33% of FP32 peak; FMA pipe 39% of cycles | Rejected |
| Shared-memory pipeline is the limiter | L1/TEX throughput 75.6% (highest unit); top stall is short scoreboard (shared memory), 4.0 of 8.25 cycles per issued instruction | Confirmed |
| Shared-memory bank conflicts | 3.2-way average; 50% of shared-load wavefronts are conflicts; Nsight estimates up to 38% (48% via source counters) speedup | Confirmed |
| Strided writes to C are inefficient | 4 of 32 bytes per sector used; 10% of global sectors are excess; estimated 9.3% whole-kernel speedup | Confirmed, small |
| Tail effect from block waves | 25.6 waves per SM at N = 4096 (not profiled at N = 1000) | Consistent |

Other measurements: 2.35 GHz SM clock; 34.14 ms kernel duration; issue slots busy 47%; one instruction issued per scheduler every 2.1 cycles with 0.85 eligible warps; about 70% of 3.05e9 executed instructions are FMAs (derived). Estimated speedups from different findings overlap and cannot be added.

Conclusion: the next bottleneck was the shared-memory path, not arithmetic or DRAM. Kernel 6 targets it.

### Kernel 5: register-cap experiment (`-maxrregcount`)

| Version | Registers | Spill stores / loads (bytes per thread) | Blocks per SM (theory) | Time (ms) | GFLOPS |
|---|---|---|---|---|---|
| base | 96 | 0 / 0 | 2 (33%) | 33.335 | 4,123.0 |
| cap 80 | 80 | 56 / 56 | 3 (50%) | 32.077 | 4,284.7 |
| cap 64 | 64 | 264 / 200 | 4 (67%) | 130.891 | 1,050.0 |

Each version was run once; base runs elsewhere varied by about 1%. Capping at 80 registers was about 4% faster despite small spills, and capping at 64 collapsed (4x slower), because the 64 accumulators alone fill the budget. Conclusion: occupancy is a small lever for this kernel, and register pressure from the 8x8 patch bounds the design. The 4% gain at cap 80 needs repeated runs to confirm.

## Kernel 6: vectorized memory access

Same 128x128 tile, BK = 8, and 8x8 patch per thread as Kernel 5. The changes target the Kernel 5 profile findings:

- **Transposed A tile** in shared memory (`As[BK][BM]`): the 8 values a thread needs per K step become 8 contiguous floats, read with two 128-bit loads instead of eight scalar loads, and the 2-way bank conflict on A (two row groups per warp mapping to the same banks) goes away.
- **`float4` global loads** for A and B: one 16-byte load per thread per tile instead of four scalar loads.
- **`float4` stores to C:** each thread's 8 outputs per row are contiguous, so two vector stores replace eight scalar ones (targeting the 4-of-32-bytes sector utilization).
- **Compile-time template flag** (`template <bool VEC>`): the `float4` path is used when n is a multiple of 4 (alignment and row-end requirements), and a scalar fallback handles any other n.
- `__align__(16)` on the shared arrays so the vector accesses are legal.

| N | Time (ms) | GFLOPS | % of cuBLAS |
|---|---|---|---|
| 1024 | 0.423 | 5,082.8 | see note |
| 4096 | 22.733 | **6,045.8** | **82.8%** |

Note: the N = 1024 cuBLAS number was only measured with the earlier random-input program (6,679 GFLOPS, which would give 76%); it has not been re-measured with the same-input benchmark.

- **1.45x Kernel 5 and about 59x the naive kernel at N = 4096**; cuBLAS is now 1.21x faster.
- Boehm's equivalent step on his A6000 (Kernel 5 to 6: 15,971.7 to 18,237.3 GFLOPS, about 1.14x) was smaller. A plausible reason for the larger gain here is that the Kernel 5 profile showed the shared-memory pipeline as the limiter, with the bank conflicts that the transposed tile removes. The profile below shows higher measured throughput, but it does not isolate how much each change contributed.
- Correctness: 25 sampled elements exact at N = 1024 and N = 4096.

### Kernel 6: Nsight Compute profile (N = 4096, one launch)

Full text output: `k6_details.txt`.

| Metric | Kernel 5 | Kernel 6 |
|---|---|---|
| Kernel duration | 34.14 ms | 22.73 ms |
| Registers per thread | 96 | 117 (0 spills) |
| Theoretical / achieved occupancy | 33.33% / 33.05% | 33.33% / 33.05% |
| L1/TEX throughput | 75.6% | 76.6% |
| L2 throughput | 12% | 15% |
| DRAM throughput | 17% | 26% |
| Issue slots busy | 47% | 57% |
| FMA pipe (share of cycles) | 39% | 50.5% |
| Warp cycles per issued instruction | 8.25 | 6.91 |
| Shared-load bank conflicts (average) | 3.2-way | 5.0-way |
| Bytes used per 32-byte sector, global stores | 4 | 16 |

- L1/shared memory is still the most utilized unit. DRAM is far from its peak.
- Shared loads still conflict: 40% of shared-load wavefronts are excess. Nsight estimates up to 31% speedup.
- Shared stores have 2.4-way conflicts (estimate: up to 26%). Likely cause (not verified in Source Counters): the scalar writes into the transposed `As`.
- Nsight still flags global stores (estimate: up to 38%), but excessive global sectors are only 2% of the total.
- Occupancy is still limited by registers (2 blocks per SM).
- Nsight's estimates overlap and cannot be added.

## Results at other sizes

| N | Kernel 4: ms / GFLOPS | Kernel 5: ms / GFLOPS | Kernel 6: ms / GFLOPS |
|---|---|---|---|
| 100 | 0.009 / 214.6 | 0.029 / 68.5 | not run |
| 1000 | 0.724 / 2,761.8 | 0.671 / 2,979.6 | not run |
| 1024 | not measured | 0.677 / 3,174.1 | 0.423 / 5,082.8 |
| 4096 | 49.097 / 2,799.3 | 32.958 / 4,170.1 | 22.733 / 6,045.8 |

All runs print `Check OK`. N = 100 and N = 1000 are not multiples of the tile sizes (64 and 128), so they exercise the bounds handling in the tile loads and output writes for Kernels 4 and 5.

- **N = 100 is not a meaningful throughput number:** about 2 MFLOP of work, a few microseconds of kernel time, and Kernel 5 launches a single block (using 1 of the 20 SMs).
- **Kernel 5's advantage shrinks at N = 1000** (1.08x Kernel 4, versus 1.49x at N = 4096). A possible explanation (hypothesis): it launches 64 blocks but only 40 are resident at a time (2 per SM), so the last round of 24 blocks leaves most of the GPU idle; at N = 4096 it launches 1,024 blocks, so the tail matters far less.

## Design comparison

Per-multiply-add figures are derived from the loop structure, not measured. Registers come from `-Xptxas -v`; occupancy is theoretical.

| Kernel | Tile of C per block | Threads | Outputs per thread | Registers per thread | Shared memory per block | Theoretical occupancy | Shared values read per multiply-add | Global loads per multiply-add |
|---|---|---|---|---|---|---|---|---|
| 1. Naive | 32x32 | 1,024 | 1 | 40 | 0 | 67% | - | no explicit reuse (served by L1/L2) |
| 2. Coalesced | 32x24 | 768 | 1 | 40 | 0 | 100% | - | no explicit reuse (served by L1/L2) |
| 3. Shared memory (16x16) | 16x16 | 256 | 1 | 37 | 2 KB | 100% | 2 | 0.125 |
| 4. 1D blocktiling | 64x64 | 512 | 8 | 52 | 4 KB | 67% | 1.125 | 0.031 |
| 5. 2D blocktiling | 128x128 | 256 | 64 | 96 | 8 KB | 33% | 0.25 (about 16 scalar reads per K step) | 0.016 |
| 6. Vectorized | 128x128 | 256 | 64 | 117 | 8 KB | 33% | 0.25 (4 vector loads per K step) | 0.016 |

Each step trades more registers per thread (and lower occupancy) for more data reuse per loaded value, and Kernel 6 keeps Kernel 5's reuse while issuing fewer, wider memory instructions.

## Bugs and lessons

- **Barrier placement (Kernel 3).** My first version put the second `__syncthreads()` inside the K loop, so it ran 32 times per tile instead of once. Results stayed correct, but speed was 489 GFLOPS, which made shared memory look slower than the coalesced kernel. Moving the barrier after the loop nearly doubled the speed to 940 GFLOPS.
- **Missing start event.** A timing loop without `cudaEventRecord(start)` reported 0 ms and infinite GFLOPS.
- **Wrong tile-load stride (Kernel 5).** The B-tile loop stepped by `NTHREADS / BK` (32) instead of `NTHREADS / BN` (2), leaving six of eight B rows uninitialized.
- **Typo in the K-slice offset (Kernel 6).** `k0` was written as `tid + BK` instead of `t * BK`, so each thread's `float4` load address was misaligned and the kernel failed with "misaligned address". Even without the crash, the block would never have advanced along K.
- **Weak correctness checks hide bugs.** With constant inputs, many indexing mistakes still give the right answer. A CPU reference that summed only five terms also reported failures for a correct kernel. The final check uses varying inputs, exact comparison, and the full-length dot product.
- **Integer overflow in the FLOP count.** In Boehm's repo on Windows, `double flops = 2 * m * n * k;` computes the product in 32-bit `int` before converting, giving negative or zero GFLOPS at N >= 1024. Writing `2.0 * m * n * k` fixes it.

## Reproducing Boehm's repo on Windows

His repo targets Linux. To build the `sgemm` target on Windows with CUDA 13.4 and MSVC I needed to:

- remove the Linux-only `sys/time.h` and `unistd.h` includes and add a small `gettimeofday` shim (using its own `timeval`-like type, because the Windows SDK already defines `timeval`);
- pass `/Zc:preprocessor` to the host compiler (required by the CCCL headers in recent CUDA toolkits);
- define `uint` as `unsigned` (`-Duint=unsigned`);
- add `#include <string>` in `sgemm.cu` and fix the FLOP-count overflow above;
- build in Release (the default Debug configuration adds `-G`, which disables device optimizations).

## Limitations

- Correctness checks differ between kernels: Kernels 1-2 only check `C[0]`; Kernels 3-6 check 25 sampled elements, not the full matrix.
- Edge sizes (N not a multiple of the tile size) were tested for Kernels 4 and 5 (N = 100, 1000), but not yet for Kernel 6, and its scalar fallback path (n not a multiple of 4) has not been run.
- Kernels 1-2 used constant inputs and Kernels 3-6 plus cuBLAS use the varying pattern. Laptop power and clocks can depend on input values, so speedups across that boundary (Kernel 2 to 3 in particular) need a same-input re-measurement, and the percent-of-cuBLAS for Kernels 1-2 compares different inputs.
- The Kernel 6 profile does not separate the effect of each of its changes.
- Percent-of-peak figures use an estimated sustained clock; occupancy figures are theoretical (computed from registers per thread and thread slots), not measured.
- One machine only; absolute numbers will differ on other GPUs.

## Next

- Run Kernel 6 at N = 100, 129, 130, 1000; reduce the remaining shared-memory bank conflicts.
- Autotune tile and thread-patch sizes (`BM`, `BN`, `BK`, `TM`, `TN`) and add warptiling (Boehm reached 84.8% and 93.7% of his cuBLAS with these steps).
- Tensor-core version (WMMA) in FP16 or TF32, compared against cuBLAS in the same precision.
- Fused epilogue (bias + activation) and rectangular shapes from real LLMs (for example M = 4096, K = 4096, N = 14336, and skinny M = 16) next to square ones.
- Triton version for comparison.