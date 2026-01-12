# Project CHPS0903 : Optimized 5-Point Stencil on CPU (5th year – 1st semester)

Supervisor : Clement Foyer<br>
CHPS0903: Architecture des processeurs et optimisation<br>
Master's Degree in High-Performance Computing and Simulation<br>
University of Reims Champagne-Ardenne<br>
2025

## Project Overview

This project studies and optimizes a 5-point stencil computation on modern CPU architectures.
Stencil kernels are widely used in scientific computing, image processing, and simulations, but they are extremely sensitive to memory bandwidth, cache behavior and SIMD vectorization.

Starting from a naïve scalar implementation, this project progressively applies:
- loop reordering
- data type reduction (double → float → fp16)
- explicit SIMD vectorization
- cache-aware tiling
- memory layout transformations
- OpenMP parallelization

The goal is to understand where performance is really lost on CPUs and how far we can push the hardware using low-level optimizations and modern compilers.

Performance is measured using Google Benchmark and analyzed using Intel Advisor & VTune.

## Key Features

- 5-point stencil solver (2D grid, iterative)
- Multiple implementations:
    - Scalar (double, float, fp16)
    - SIMD-vectorized
    - Xsimd-based vectorization
    - Cache-tiled versions
    - Custom memory layout version
    - Sliding-window SIMD reuse
- Precision vs performance study (FP64 / FP32 / FP16)
- SIMD vectorization
- Cache-aware tiling strategy
- Custom aligned memory layout
- Temporal blocking
- Multi-threading with OpenMP
- Automated benchmarking with Google Benchmark
- Profiling with Intel Advisor / VTune
- Cross-platform: Windows & Linux, multiple compilers

## Performance Evolution

Optimizations progressively reduce execution time on an 8000×8000 grid (200 stencil iterations):

| Implementation | PC ICX Windows | Roméo 2025 ARM LLVM | Roméo 2025 x64 LLVM |
|----------------|----------------|---------------------|---------------------|
| naive_scalar_double | 9.74 s | 19.2 s | 11.35 s |
| naive_scalar_float | 4.63 s | 4.06 s | 4.4 s |
| aligned_scalar_float | 4.30 s | 3.18 s | 4.02 s |
| naive_xsimd_float | 4.21 s | 3.20 s | 3.92 s |
| layout_xsimd_float | 4.18 s | 3.11 s | 4.00 s |
| sliding_xsimd_float | 3.99 s | 3.00 s | 3.80 s |
| temporal_optimized_xsimd_float | 2.63 s | 4.00 s | 2.34 s |

## Optimization Highlights

1. Memory Access & Loop Order

The original implementation iterated columns first, destroying cache locality.
Simply swapping loops already gives a large speedup by making accesses contiguous.

2. Precision Reduction

Using `float` instead of `double`:
- halves memory traffic
- doubles SIMD width
- improves cache efficiency

FP16 was tested but suffers from:
- conversion overhead (no native FP16 on most CPUs)
- numerical instability after many iterations

<figure style="text-align:center;">
    <img src="rapport/stencil_fp16.png" width="800">
    <figcaption>
        Comparison of the Stencil result via FP16 to the reference on an 8000x8000 matrix and 200 iterations of Stencil.
    </figcaption>
</figure>

3. SIMD Vectorization

The code is vectorized using:
- compiler auto-vectorization
- explicit SIMD via Xsimd

Xsimd allows control over:
- alignment
- batch size (AVX2, AVX-512, etc.)
- masked loads vs aligned loads

4. Cache-aware Tiling

Large matrices exceed L1 cache.
Columns are tiled so that rows fit into L1, minimizing reloads from L2/L3.

5. Custom Memory Layout

A 3D layout reorganizes rows into SIMD-friendly blocks so that:
- left, center, and right neighbors are aligned
- redundant loads are removed
- only one new SIMD load is needed per iteration

<figure style="text-align:center;">
    <img src="rapport/layout.png" width="700">
    <figcaption>
        Diagram of a 3-point stencil calculation for a vector of size 12 on a naive vs. custom memory layout. The vectorized instructions store 4 elements.
    </figcaption>
</figure>

This drastically reduces pressure on:
- SIMD registers
- L1 cache

6. Temporal blocking

Compute two stencil iterations per pass using a two-cell halo to reduce memory traffic.

## Multi-Threading

OpenMP is used to parallelize over rows.

Two strategies were explored:

- Blocked row distribution to limit cache duplication
- Cache-aware sharing (theoretical, limited by OpenMP affinity)

Results show that memory bandwidth quickly becomes the bottleneck.

On large CPUs:

- x64 machines saturate around 4 threads
- NVIDIA Grace CPU saturates around 16 threads

<figure style="text-align:center;">
    <img src="rapport/threads_accel.png">
    <figcaption>
        Execution time and execution speedup as a function of the number of threads of the version "naive_parallel_xsimd" on an 8000x8000 matrix with 200 iterations of Stencil.
    </figcaption>
</figure>

## Profiling

Intel Advisor and VTune were used to analyze:
- memory access patterns
- SIMD efficiency
- cache pressure
- roofline models

The optimized version is shown to be memory-bandwidth bound, with stores alone accounting for ~58% of execution time.

<figure style="text-align:center;">
    <img src="rapport/roofl.png">
    <figcaption>
        Memory roofline analyzed by Intel Advisor of the "sliding_xsimd_float" version applied to an 8000x8000 matrix.
    </figcaption>
</figure>

## Project Structure

```
Code/
├── src/ : All stencil implementations
├── include/fstencil/ : All header files
├── benchmarks/ : Google Benchmark configurations and Python, bash scripts
├── cmake/CompilerFlags.cmake : CMake to configure compilation flags
├── references/ : Reference stencil outputs
├── external/ : Xsimd and Google Benchmark
├── build/ : CMake build directory
└── rapport/CHPS0903_rapport_KRUK_Timothe.pdf : Full PDF report, figures, profiling screenshots
```

## Compilation

Requires:
- CMake ≥ 3.10
- C++ compiler (ICX, LLVM, GCC or MSVC)
- OpenMP
- Google Benchmark
- XSimd

Google Benchmark and XSimd are not included directly in the repository and must be fetched using:

```bash
git submodule update --init --recursive
```

To generate and compile the project:

```bash
cmake -DCMAKE_BUILD_TYPE=Release -DCONFIG_COMPILER=<config_compiler> -FLAG_CONFIG_COMPILER=<flag_config_compiler> ..
cmake --build . --parallel
```

Where `<config_compiler>` can be one of:
- `not_optimized`: Debug-friendly, no optimizations
- `medium`: Balanced performance and numerical stability
- `fast`: High-performance optimized build
- `aggressive`: Maximum performance
- `none`: Default compiler settings

Where `<flag_config_compiler>` can be one of (default : `none`):
- `vtune-profiling`: Enable VTune-compatible debug and profiling flags
- `ipgo-gen`: Generate profile data (Intel PGO)
- `ipgo-use`: Use collected profile data
- `hwpgo-gen`: Hardware PGO via VTune
- `hwpgo-use`: Apply VTune hardware profile data
- `none`: No flags

## Execution

Format:

```bash
main_stencil <version> <width> <height> <iterations>
```

Where `<version>` can be one of:
- Scalar and baseline implementations:
    - `reference`
    - `naive_scalar_double`
    - `naive_scalar_float`
    - `aligned_scalar_float`
    - `vectorized_scalar_float`
    - `tiled_scalar_float`
    - `padding_scalar_float`
- Half-precision variants:
    - `naive_scalar_fp16`
    - `naive_scalar_native_fp16`
    - `naive_xsimd_fp16`
- XSIMD-based vectorized kernels:
    - `naive_xsimd_float`
    - `vectorized_xsimd_float`
    - `tiled_xsimd_float`
    - `layout_xsimd_float`
    - `sliding_xsimd_float`
    - `temporal_xsimd_float`
    - `temporal_optimized_xsimd_float`
    - `prefetch_xsimd_float`
- OpenMP-parallel implementations:
    - `naive_parallel_xsimd`
    - `shared_parallel_xsimd`

Where `<width>` and `<height>` define the 2D grid resolution. The solver is initialized with a checkerboard pattern, which is used to visualize diffusion and validate numerical behavior.

Where `<iterations>` specifies the number of solver steps. One iteration corresponds to two stencil time steps. Warning: `temporal_xsimd_float` performs two internal stencil.

## Benchmarking

Run automated benchmarks:

```bash
./tools/campagne.sh [<version> | ...]
```

Analyze results:

```bash
python tools/analyse_single_benchmark.py bench_results/<version>/stencil_bench.csv
```

## Resources

Full report (in french, with diagrams, benchmarks and profiling): [Project Report (PDF & French)](./rapport/CHPS0903_rapport_KRUK_Timothe.pdf)
