#pragma once

#include "types.h"

#include <cstdint>

void set_affinity_to_pcores(int nbPCores);

void output_image(const char* file_name, const int nx, const int ny,
    const int width, const int height, double* image);

void stencil_reference(const int nx, const int ny, const int width, const int height,
    double* image, double* result);

void stencil_naive_scalar_double(const int nx, const int ny, const int width, const int height,
    const double* __restrict image, double* __restrict result);

void stencil_naive_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result);

void stencil_aligned_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result);

void stencil_vectorized_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result);

void stencil_padding_scalar_float(const int width, const int height,
    const float* __restrict image, float* __restrict result);

void stencil_tiled_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result);

void stencil_naive_scalar_fp16(const int nx, const int ny, const int width, const int height,
    const uint16_t* __restrict image, uint16_t* __restrict result);

void stencil_naive_scalar_native_fp16(const int nx, const int ny, const int width, const int height,
    const fp16_t* __restrict image, fp16_t* __restrict result);

void stencil_naive_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_vectorized_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_layout_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_sliding_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_temporal_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_temporal_optimized_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_tiled_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_naive_xsimd_fp16(const int nx, const int ny, const int width, const int height,
    const uint16_t* __restrict image, uint16_t* __restrict result);

void stencil_naive_parallel_xsimd(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

void stencil_shared_parallel_xsimd(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

// MVSC ne definit pas __AVX2__ ou __AVX512F__ donc on definit nous meme USE_AVX2
// Dans le cmake je n'ai pas trouve comment detecte si le cpu supporte les instructions
// AVX512 donc ils sont toujours compiles avec. Verifier que le cpu les supportes avant
// d'appeler cette implementation sinon ca entraine un crash : 
#ifdef USE_AVX2
void stencil_avx2_naive_unaligned_double(const int nx, const int ny, const int width, 
    const int height, const double* __restrict image, double* __restrict result);

void stencil_avx2_fp16_storage_fp32_compute(
    int nx, int ny, int pitch, const uint16_t* __restrict in16, uint16_t* __restrict out16);

void stencil_prefetch_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result);

#if defined(__AVX512F__) || defined(USE_MSVC)
void stencil_avx512_naive_unaligned_double(const int nx, const int ny, const int width, 
    const int height, const double* image, double* result);
#endif

#endif
