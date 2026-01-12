#include <fstencil/stencil.h>
#include <fstencil/matrix.h>

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <chrono>
#include <string>
#include <stdlib.h>
#include <cstdint>
#include <memory>

#include <omp.h>

#include <benchmark/benchmark.h>

constexpr const char* OUTPUT_FILE = "stencil.pgm";

int main(int argc, char* argv[])
{
    auto startInit = std::chrono::high_resolution_clock::now();

    if (argc != 5) {
        std::cerr << "Usage: " << argv[0] << " implementation nx ny niters\n";
        std::cerr << "  where implementation ∈ {reference, avx2_naive_unaligned_double}\n";
        return EXIT_FAILURE;
    }

    int nx = std::atoi(argv[2]);
    int ny = std::atoi(argv[3]);
    int niters = std::atoi(argv[4]);
    std::string impl = argv[1];

#ifdef FSTENCIL_AFFINITY_ON
    set_affinity_to_pcores(8);
#endif

    std::unique_ptr<MatrixBase> image;
    std::unique_ptr<MatrixBase> tmp;

    if (impl == "reference") 
    {
        image = std::make_unique<MatrixReference>(nx, ny);
        tmp = std::make_unique<MatrixReference>(nx, ny);
    }
    else if (impl == "naive_scalar_double") 
    {
        image = std::make_unique<MatrixDouble>(nx, ny);
        tmp = std::make_unique<MatrixDouble>(nx, ny);
    }
    else if (impl == "naive_scalar_float") 
    {
        image = std::make_unique<MatrixFloat>(nx, ny);
        tmp = std::make_unique<MatrixFloat>(nx, ny);
    }
    else if (impl == "aligned_scalar_float") 
    {
        image = std::make_unique<MatrixAlignedFloat>(nx, ny);
        tmp = std::make_unique<MatrixAlignedFloat>(nx, ny);
    }
    else if (impl == "vectorized_scalar_float") 
    {
        image = std::make_unique<MatrixVectorizedFloat>(nx, ny);
        tmp = std::make_unique<MatrixVectorizedFloat>(nx, ny);
    }
    else if (impl == "padding_scalar_float") 
    {
        image = std::make_unique<MatrixPaddingFloat>(nx, ny);
        tmp = std::make_unique<MatrixPaddingFloat>(nx, ny);
    }
    else if (impl == "tiled_scalar_float") 
    {
        image = std::make_unique<MatrixTiledFloat>(nx, ny);
        tmp = std::make_unique<MatrixTiledFloat>(nx, ny);
    }
    else if (impl == "naive_xsimd_float") 
    {
        image = std::make_unique<MatrixXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixXsimdFloat>(nx, ny);
    }
    else if (impl == "vectorized_xsimd_float") 
    {
        image = std::make_unique<MatrixVectorizedXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixVectorizedXsimdFloat>(nx, ny);
    }
    else if (impl == "tiled_xsimd_float") 
    {
        image = std::make_unique<MatrixTiledXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixTiledXsimdFloat>(nx, ny);
    }
    else if (impl == "layout_xsimd_float") 
    {
        image = std::make_unique<MatrixLayoutXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixLayoutXsimdFloat>(nx, ny);
    }
    else if (impl == "sliding_xsimd_float") 
    {
        image = std::make_unique<MatrixSlidingXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixSlidingXsimdFloat>(nx, ny);
    }
    else if (impl == "temporal_xsimd_float") 
    {
        image = std::make_unique<MatrixTemporalXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixTemporalXsimdFloat>(nx, ny);
    }
    else if (impl == "temporal_optimized_xsimd_float") 
    {
        image = std::make_unique<MatrixTemporalOptimizedXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixTemporalOptimizedXsimdFloat>(nx, ny);
    }
    else if (impl == "naive_scalar_fp16")
    {
        image = std::make_unique<MatrixFP16>(nx, ny);
        tmp = std::make_unique<MatrixFP16>(nx, ny);
    }
    else if (impl == "naive_scalar_native_fp16")
    {
        image = std::make_unique<MatrixNativeFP16>(nx, ny);
        tmp = std::make_unique<MatrixNativeFP16>(nx, ny);
    }
    else if (impl == "naive_xsimd_fp16") 
    {
        image = std::make_unique<MatrixXsimdFP16>(nx, ny);
        tmp = std::make_unique<MatrixXsimdFP16>(nx, ny);
    }
    else if (impl == "naive_parallel_xsimd") 
    {
        image = std::make_unique<MatrixNaiveParallelXsimd>(nx, ny);
        tmp = std::make_unique<MatrixNaiveParallelXsimd>(nx, ny);
    }
    else if (impl == "shared_parallel_xsimd") 
    {
        image = std::make_unique<MatrixSharedParallelXsimd>(nx, ny);
        tmp = std::make_unique<MatrixSharedParallelXsimd>(nx, ny);

        omp_set_nested(1);
        //omp_set_max_active_levels(2);
        //omp_set_max_active_levels(2);
    }
#ifdef USE_AVX2
    else if (impl == "avx2_naive_unaligned_double") 
    {

    }
    else if (impl == "prefetch_xsimd_float") 
    {
        image = std::make_unique<MatrixPrefetchXsimdFloat>(nx, ny);
        tmp = std::make_unique<MatrixPrefetchXsimdFloat>(nx, ny);
    }
    #if defined(__AVX512F__) || defined(USE_MSVC)
    else if (impl == "avx512_naive_unaligned_double") 
    {

    }
    #endif
#endif
    else 
    {
        std::cerr << "Unknown implementation: " << impl << "\n";
        return EXIT_FAILURE;
    }

    image->initializeImage();

    auto endInit = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsedInit = endInit - startInit;

    std::cout << "Init time: " << elapsedInit.count() << " s" << std::endl;

    /*
    float* ptr = reinterpret_cast<float*>(image->data());
    std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(&ptr[8]);
    std::cout << "image alignment: " << (addr % 32) << std::endl;
    std::cout.flush();
    */
   
    auto start = std::chrono::high_resolution_clock::now();

    for (int t=0; t < niters; t++) 
    {
        image->applyStencil(*tmp);
        tmp->applyStencil(*image);
    }

    benchmark::ClobberMemory();

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> elapsed = end - start;

    std::cout << "------------------------------------\n";
    std::cout << " implementation: " << impl << "\n";
    std::cout << " runtime: " << elapsed.count() << " s\n";
    std::cout << "------------------------------------\n";

    image->toOutputImage(OUTPUT_FILE);
    
    return EXIT_SUCCESS;
}
