#include <benchmark/benchmark.h>
#include <vector>
#include <string>
#include <thread>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>

#ifdef _OPENMP
    #include <omp.h>
#endif

#if defined(_MSC_VER)
    #include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
    #if defined(__x86_64__) || defined(__i386__)
        #include <cpuid.h>
    #endif
#endif

#if defined(__APPLE__)
    #include <sys/types.h>
    #include <sys/sysctl.h>
#endif

#include <fstencil/stencil.h>
#include <fstencil/matrix.h>

// --------- Contexte build pour enrichir la sortie ----------
#ifndef BUILD_TYPE
    #define BUILD_TYPE "unknown"
#endif
#ifndef CONFIG_COMPILER
    #define CONFIG_COMPILER "unknown"
#endif
#ifndef CXX_COMPILER
    #define CXX_COMPILER "unknown"
#endif
#ifndef CXX_FLAGS
    #define CXX_FLAGS ""
#endif


static std::unique_ptr<MatrixBase> g_image;
static std::unique_ptr<MatrixBase> g_tmp;
static std::string g_impl_name = "reference";

using benchmark::AddCustomContext;

static std::string trim_copy(std::string s) 
{
    const auto first = s.find_first_not_of(" \t\r\n");
    const auto last  = s.find_last_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    return s.substr(first, last - first + 1);
}

static std::string cpu_model_string() 
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    // ----- x86/x64 : brand string via CPUID 0x80000002..4 -----
    char brand[49] = {};
    bool ok = false;
    #if defined(_MSC_VER)
        int regs[4] = {0};
        __cpuid(regs, 0x80000000);
        unsigned nEx = static_cast<unsigned>(regs[0]);
        if (nEx >= 0x80000004) {
            int* p = reinterpret_cast<int*>(brand);
            __cpuid(regs, 0x80000002); std::memcpy(p, regs, 16); p += 4;
            __cpuid(regs, 0x80000003); std::memcpy(p, regs, 16); p += 4;
            __cpuid(regs, 0x80000004); std::memcpy(p, regs, 16);
            ok = true;
        }
    #elif defined(__GNUC__) || defined(__clang__)
        unsigned int eax, ebx, ecx, edx;
        unsigned int nEx = __get_cpuid_max(0x80000000u, nullptr);
        if (nEx >= 0x80000004u) 
        {
            char* p = brand;
            __get_cpuid(0x80000002u, &eax, &ebx, &ecx, &edx); std::memcpy(p,   &eax, 4); std::memcpy(p+4,  &ebx, 4); std::memcpy(p+8,  &ecx, 4); std::memcpy(p+12, &edx, 4); p += 16;
            __get_cpuid(0x80000003u, &eax, &ebx, &ecx, &edx); std::memcpy(p,   &eax, 4); std::memcpy(p+4,  &ebx, 4); std::memcpy(p+8,  &ecx, 4); std::memcpy(p+12, &edx, 4); p += 16;
            __get_cpuid(0x80000004u, &eax, &ebx, &ecx, &edx); std::memcpy(p,   &eax, 4); std::memcpy(p+4,  &ebx, 4); std::memcpy(p+8,  &ecx, 4); std::memcpy(p+12, &edx, 4);
            ok = true;
        }
    #endif
    std::string s = ok ? std::string(brand) : std::string("x86 (brand unknown)");
    return trim_copy(s);
#elif defined(__aarch64__) || defined(_M_ARM64)
    // ----- ARM64 : Linux /proc/cpuinfo, macOS sysctl, Windows fallback -----
    #if defined(__APPLE__)
        char buf[256] = {};
        size_t len = sizeof(buf);
        if (sysctlbyname("hw.model", buf, &len, nullptr, 0) == 0) return trim_copy(std::string(buf));
        len = sizeof(buf);
        if (sysctlbyname("machdep.cpu.brand_string", buf, &len, nullptr, 0) == 0) return trim_copy(std::string(buf));
        return "Apple Silicon (unknown model)";
    #elif defined(_WIN32)
        // Windows ARM64 : CPUID brand non standard → on renvoie un libellé générique.
        return "ARM64 Windows (model unknown)";
    #else
        std::ifstream f("/proc/cpuinfo");
        std::string line, model;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0 || line.rfind("Hardware", 0) == 0) {
                auto pos = line.find(':');
                if (pos != std::string::npos) model = trim_copy(line.substr(pos + 1));
            }
        }
        if (model.empty()) model = "ARM64 (unknown model)";
        return model;
    #endif
#else
    return "Unknown CPU";
#endif
}

static void AddRunContext() 
{
    AddCustomContext("build_type", BUILD_TYPE);
    AddCustomContext("config_compiler", CONFIG_COMPILER);
    AddCustomContext("compiler", CXX_COMPILER);
    AddCustomContext("cxx_flags", CXX_FLAGS);
    AddCustomContext("cpu_model", cpu_model_string());
    AddCustomContext("impl", g_impl_name);
    AddCustomContext("dtype", g_image->getDTypeStr());

#ifdef USE_AVX2
    AddCustomContext("simd", "AVX2");
#elif defined(USE_NEON)
    AddCustomContext("simd", "NEON");
#else
    AddCustomContext("simd", "generic");
#endif
    AddCustomContext("hw_threads", std::to_string(std::thread::hardware_concurrency()));
#ifdef _OPENMP
    AddCustomContext("openmp", "on");
    AddCustomContext("omp_threads", std::to_string(omp_get_max_threads()));
#else
    AddCustomContext("openmp", "off");
    AddCustomContext("omp_threads", "0");
#endif

    AddCustomContext("os", 
#if defined(_WIN32) 
        "Windows"
#elif defined(__APPLE__)
        "macOS"
#elif defined(__linux__)
        "Linux"
#else
        "UnknownOS"
#endif
    );
}

// Buffer pour “casser” le cache LLC entre itérations (cold runs)
static void trash_last_level_cache(std::vector<uint8_t>& buf) 
{
    volatile uint8_t sum = 0;
    const size_t step = 64;
    for (size_t i = 0; i < buf.size(); i += step) sum += buf[i];
    benchmark::DoNotOptimize(sum);
}

// --------- Kernel bench : 2 appels par itération, init hors timing ----------
static void BM_Stencil_TwoCallsPerIter(benchmark::State& state) 
{
    const int nx = static_cast<int>(state.range(0));
    const int ny = static_cast<int>(state.range(1));
    const int niters = static_cast<int>(state.range(2));
    const int width = nx;
    const int height = ny;

    g_image->resize(width, height);
    g_tmp->resize(width, height);

    std::vector<uint8_t> trash(64ull * 1024 * 1024, 1u);

    constexpr int STENCIL_POINTS = 5;
    const double elem_bytes = g_image->getDTypeSize();

    // 2 passes/iter
    const double elements_per_iter = static_cast<double>(nx) * ny * 2.0 * niters;
    // lecture voisins + 1 écriture (approx)
    const double bytes_per_elem = static_cast<double>(STENCIL_POINTS + 1) * elem_bytes;
    const double bytes_total = elements_per_iter * bytes_per_elem;

    const double flops_per_elem = 2.0 * (STENCIL_POINTS - 1) + 1.0;
    const double flops_total = elements_per_iter * flops_per_elem;

    // 40 + 16 = 56 B (RFO amorti)
    const double bytes_dram_per_elem = STENCIL_POINTS * elem_bytes + 16.0;
    const double bytes_dram_total = elements_per_iter * bytes_dram_per_elem;

    for (auto _ : state)
    {
        // Ne pas mesurer l'init :
        state.PauseTiming();

        g_image->initializeImage();

        trash_last_level_cache(trash);
        state.ResumeTiming();

        // Mesurer uniquement les appels stencil_reference :
        for (int t = 0; t < niters; t++) 
        {
            g_image->applyStencil(*g_tmp);
            g_tmp->applyStencil(*g_image);
        }
    }

    // Compteurs (visibles dans CSV/JSON)
    state.counters["nx"] = nx;
    state.counters["ny"] = ny;
    state.counters["niters"] = niters;

    state.counters["elements/s"] = benchmark::Counter(elements_per_iter, benchmark::Counter::kIsRate);
    state.counters["GB/s"] = benchmark::Counter(bytes_total, 
        benchmark::Counter::kIsRate, benchmark::Counter::kIs1024);
    state.counters["GB/s_dram"]  = benchmark::Counter(bytes_dram_total, 
        benchmark::Counter::kIsRate, benchmark::Counter::kIs1024);
    state.counters["GFLOP/s"] = benchmark::Counter(flops_total, benchmark::Counter::kIsRate) / 1e9;

    // Débit logique : 2 passes * nx*ny * niters
    const double elements = static_cast<double>(nx) * ny * 2.0 * niters;
    state.SetItemsProcessed(static_cast<int64_t>(elements));
    state.SetBytesProcessed(static_cast<int64_t>(elements * elem_bytes));
}

static bool select_implementation(const std::string& impl)
{
    if (impl == "reference") {
        g_image = std::make_unique<MatrixReference>();
        g_tmp = std::make_unique<MatrixReference>();
    } 
    else if (impl == "naive_scalar_double") {
        g_image = std::make_unique<MatrixDouble>();
        g_tmp = std::make_unique<MatrixDouble>();
    } 
    else if (impl == "naive_scalar_float") {
        g_image = std::make_unique<MatrixFloat>();
        g_tmp = std::make_unique<MatrixFloat>();
    } 
    else if (impl == "aligned_scalar_float") 
    {
        g_image = std::make_unique<MatrixAlignedFloat>();
        g_tmp = std::make_unique<MatrixAlignedFloat>();
    }
    else if (impl == "vectorized_scalar_float") 
    {
        g_image = std::make_unique<MatrixVectorizedFloat>();
        g_tmp = std::make_unique<MatrixVectorizedFloat>();
    }
    else if (impl == "padding_scalar_float") 
    {
        g_image = std::make_unique<MatrixPaddingFloat>();
        g_tmp = std::make_unique<MatrixPaddingFloat>();
    }
    else if (impl == "tiled_scalar_float") 
    {
        g_image = std::make_unique<MatrixTiledFloat>();
        g_tmp = std::make_unique<MatrixTiledFloat>();
    }
    else if (impl == "naive_xsimd_float") 
    {
        g_image = std::make_unique<MatrixXsimdFloat>();
        g_tmp = std::make_unique<MatrixXsimdFloat>();
    }
    else if (impl == "vectorized_xsimd_float") 
    {
        g_image = std::make_unique<MatrixVectorizedXsimdFloat>();
        g_tmp = std::make_unique<MatrixVectorizedXsimdFloat>();
    }
    else if (impl == "tiled_xsimd_float") 
    {
        g_image = std::make_unique<MatrixTiledXsimdFloat>();
        g_tmp = std::make_unique<MatrixTiledXsimdFloat>();
    }
    else if (impl == "layout_xsimd_float") 
    {
        g_image = std::make_unique<MatrixLayoutXsimdFloat>();
        g_tmp = std::make_unique<MatrixLayoutXsimdFloat>();
    }
    else if (impl == "sliding_xsimd_float") 
    {
        g_image = std::make_unique<MatrixSlidingXsimdFloat>();
        g_tmp = std::make_unique<MatrixSlidingXsimdFloat>();
    }
    else if (impl == "naive_scalar_fp16") 
    {
        g_image = std::make_unique<MatrixFP16>();
        g_tmp = std::make_unique<MatrixFP16>();
    }
    else if (impl == "naive_scalar_native_fp16") 
    {
        g_image = std::make_unique<MatrixNativeFP16>();
        g_tmp = std::make_unique<MatrixNativeFP16>();
    }
    else if (impl == "naive_xsimd_fp16") 
    {
        g_image = std::make_unique<MatrixXsimdFP16>();
        g_tmp = std::make_unique<MatrixXsimdFP16>();
    }
    else if (impl == "naive_parallel_xsimd") 
    {
        g_image = std::make_unique<MatrixNaiveParallelXsimd>();
        g_tmp = std::make_unique<MatrixNaiveParallelXsimd>();
    }
    else if (impl == "shared_parallel_xsimd") 
    {
        g_image = std::make_unique<MatrixSharedParallelXsimd>();
        g_tmp = std::make_unique<MatrixSharedParallelXsimd>();
    }
#ifdef USE_AVX2
    else if (impl == "avx2_naive_unaligned_double") {

    }
    else if (impl == "prefetch_xsimd_float") 
    {
        g_image = std::make_unique<MatrixPrefetchXsimdFloat>();
        g_tmp = std::make_unique<MatrixPrefetchXsimdFloat>();
    }
    #if defined(__AVX512F__) || defined(USE_MSVC)
    else if (impl == "avx512_naive_unaligned_double") {

    }
    #endif
#endif
    else {
        std::cerr << "Erreur : implémentation inconnue '" << impl << "'\n";
        return false;
    }

    g_impl_name = impl;
    return true;
}

int main(int argc, char** argv) 
{
    if (argc < 2)
    {
        std::cerr << "Usage: " << argv[0] << " implementation [--benchmark-options]\n";
        return EXIT_FAILURE;
    }

    std::string impl = argv[1];
    if (!select_implementation(impl))
        return EXIT_FAILURE;

    AddRunContext();

    const std::vector<int64_t> sizes = {32, 64, 256, 512, 1024, 2048, 4096, 8000};
    const std::vector<int64_t> iters = {10, 50, 100};

#ifdef FSTENCIL_AFFINITY_ON
    set_affinity_to_pcores(8);
#endif

    for (int64_t nx : sizes) 
    {
        for (int64_t ny : sizes) 
        //int64_t ny = nx;
        {
            for (int64_t nit : iters) 
            {
                benchmark::RegisterBenchmark(("Stencil/" + g_impl_name).c_str(), &BM_Stencil_TwoCallsPerIter)
                    ->ArgNames({"nx","ny","niters"})
                    ->Args({nx, ny, nit})
                    ->UseRealTime();
            }
        }
    }
    
    benchmark::Initialize(&argc, argv);
    benchmark::RunSpecifiedBenchmarks();

    return 0;
}
