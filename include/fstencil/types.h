#pragma once


#include <cstddef>
#include <cstdlib>
#include <cstdint>

#if defined(_MSC_VER)
#include <malloc.h>   // necessaire pour _aligned_malloc / _aligned_free
#endif

#include <xsimd/xsimd.hpp>

#if defined(__GNUC__) || defined(__clang__)
#   define ASSUME_ALIGNED(ptr, align) (ptr = (decltype(ptr))__builtin_assume_aligned(ptr, align))
#elif defined(_MSC_VER)
#   define ASSUME_ALIGNED(ptr, align) __assume(((uintptr_t)(ptr) & ((align)-1)) == 0)
#else
#   define ASSUME_ALIGNED(ptr, align)
#endif

#if defined(__clang__)
#   define ASSUME(expr) __builtin_assume(expr)
#elif defined(__GNUC__)
#   define ASSUME(expr) ((expr) ? static_cast<void>(0) : __builtin_unreachable())
#elif defined(_MSC_VER)
#   define ASSUME(expr) __assume(expr)
#else
#   define ASSUME(expr) ((void)0)
#endif

inline double* aligned_alloc_double(size_t n) 
{
#if defined(_MSC_VER)
    return static_cast<double*>(_aligned_malloc(n * sizeof(double), 32));
#else
    return static_cast<double*>(std::aligned_alloc(32, ((n * sizeof(double) + 31) / 32) * 32));
#endif
}

inline void aligned_free(void* ptr) 
{
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline float* aligned_alloc_float(std::size_t n)
{
#if defined(_MSC_VER)
    return static_cast<float*>(_aligned_malloc(n * sizeof(float), 32));
#else
    return static_cast<float*>(std::aligned_alloc(32, ((n * sizeof(float) + 31) / 32) * 32));
#endif
}

inline uint16_t* aligned_alloc_u16(std::size_t n)
{
#if defined(_MSC_VER)
    return static_cast<uint16_t*>(_aligned_malloc(n * sizeof(uint16_t), 16));
#else
    return static_cast<uint16_t*>(std::aligned_alloc(16, ((n * sizeof(uint16_t) + 15) / 16) * 16));
#endif
}

#if defined(_MSC_VER)
    #include <immintrin.h>
    // MSVC : pas de _cvtsh_ss/_cvtss_sh ; on passe par F16C vectoriel
    inline float f16_to_f32(uint16_t h) {
        __m128i hv = _mm_set1_epi16(static_cast<short>(h));   // h dans chaque lane 16-bit
        __m128  fv = _mm_cvtph_ps(hv); // convertit 4 half -> 4 float
        return _mm_cvtss_f32(fv); // récupère la lane 0
    }
    inline uint16_t f32_to_f16(float x) {
        __m128  fv = _mm_set_ss(x); // scalaire en lane 0
        __m128i hv = _mm_cvtps_ph(fv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        return static_cast<uint16_t>(_mm_extract_epi16(hv, 0));// half de la lane 0
    }

#elif defined(__F16C__) || defined(__AVX2__)
    #include <immintrin.h>
    // GCC/Clang : intrinsics scalaires dispo
    inline float f16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
    inline uint16_t f32_to_f16(float x) { return static_cast<uint16_t>(_cvtss_sh(x, 0)); } // RNNE

#else
    // Fallback portable (plus lent)
    #include <cstring>
    inline float f16_to_f32(uint16_t h) {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x; std::memcpy(&x, &u, 4); return x;
    }
    inline uint16_t f32_to_f16(float x) {
        uint32_t u; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x00008000u) >> 16); // approx RNNE
    }
#endif

#if defined(__clang__) || defined(__GNUC__)
    using fp16_t = _Float16;
#else // _MSC_VER
    using fp16_t = uint16_t;
#endif

static inline uint16_t float_to_fp16(float f)
{
    uint32_t x = *((uint32_t*)&f);
    uint32_t sign = (x >> 16) & 0x8000; // sign
    
    int exp = ((x >> 23) & 0xFF) - 127 + 15; // exponent FP32→FP16
    uint32_t mant = x & 0x007FFFFF; // mantissa
    
    if (exp <= 0)
    {
        // Subnormal FP16 or zero
        if (exp < -10)
            return (uint16_t)sign; // too small → signed zero
        
        // Add hidden leading 1
        mant |= 0x00800000;

        // Shift mantissa to correct position
        int shift = 1 - exp;
        mant = mant >> (shift + 13);

        // Round to nearest even
        return (uint16_t)(sign | mant);
    }

    if (exp >= 31)
    {
        // Inf or NaN
        if (mant == 0)
            return (uint16_t)(sign | 0x7C00); // Inf

        // NaN (preserve top mantissa bit)
        mant >>= 13;
        return (uint16_t)(sign | 0x7C00 | mant | (mant == 0));
    }

    // Normal FP16 value
    mant = mant + 0x00001000; // rounding: add 1<<(13−1)

    if (mant & 0x00800000)
    {
        // Mantissa overflow after rounding
        mant = 0;
        exp += 1;
        if (exp >= 31)
            return (uint16_t)(sign | 0x7C00); // Inf
    }

    return (uint16_t)(sign | (exp << 10) | (mant >> 13));
}

inline float fp16_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h & 0x7C00u) >> 10;
    uint32_t mant = h & 0x03FFu;

    uint32_t f;

    if (exp == 0)
    {
        if (mant == 0)
        {
            // Zero
            f = sign;
        }
        else
        {
            // Subnormal
            int shift = 0;
            while ((mant & 0x0200u) == 0) // correct hidden-bit search
            {
                mant <<= 1;
                shift++;
            }
            mant &= 0x03FFu;

            uint32_t f_exp  = (127 - 15) - (shift - 1); // corrected formula
            uint32_t f_frac = mant << 13;

            f = sign | (f_exp << 23) | f_frac;
        }
    }
    else if (exp == 0x1F)
    {
        // Inf / NaN
        f = sign | 0x7F800000u | (mant << 13);
    }
    else
    {
        // Normalized
        uint32_t f_exp  = exp - 15 + 127;
        uint32_t f_frac = mant << 13;

        f = sign | (f_exp << 23) | f_frac;
    }

    return reinterpret_cast<float&>(f);
}

inline xsimd::batch<float> load_xsimd_fp16_to_float(const uint16_t* src)
{
    alignas(64) float tmp[xsimd::batch<float>::size];

    for (size_t k = 0; k < xsimd::batch<float>::size; ++k)
    {
        tmp[k] = fp16_to_float(src[k]);
    }

    return xsimd::batch<float>::load_aligned(tmp);
}

inline void store_xsimd_float_to_fp16(uint16_t* dst, const xsimd::batch<float>& v)
{
    alignas(64) float tmp[xsimd::batch<float>::size];
    v.store_aligned(tmp);

    for (size_t k = 0; k < xsimd::batch<float>::size; ++k)
    {
        dst[k] = float_to_fp16(tmp[k]);
    }
}

inline void convert_double_to_float(const double* src, float* dest, size_t size) 
{
    for (std::size_t i = 0; i < size; ++i) 
    {
        dest[i] = static_cast<float>(src[i]);
    }
}

inline void convert_float_to_double(const float* src, double* dest, size_t size) 
{
    for (std::size_t i = 0; i < size; ++i) 
    {
        dest[i] = static_cast<double>(src[i]);
    }
}

inline void convert_double_to_u16_fp16(const double* src, uint16_t* dest, std::size_t size)
{
    for (std::size_t i = 0; i < size; ++i)
        dest[i] = f32_to_f16(static_cast<float>(src[i]));
}

inline void convert_u16_fp16_to_double(const uint16_t* src, double* dest, std::size_t size)
{
    for (std::size_t i = 0; i < size; ++i)
        dest[i] = static_cast<double>(fp16_to_float(src[i]));
}

