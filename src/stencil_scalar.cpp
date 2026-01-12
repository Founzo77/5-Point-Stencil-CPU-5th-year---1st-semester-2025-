#include <fstencil/stencil.h>
#include <fstencil/types.h>
#include <fstencil/matrix.h>

#include <cstdint>
#include <iostream>

#ifdef USE_AVX2
#include <immintrin.h>
#endif

void stencil_naive_scalar_double(const int nx, const int ny, const int width, const int height,
    const double* __restrict image, double* __restrict result)
{
    for (int j = 0; j < ny; j++) 
    {
        for (int i = 0; i < nx; i++) 
        {
            int id = j * width + i;
            result[id] = image[id] * 3.0 / 5.0;
            if (i > 0)
                result[id] += image[j * width + (i - 1)] * 0.5 / 5.0;
            if (i < nx - 1)
                result[id] += image[j * width + (i + 1)] * 0.5 / 5.0;
            if (j > 0)
                result[id] += image[(j - 1) * width + i] * 0.5 / 5.0;
            if (j < ny - 1)
                result[id] += image[(j + 1) * width + i] * 0.5 / 5.0;
        }
    }
}

void stencil_naive_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result)
{
    constexpr float minorWeight = 0.5 / 5.0;
    constexpr float majorWeight = 3.0 / 5.0;

    for (int j = 0; j < ny; j++) 
    {
        for (int i = 0; i < nx; i++) 
        {
            int id = j * width + i;
            result[id] = image[id] * majorWeight;
            if (i > 0)
                result[id] += image[j * width + (i - 1)] * minorWeight;
            if (i < nx - 1)
                result[id] += image[j * width + (i + 1)] * minorWeight;
            if (j > 0)
                result[id] += image[(j - 1) * width + i] * minorWeight;
            if (j < ny - 1)
                result[id] += image[(j + 1) * width + i] * minorWeight;
        }
    }
}

void stencil_aligned_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result)
{
    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);

    constexpr float minorWeight = 0.5 / 5.0;
    constexpr float majorWeight = 3.0 / 5.0;

    constexpr int blockSize = 4;

    const int nxBlock = nx - (nx % 4);
    ASSUME(nxBlock % 4 == 0);

    int lastBlock = 0;
    if(nx % 4 == 0)
        lastBlock = blockSize;

    for (int j = 0; j < ny; j++) 
    {
        int i = 0;

        for (; i < blockSize; i++) 
        {
            int id = j * width + i;
            result[id] = image[id] * majorWeight;
            if (i > 0)
                result[id] += image[j * width + (i - 1)] * minorWeight;
            if (i < nx - 1)
                result[id] += image[j * width + (i + 1)] * minorWeight;
            if (j > 0)
                result[id] += image[(j - 1) * width + i] * minorWeight;
            if (j < ny - 1)
                result[id] += image[(j + 1) * width + i] * minorWeight;
        }

        for (; i < nxBlock - lastBlock; i++) 
        {
            int id = j * width + i;
            result[id] = image[id] * majorWeight;

            if (j > 0)
                result[id] += image[(j - 1) * width + i] * minorWeight;
            if (j < ny - 1)
                result[id] += image[(j + 1) * width + i] * minorWeight;

            result[id] += image[j * width + (i - 1)] * minorWeight;
            result[id] += image[j * width + (i + 1)] * minorWeight;
        }

        for (; i < nx; i++) 
        {
            int id = j * width + i;
            result[id] = image[id] * majorWeight;
            if (i > 0)
                result[id] += image[j * width + (i - 1)] * minorWeight;
            if (i < nx - 1)
                result[id] += image[j * width + (i + 1)] * minorWeight;
            if (j > 0)
                result[id] += image[(j - 1) * width + i] * minorWeight;
            if (j < ny - 1)
                result[id] += image[(j + 1) * width + i] * minorWeight;
        }
    }
}

void stencil_vectorized_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result)
{
    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);

    constexpr float minor = 0.5f / 5.f;
    constexpr float major = 3.f / 5.f;

    constexpr int blockSize = 4;

    const int nxBlock = nx - (nx % 4);
    ASSUME(nxBlock % 4 == 0);

    int lastBlock = 0;
    if(nx % 4 == 0)
        lastBlock = blockSize;

    // bord gauche de taille block (j == 0)
    for (int j = 0; j < ny; j++)
    {
        int id = j * width;
        float r = major * image[id];
        r += minor * image[id + 1]; // i < nx-1
        if (j > 0) r += minor * image[id - width];
        if (j < ny-1) r += minor * image[id + width];
        result[id] = r;
    }

    // bord haut (i == 0)
    for (int i = 0; i < nx; i++)
    {
        int id = i;
        float r = major * image[id];
        r += minor * image[id + 1]; // i < nx-1
        if (i > 0) r += minor * image[id - 1];
        if (i < nx - 1) r += minor * image[id + 1];
        result[id] = r;
    }

    // boucle centrale SIMD
    for (int j = 1; j < ny - 1; j++)
    {
        int base = j * width;

        for (int i = 1; i < nx - 1; i++)
        {
            int id = base + i;

            float r = major * image[id];
            r += minor * image[id - 1];
            r += minor * image[id + 1];
            r += minor * image[id - width];
            r += minor * image[id + width];

            result[id] = r;
        }
    }

    // bord droit (i == nx-1)
    int i = nx - 1;
    for (int j = 0; j < ny; j++)
    {
        int id = j * width + i;
        float r = major * image[id];
        r += minor * image[id - 1];
        if (j > 0) r += minor * image[id - width];
        if (j < ny-1) r += minor * image[id + width];
        result[id] = r;
    }

    // bord bas
    int j = ny - 1;
    for (int i = 0; i < nx; i++)
    {
        int id = j * width + i;
        float r = major * image[id];
        r += minor * image[id - 1];
        if (i > 0) r += minor * image[id - 1];
        if (i < nx - 1) r += minor * image[id + 1];
        result[id] = r;
    }
}

void stencil_padding_scalar_float(const int width, const int height, 
    const float *__restrict image, float *__restrict result)
{
    constexpr float minorWeight = 0.5 / 5.0;
    constexpr float majorWeight = 3.0 / 5.0;

    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);

    const int nxBlock = width - (width % 4);
    ASSUME(nxBlock % 4 == 0);

    int lastBlock = 0;
    if(width % 4 == 0)
        lastBlock = MatrixPaddingFloat::blockSize;

    const int strideX = width + 2 * MatrixPaddingFloat::blockSize;

    for (int j = 0; j < height; j++) 
    {
        int i = 0;
        int trueJ = j + MatrixPaddingFloat::blockSize;

        for (; i < nxBlock - lastBlock; i++) 
        {
            int trueI = i + MatrixPaddingFloat::blockSize;
            int id = trueJ * strideX + trueI;
            result[id] = image[id] * majorWeight;

            result[id] += image[(trueJ - 1) * strideX + trueI] * minorWeight;
            result[id] += image[(trueJ + 1) * strideX + trueI] * minorWeight;
            result[id] += image[trueJ * strideX + (trueI - 1)] * minorWeight;
            result[id] += image[trueJ * strideX + (trueI + 1)] * minorWeight;
        }

        for (; i < width; i++) 
        {
            int trueI = i + MatrixPaddingFloat::blockSize;
            int id = trueJ * strideX + trueI;
            result[id] = image[id] * majorWeight;

            result[id] += image[(trueJ - 1) * strideX + trueI] * minorWeight;
            result[id] += image[(trueJ + 1) * strideX + trueI] * minorWeight;
            result[id] += image[trueJ * strideX + (trueI - 1)] * minorWeight;
            result[id] += image[trueJ * strideX + (trueI + 1)] * minorWeight;
        }
    }
}

void stencil_tiled_scalar_float(const int nx, const int ny, const int width, const int height,
    const float* __restrict image, float* __restrict result)
{
    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);
    
    constexpr float minorWeight = 0.5f / 5.0f;
    constexpr float majorWeight = 3.0f / 5.0f;

    constexpr int blockSize = 4;
    constexpr int TW = 10240;

    // TO_DO : on peut optimiser le faite que le bord gauche n'est fait que sur le premier bloc
    // De meme pour le bord droit

    for (int ib = 0; ib < nx; ib += TW)
    {
        int iEnd = std::min(ib + TW, nx);

        int nxBlock = iEnd - (iEnd % 4);
        ASSUME(nxBlock % 4 == 0);

        int lastBlock = 0;
        if(nx % 4 == 0)
            lastBlock = blockSize;

        for (int j = 0; j < ny; j++)
        {
            int base = j * width;

            int i = ib;

            for (; i < blockSize; i++) 
            {
                int id = j * width + i;
                result[id] = image[id] * majorWeight;
                if (i > 0)
                    result[id] += image[j * width + (i - 1)] * minorWeight;
                if (i < nx - 1)
                    result[id] += image[j * width + (i + 1)] * minorWeight;
                if (j > 0)
                    result[id] += image[(j - 1) * width + i] * minorWeight;
                if (j < ny - 1)
                    result[id] += image[(j + 1) * width + i] * minorWeight;
            }

            for (; i < nxBlock - lastBlock; i++) 
            {
                int id = j * width + i;
                result[id] = image[id] * majorWeight;

                if (j > 0)
                    result[id] += image[(j - 1) * width + i] * minorWeight;
                if (j < ny - 1)
                    result[id] += image[(j + 1) * width + i] * minorWeight;

                result[id] += image[j * width + (i - 1)] * minorWeight;
                result[id] += image[j * width + (i + 1)] * minorWeight;
            }

            for (; i < nxBlock; i++) 
            {
                int id = j * width + i;
                result[id] = image[id] * majorWeight;
                if (i > 0)
                    result[id] += image[j * width + (i - 1)] * minorWeight;
                if (i < nx - 1)
                    result[id] += image[j * width + (i + 1)] * minorWeight;
                if (j > 0)
                    result[id] += image[(j - 1) * width + i] * minorWeight;
                if (j < ny - 1)
                    result[id] += image[(j + 1) * width + i] * minorWeight;
            }
        }
    }
}


void stencil_naive_scalar_fp16(const int nx, const int ny, const int width, const int height,
    const uint16_t* __restrict image, uint16_t* __restrict result)
{
    (void)height;
    constexpr float minorWeight = 0.5f / 5.0f; // 0.1f
    constexpr float majorWeight = 3.0f / 5.0f; // 0.6f

    for (int j = 0; j < ny; j++)
    {
        for (int i = 0; i < nx; i++)
        {
            const int id = j * width + i;

            float acc = fp16_to_float(image[id]) * majorWeight;

            if (i > 0)
                acc += fp16_to_float(image[j * width + (i - 1)]) * minorWeight;
            if (i < nx - 1)
                acc += fp16_to_float(image[j * width + (i + 1)]) * minorWeight;
            if (j > 0)
                acc += fp16_to_float(image[(j - 1) * width + i]) * minorWeight;
            if (j < ny - 1)
                acc += fp16_to_float(image[(j + 1) * width + i]) * minorWeight;

            result[id] = float_to_fp16(acc); // arrondi vers FP16
        }
    }
}

void stencil_naive_scalar_native_fp16(const int nx, const int ny, const int width, const int height,
    const fp16_t* __restrict image, fp16_t* __restrict result)
{
    (void)height;
    constexpr float minorWeight = 0.5f / 5.0f; // 0.1f
    constexpr float majorWeight = 3.0f / 5.0f; // 0.6f

    for (int j = 0; j < ny; j++)
    {
        for (int i = 0; i < nx; i++)
        {
            const int id = j * width + i;
            
            float imageId = image[id];
            float acc = imageId * majorWeight;

            if (i > 0)
            {
                float imageLeft = image[j * width + (i - 1)];
                acc += imageLeft * minorWeight;
            }
            if (i < nx - 1)
            {
                float imageRight = image[j * width + (i + 1)];
                acc += imageRight * minorWeight;
            }
            if (j > 0)
            {
                float imageBottom = image[(j - 1) * width + i];
                acc += imageBottom * minorWeight;
            }
            if (j < ny - 1)
            {
                float imageTop = image[(j + 1) * width + i];
                acc += imageTop * minorWeight;
            }

            result[id] = static_cast<fp16_t>(acc);
        }
    }
}

void stencil_avx2_fp16_storage_fp32_compute(int nx, int ny, int pitch, 
    const uint16_t* __restrict in16, uint16_t* __restrict out16)
{
    /*
    const __m256 c_center = _mm256_set1_ps(0.6f);
    const __m256 c_nb     = _mm256_set1_ps(0.1f);

    for (int j = 1; j < ny - 1; j++) {
        int i = 1;
        for (; i + 16 <= nx - 1; i += 16) {
            // traiter 16 éléments : deux blocs de 8
            const uint16_t* base = in16 + j * pitch + i;

            // bloc 0: éléments i..i+7
            __m128i h_mid0 = _mm_loadu_si128((const __m128i*)(base));
            __m128i h_lft0 = _mm_loadu_si128((const __m128i*)(base - 1));
            __m128i h_rgt0 = _mm_loadu_si128((const __m128i*)(base + 1));
            __m128i h_up0  = _mm_loadu_si128((const __m128i*)(base - pitch));
            __m128i h_dn0  = _mm_loadu_si128((const __m128i*)(base + pitch));

            __m256 mid0 = _mm256_cvtph_ps(h_mid0);
            __m256 lft0 = _mm256_cvtph_ps(h_lft0);
            __m256 rgt0 = _mm256_cvtph_ps(h_rgt0);
            __m256 up0  = _mm256_cvtph_ps(h_up0);
            __m256 dn0  = _mm256_cvtph_ps(h_dn0);

            __m256 acc0 = _mm256_mul_ps(mid0, c_center);
            acc0 = _mm256_fmadd_ps(lft0, c_nb, acc0);
            acc0 = _mm256_fmadd_ps(rgt0, c_nb, acc0);
            acc0 = _mm256_fmadd_ps(up0,  c_nb, acc0);
            acc0 = _mm256_fmadd_ps(dn0,  c_nb, acc0);

            __m128i out0 = _mm256_cvtps_ph(acc0, 0); // 0 = round-to-nearest-even

            // bloc 1: éléments i+8..i+15
            __m128i h_mid1 = _mm_loadu_si128((const __m128i*)(base + 8));
            __m128i h_lft1 = _mm_loadu_si128((const __m128i*)(base + 7));
            __m128i h_rgt1 = _mm_loadu_si128((const __m128i*)(base + 9));
            __m128i h_up1  = _mm_loadu_si128((const __m128i*)(base - pitch + 8));
            __m128i h_dn1  = _mm_loadu_si128((const __m128i*)(base + pitch + 8));

            __m256 mid1 = _mm256_cvtph_ps(h_mid1);
            __m256 lft1 = _mm256_cvtph_ps(h_lft1);
            __m256 rgt1 = _mm256_cvtph_ps(h_rgt1);
            __m256 up1  = _mm256_cvtph_ps(h_up1);
            __m256 dn1  = _mm256_cvtph_ps(h_dn1);

            __m256 acc1 = _mm256_mul_ps(mid1, c_center);
            acc1 = _mm256_fmadd_ps(lft1, c_nb, acc1);
            acc1 = _mm256_fmadd_ps(rgt1, c_nb, acc1);
            acc1 = _mm256_fmadd_ps(up1,  c_nb, acc1);
            acc1 = _mm256_fmadd_ps(dn1,  c_nb, acc1);

            __m128i out1 = _mm256_cvtps_ph(acc1, 0);

            // store
            _mm_storeu_si128((__m128i*)(out16 + j * pitch + i    ), out0);
            _mm_storeu_si128((__m128i*)(out16 + j * pitch + i + 8), out1);
        }

        // reste (bord de bande)
        for (; i < nx - 1; i++) {
            const int id = j * pitch + i;
            float v = _cvtsh_ss(in16[id]) * 0.6f;
            v += _cvtsh_ss(in16[id - 1])     * 0.1f;
            v += _cvtsh_ss(in16[id + 1])     * 0.1f;
            v += _cvtsh_ss(in16[id - pitch]) * 0.1f;
            v += _cvtsh_ss(in16[id + pitch]) * 0.1f;
            out16[id] = _cvtss_sh(v, 0);
        }
    }
        */
}

// TO_DO : Padding

void stencil_scalar_double_ref(const int nx, const int ny,
                               const int width, const int height,
                               const double * __restrict image,
                               double * __restrict result)
{
    const double wmaj = 3.0/5.0;
    const double wmin = 0.5/5.0;

    // Bord haut
    if (ny > 0) {
        const int j = 0;
        const int row = j * width;
        // i = 0
        if (nx > 0) {
            int id = row + 0;
            double acc = wmaj * image[id];
            if (nx > 1) acc += wmin * image[id + 1];       // droite
            if (ny > 1) acc += wmin * image[id + width];   // bas
            result[id] = acc;
        }
        // 0 < i < nx-1
        for (int i = 1; i + 1 < nx; i++) {
            int id = row + i;
            result[id] =
                wmaj * image[id] +
                wmin * ( image[id - 1] + image[id + 1]         // gauche/droite
                       + image[id + width] );                   // bas
        }
        // i = nx-1
        if (nx > 1) {
            int id = row + (nx - 1);
            double acc = wmaj * image[id];
            acc += wmin * image[id - 1];                // gauche
            if (ny > 1) acc += wmin * image[id + width];// bas
            result[id] = acc;
        }
    }

    // Lignes intérieures
    for (int j = 1; j + 1 < ny; j++) {
        const int row = j * width;
        // i = 0
        {
            int id = row + 0;
            result[id] =
                wmaj * image[id] +
                wmin * ( image[id + 1]            // droite
                       + image[id - width]        // haut
                       + image[id + width] );     // bas
        }
        // 0 < i < nx-1  (boucle auto-vectorisable)
        for (int i = 1; i + 1 < nx; i++) {
            int id = row + i;
            result[id] =
                wmaj * image[id] +
                wmin * ( image[id - 1] + image[id + 1]
                       + image[id - width] + image[id + width] );
        }
        // i = nx-1
        if (nx > 1) {
            int id = row + (nx - 1);
            result[id] =
                wmaj * image[id] +
                wmin * ( image[id - 1]            // gauche
                       + image[id - width]        // haut
                       + image[id + width] );     // bas
        }
    }

    // Bord bas
    if (ny > 1) {
        const int j = ny - 1;
        const int row = j * width;
        // i = 0
        {
            int id = row + 0;
            double acc = wmaj * image[id];
            if (nx > 1) acc += wmin * image[id + 1];       // droite
            acc += wmin * image[id - width];               // haut
            result[id] = acc;
        }
        // 0 < i < nx-1
        for (int i = 1; i + 1 < nx; i++) {
            int id = row + i;
            result[id] =
                wmaj * image[id] +
                wmin * ( image[id - 1] + image[id + 1]
                       + image[id - width] );              // haut
        }
        // i = nx-1
        if (nx > 1) {
            int id = row + (nx - 1);
            double acc = wmaj * image[id];
            acc += wmin * image[id - 1];             // gauche
            acc += wmin * image[id - width];         // haut
            result[id] = acc;
        }
    }
}
