#include <fstencil/stencil.h>
#include <fstencil/types.h>
#include <fstencil/matrix.h>

#include <xsimd/xsimd.hpp>
#include <omp.h>

#include <iostream>

#ifdef VTUNE_PROFILING

#include <ittnotify.h>

__itt_domain* domain = __itt_domain_create("StencilDomain");
__itt_string_handle* handle = __itt_string_handle_create("Stencil_XSIMD_Loop");

#endif

void stencil_naive_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result)
{
    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    const int nxBlock = width - (width % VS);
    ASSUME(nxBlock % VS == 0);

    int lastBlock = 0;
    if(width % VS == 0)
        lastBlock = VS;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(0.5f / 5.f);
    const batch_f batch_major_weight(3.0f / 5.f);

    for (int j = 0; j < height; j++)
    {
        const int base = j * strideY;

        int i = 0;

        int leftBlock = VS;
        if(base % VS != 0)
            leftBlock = base % VS;

        // left block
        for (; i < leftBlock; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            if (i > 0)
                r += minor_weight * image[id - 1];
            r += minor_weight * image[id + 1];
            if (j > 0)
                r += minor_weight * image[id - strideY];
            if (j < height - 1)
                r += minor_weight * image[id + strideY];

            result[id] = r;
        }

        #ifdef VTUNE_PROFILING
            __itt_task_begin(domain, __itt_null, __itt_null, handle);
        #endif

        // SIMD
        for (; i + VS <= (nxBlock - lastBlock); i += VS)
        {
            const int id = base + i;

            batch_f center = batch_f::load_aligned(image + id);
            batch_f acc = center * batch_major_weight;

            // left
            batch_f left = batch_f::load_unaligned(image + id - 1);
            acc += left * batch_minor_weight;

            // right
            batch_f right = batch_f::load_unaligned(image + id + 1);
            acc += right * batch_minor_weight;

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(image + id - strideY);
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(image + id + strideY);
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(&result[id]);
        }

        #ifdef VTUNE_PROFILING
            __itt_task_end(domain);
        #endif

        // right block
        for (; i < width; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            r += minor_weight * image[id - 1];
            if (i < width - 1)
                r += minor_weight * image[id + 1];
            if (j > 0)
                r += minor_weight * image[id - strideY];
            if (j < height - 1)
                r += minor_weight * image[id + strideY];

            result[id] = r;
        }
    }
}

void stencil_vectorized_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result)
{
    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    const int nxBlock = width - (width % VS);
    ASSUME(nxBlock % VS == 0);

    int lastBlock = 0;
    if(width % VS == 0)
        lastBlock = VS;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(0.5f / 5.f);
    const batch_f batch_major_weight(3.0f / 5.f);

    int j = 0;

    // Top ligne
    {
        const int base = j * strideY;

        int i = 0;

        int leftBlock = VS;
        if(base % VS != 0)
            leftBlock = base % VS;

        // left block
        for (; i < leftBlock; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            if (i > 0)
                r += minor_weight * image[id - 1];
            r += minor_weight * image[id + 1];
            r += minor_weight * image[id + strideY];

            result[id] = r;
        }

        // SIMD
        for (; i + VS <= (nxBlock - lastBlock); i += VS)
        {
            const int id = base + i;

            batch_f center = batch_f::load_aligned(image + id);
            batch_f acc = center * batch_major_weight;

            // left
            batch_f left = batch_f::load_unaligned(image + id - 1);
            acc += left * batch_minor_weight;

            // right
            batch_f right = batch_f::load_unaligned(image + id + 1);
            acc += right * batch_minor_weight;

            // down
            batch_f down = batch_f::load_aligned(image + id + strideY);
            acc += down * batch_minor_weight;

            acc.store_aligned(&result[id]);
        }

        // right block
        for (; i < width; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            r += minor_weight * image[id - 1];
            if (i < width - 1)
                r += minor_weight * image[id + 1];
            r += minor_weight * image[id + strideY];

            result[id] = r;
        }

        j++;
    }

    // Middle
    for (; j < height - 1; j++)
    {
        const int base = j * strideY;

        int i = 0;

        int leftBlock = VS;
        if(base % VS != 0)
            leftBlock = base % VS;

        // left block
        for (; i < leftBlock; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            if (i > 0)
                r += minor_weight * image[id - 1];
            r += minor_weight * image[id + 1];
            r += minor_weight * image[id - strideY];
            r += minor_weight * image[id + strideY];

            result[id] = r;
        }

        // SIMD
        for (; i + VS <= (nxBlock - lastBlock); i += VS)
        {
            const int id = base + i;

            batch_f center = batch_f::load_aligned(image + id);
            batch_f acc = center * batch_f(major_weight);

            // left
            batch_f left = batch_f::load_unaligned(image + id - 1);
            acc += left * batch_f(minor_weight);

            // right
            batch_f right = batch_f::load_unaligned(image + id + 1);
            acc += right * batch_f(minor_weight);

            // up
            batch_f up = batch_f::load_aligned(image + id - strideY);
            acc += up * batch_f(minor_weight);

            // down
            batch_f down = batch_f::load_aligned(image + id + strideY);
            acc += down * batch_f(minor_weight);

            acc.store_aligned(&result[id]);
        }

        // right block
        for (; i < width; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            r += minor_weight * image[id - 1];
            if (i < width - 1)
                r += minor_weight * image[id + 1];
            r += minor_weight * image[id - strideY];
            r += minor_weight * image[id + strideY];

            result[id] = r;
        }
    }

    // Bottom line
    {
        const int base = j * strideY;

        int i = 0;

        int leftBlock = VS;
        if(base % VS != 0)
            leftBlock = base % VS;

        // left block
        for (; i < leftBlock; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            if (i > 0)
                r += minor_weight * image[id - 1];
            r += minor_weight * image[id + 1];
            r += minor_weight * image[id - strideY];

            result[id] = r;
        }

        // SIMD
        for (; i + VS <= (nxBlock - lastBlock); i += VS)
        {
            const int id = base + i;

            batch_f center = batch_f::load_aligned(image + id);
            batch_f acc = center * batch_f(major_weight);

            // left
            batch_f left = batch_f::load_unaligned(image + id - 1);
            acc += left * batch_f(minor_weight);

            // right
            batch_f right = batch_f::load_unaligned(image + id + 1);
            acc += right * batch_f(minor_weight);

            // up
            batch_f up = batch_f::load_aligned(image + id - strideY);
            acc += up * batch_f(minor_weight);

            acc.store_aligned(&result[id]);
        }

        // right block
        for (; i < width; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            r += minor_weight * image[id - 1];
            if (i < width - 1)
                r += minor_weight * image[id + 1];
            r += minor_weight * image[id - strideY];

            result[id] = r;
        }

        j++;
    }
}

void stencil_layout_xsimd_float(const int width, const int height, const int strideY, 
    const float* __restrict image, float* __restrict result)
{
    // On suppose width == strideY

    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);
    //ASSUME_ALIGNED(width, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(minor_weight);
    const batch_f batch_major_weight(major_weight);

    const int nbRows = width / VS;

    for (int j = 0; j < height; j++)
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];

        for (int y = 0; y < nbRows; y++)
        {
            batch_f center = batch_f::load_aligned(base + (y * VS));
            batch_f acc = center * batch_major_weight;

            // left
            if(y > 0)
            {
                batch_f left = batch_f::load_aligned(base + ((y - 1) * VS));
                acc += left * batch_minor_weight;
            }

            // right
            if(y < nbRows - 1)
            {
                batch_f right = batch_f::load_aligned(base + ((y + 1) * VS));
                acc += right * batch_minor_weight;
            }

            // up
            if (j > 0)
            {
                const float* baseUp = &image[(j - 1) * strideY];

                batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                const float* baseDown = &image[(j + 1) * strideY];

                batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }

        // gestion frontiere sur row[0] et row[max]
        const float* baseBottom = base + ((nbRows - 1) * VS);
        float* baseBottomResult = baseResult + ((nbRows - 1) * VS);
        for(int i = 0; i < VS; i++)
        {
            if(i > 0)
            {
                baseResult[i] += baseBottom[i - 1] * minor_weight;
            }
            if(i < VS - 1)
            {
                baseBottomResult[i] += base[i + 1] * minor_weight;
            }
        }
    }
}

void stencil_sliding_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result)
{
    // On suppose width == strideY

    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);
    //ASSUME_ALIGNED(width, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(minor_weight);
    const batch_f batch_major_weight(major_weight);

    const int nbRows = width / VS;

    for (int j = 0; j < height; j++)
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];

        batch_f center;
        batch_f left;

        int y = 0;
        {
            center = batch_f::load_aligned(base + (y * VS));
            batch_f acc = center * batch_major_weight;

            // right
            batch_f right = batch_f::load_aligned(base + ((y + 1) * VS));
            acc += right * batch_minor_weight;

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
        }

        for (y = 1; y < nbRows - 1; y++)
        {
            batch_f acc = center * batch_major_weight;

            // left
            acc += left * batch_minor_weight;

            // right
            batch_f right = batch_f::load_aligned(base + ((y + 1) * VS));
            acc += right * batch_minor_weight;

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
        }

        // Right
        {
            batch_f acc = center * batch_major_weight;

            // left
            acc += left * batch_minor_weight;

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }

        // gestion frontiere sur row[0] et row[max]
        const float* baseBottom = base + ((nbRows - 1) * VS);
        float* baseBottomResult = baseResult + ((nbRows - 1) * VS);
        for(int i = 0; i < VS; i++)
        {
            if(i > 0)
            {
                baseResult[i] += baseBottom[i - 1] * minor_weight;
            }
            if(i < VS - 1)
            {
                baseBottomResult[i] += base[i + 1] * minor_weight;
            }
        }
    }
}

void stencil_temporal_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result)
{
    // On suppose width == strideY

    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);
    //ASSUME_ALIGNED(width, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(minor_weight);
    const batch_f batch_major_weight(major_weight);

    const int nbRows = width / VS;

    constexpr xsimd::index<0> startSimdIndex = xsimd::index<0>();
    constexpr xsimd::index<VS-1> endSimdIndex = xsimd::index<VS-1>();

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    int j = 0;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseDown = &image[(j + 1) * strideY];
        const float* baseExtremDown = &image[(j + 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f down;
        batch_f downLeft;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
            right = extremRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f extremLeftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                extremLeftBorder = xsimd::insert(extremLeftBorder, 0.f, startSimdIndex);

                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeftBorder * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = 0;

            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = 0;

            // Center Acc
            {
                batch_f rightBorder = batch_f::load_unaligned(base + 1);
                rightBorder = xsimd::insert(rightBorder, 0.f, endSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += rightBorder * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    j = 1;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];
        const float* baseExtremDown = &image[(j + 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;
        batch_f down;
        batch_f downLeft;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f extremLeftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                extremLeftBorder = xsimd::insert(extremLeftBorder, 0.f, startSimdIndex);

                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeftBorder * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = 0;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = 0;

            // Center Acc
            {
                batch_f rightBorder = batch_f::load_unaligned(base + 1);
                rightBorder = xsimd::insert(rightBorder, 0.f, endSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += left * batch_minor_weight;
                accCenter += rightBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    for (j = 2; j < height - 2; j++)
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseExtremUp = &image[(j - 2) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];
        const float* baseExtremDown = &image[(j + 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;
        batch_f down;
        batch_f downLeft;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f extremLeftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                extremLeftBorder = xsimd::insert(extremLeftBorder, 0.f, startSimdIndex);

                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeftBorder * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = 0;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = 0;

            // Center Acc
            {
                batch_f rightBorder = batch_f::load_unaligned(base + 1);
                rightBorder = xsimd::insert(rightBorder, 0.f, endSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += left * batch_minor_weight;
                accCenter += rightBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    j = height - 2;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseExtremUp = &image[(j - 2) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;
        batch_f down;
        batch_f downLeft;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f extremLeftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                extremLeftBorder = xsimd::insert(extremLeftBorder, 0.f, startSimdIndex);

                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeftBorder * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = 0;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = 0;

            // Center Acc
            {
                batch_f rightBorder = batch_f::load_unaligned(base + 1);
                rightBorder = xsimd::insert(rightBorder, 0.f, endSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += left * batch_minor_weight;
                accCenter += rightBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }
            
            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;
                accLeft += downLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    j = height - 1;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseExtremUp = &image[(j - 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f extremLeftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                extremLeftBorder = xsimd::insert(extremLeftBorder, 0.f, startSimdIndex);

                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeftBorder * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = 0;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = 0;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Center Acc
            {
                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += left * batch_minor_weight;
                accCenter += up * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;

            upLeft = up;
            up = upRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = 0;

            // Center Acc
            {
                batch_f rightBorder = batch_f::load_unaligned(base + 1);
                rightBorder = xsimd::insert(rightBorder, 0.f, endSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += left * batch_minor_weight;
                accCenter += rightBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;

                acc += accCenter * batch_major_weight;
            }

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Left Acc
            {
                batch_f accLeft = left * batch_major_weight;
                accLeft += extremLeft * batch_minor_weight;
                accLeft += center * batch_minor_weight;
                accLeft += upLeft * batch_minor_weight;

                acc += accLeft * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }
}

// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //
// ============================================================== //

void stencil_temporal_optimized_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result)
{
    // On suppose width == strideY

    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);
    //ASSUME_ALIGNED(width, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(minor_weight);
    const batch_f batch_major_weight(major_weight);

    const int nbRows = width / VS;

    constexpr xsimd::index<0> startSimdIndex = xsimd::index<0>();
    constexpr xsimd::index<VS-1> endSimdIndex = xsimd::index<VS-1>();

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    int j = 0;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseDown = &image[(j + 1) * strideY];
        const float* baseExtremDown = &image[(j + 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f down;
        batch_f downLeft;

        batch_f centerAcc;
        batch_f leftAcc;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;

                leftAcc = accCenter;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            extremLeft = left;
            left = center;
            center = right;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    j = 1;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];
        const float* baseExtremDown = &image[(j + 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;
        batch_f down;
        batch_f downLeft;

        batch_f centerAcc;
        batch_f leftAcc;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;

                leftAcc = accCenter;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    for (j = 2; j < height - 2; j++)
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseExtremUp = &image[(j - 2) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];
        const float* baseExtremDown = &image[(j + 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;
        batch_f down;
        batch_f downLeft;

        batch_f centerAcc;
        batch_f leftAcc;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;

                leftAcc = accCenter;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f extremDown = batch_f::load_aligned(baseExtremDown + (y * VS));

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += extremDown * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    j = height - 2;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseExtremUp = &image[(j - 2) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;
        batch_f down;
        batch_f downLeft;

        batch_f centerAcc;
        batch_f leftAcc;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));
            down = batch_f::load_aligned(baseDown + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;
                accCenter += down * batch_minor_weight;

                acc += accCenter * batch_major_weight;

                leftAcc = accCenter;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderDown = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += leftBorderDown * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downLeftBorder = batch_f::load_unaligned(baseDown + ((nbRows - 1) * VS) - 1);
                downLeftBorder = xsimd::insert(downLeftBorder, 0.f, startSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeftBorder * batch_minor_weight;
                accDown += downRight * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));
            batch_f downRight = batch_f::load_aligned(baseDown + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downRight * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += downRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;

            upLeft = up;
            up = upRight;

            downLeft = down;
            down = downRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);
                batch_f rightBorderDown = batch_f::load_unaligned(baseDown + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += rightBorderDown * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Down Acc
            {
                batch_f downRightBorder = batch_f::load_unaligned(baseDown + 1);
                downRightBorder = xsimd::insert(downRightBorder, 0.f, endSimdIndex);

                batch_f accDown = down * batch_major_weight;
                accDown += center * batch_minor_weight;
                accDown += downLeft * batch_minor_weight;
                accDown += downRightBorder * batch_minor_weight;

                acc += accDown * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }

    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    // ============================================================== //
    j = height - 1;
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseExtremUp = &image[(j - 2) * strideY];

        batch_f center;
        batch_f left;
        batch_f extremLeft;
        batch_f right;

        batch_f up;
        batch_f upLeft;

        batch_f centerAcc;
        batch_f leftAcc;

        int y = 0;
        {
            batch_f acc = 0;

            center = batch_f::load_aligned(base + (y * VS));
            right = batch_f::load_aligned(base + ((y + 1) * VS));
            up = batch_f::load_aligned(baseUp + (y * VS));

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Center acc
            {
                batch_f leftBorder = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                leftBorder = xsimd::insert(leftBorder, 0.f, startSimdIndex);

                batch_f accCenter = center * batch_major_weight;
                accCenter += right * batch_minor_weight;
                accCenter += leftBorder * batch_minor_weight;
                accCenter += up * batch_minor_weight;

                acc += accCenter * batch_major_weight;

                leftAcc = accCenter;
            }

            // Left border Acc
            {
                batch_f leftBorderCenter = batch_f::load_unaligned(base + ((nbRows - 1) * VS) - 1);
                batch_f leftBorderLeft = batch_f::load_unaligned(base + ((nbRows - 2) * VS) - 1);
                batch_f leftBorderUp = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);

                batch_f accLeftBorder = leftBorderCenter * batch_major_weight;
                accLeftBorder += leftBorderLeft * batch_minor_weight;
                accLeftBorder += leftBorderUp * batch_minor_weight;
                accLeftBorder += center * batch_minor_weight; // Right

                accLeftBorder = xsimd::insert(accLeftBorder, 0.f, startSimdIndex);
                acc += accLeftBorder * batch_minor_weight;
            }

            // Up acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));
                batch_f upLeftBorder = batch_f::load_unaligned(baseUp + ((nbRows - 1) * VS) - 1);
                upLeftBorder = xsimd::insert(upLeftBorder, 0.f, startSimdIndex);

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upLeftBorder * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;
        }

        // y = 1
        y = 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;
        }

        for (y = 2; y < nbRows - 2; y++)
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f extremRight = batch_f::load_aligned(base + ((y + 2) * VS));
            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRight * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;
            right = extremRight;

            upLeft = up;
            up = upRight;
        }

        y = nbRows - 2;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            batch_f upRight = batch_f::load_aligned(baseUp + ((y + 1) * VS));

            // Up Acc
            {
                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRight * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            // Right Acc
            {
                batch_f extremRightBorder = batch_f::load_unaligned(base + 1);
                extremRightBorder = xsimd::insert(extremRightBorder, 0.f, endSimdIndex);

                batch_f accRight = right * batch_major_weight;
                accRight += upRight * batch_minor_weight;
                accRight += extremRightBorder * batch_minor_weight;
                accRight += center * batch_minor_weight;

                acc += accRight * batch_minor_weight;

                leftAcc = centerAcc;
                centerAcc = accRight;
            }

            acc.store_aligned(baseResult + (y * VS));

            center = right;

            upLeft = up;
            up = upRight;
        }

        y = nbRows - 1;
        {
            batch_f acc = centerAcc * major_weight + leftAcc * minor_weight;

            // Right Border Acc
            {
                batch_f rightBorderCenter = batch_f::load_unaligned(base + 1);
                batch_f rightBorderRight = batch_f::load_unaligned(base + (1 * VS) + 1);
                batch_f rightBorderUp = batch_f::load_unaligned(baseUp + 1);

                batch_f accRightBorder = rightBorderCenter * batch_major_weight;
                accRightBorder += rightBorderRight * batch_minor_weight;
                accRightBorder += rightBorderUp * batch_minor_weight;
                accRightBorder += center * batch_minor_weight; // Left

                accRightBorder = xsimd::insert(accRightBorder, 0.f, endSimdIndex);
                acc += accRightBorder * batch_minor_weight;
            }

            // Up Acc
            {
                batch_f upRightBorder = batch_f::load_unaligned(baseUp + 1);
                upRightBorder = xsimd::insert(upRightBorder, 0.f, endSimdIndex);

                batch_f extremUp = batch_f::load_aligned(baseExtremUp + (y * VS));

                batch_f accUp = up * batch_major_weight;
                accUp += center * batch_minor_weight;
                accUp += upRightBorder * batch_minor_weight;
                accUp += upLeft * batch_minor_weight;
                accUp += extremUp * batch_minor_weight;

                acc += accUp * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }
    }
}

void stencil_tiled_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result)
{
    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    constexpr int TW = 10240;

    // TO_DO : on peut optimiser le faite que le bord gauche n'est fait que sur le premier bloc
    // De meme pour le bord droit

    for (int ib = 0; ib < width; ib += TW)
    {
        int iEnd = std::min(ib + TW, width);

        const int nxBlock = iEnd - (iEnd % VS);
        ASSUME(nxBlock % VS == 0);

        int lastBlock = 0;
        if(width % VS == 0)
            lastBlock = VS;

        for (int j = 0; j < height; j++)
        {
            const int base = j * strideY;

            int i = ib;

            int leftBlock = VS;
            if(base % VS != 0)
                leftBlock = base % VS;

            // left block
            for (; i < leftBlock; i++)
            {
                const int id = base + i;

                float r = major_weight * image[id];

                if (i > 0)
                    r += minor_weight * image[id - 1];
                r += minor_weight * image[id + 1];
                if (j > 0)
                    r += minor_weight * image[id - strideY];
                if (j < height - 1)
                    r += minor_weight * image[id + strideY];

                result[id] = r;
            }

            // SIMD
            for (; i + VS <= (nxBlock - lastBlock); i += VS)
            {
                const int id = base + i;

                batch_f center = batch_f::load_aligned(image + id);
                batch_f acc = center * batch_f(major_weight);

                // left
                batch_f left = batch_f::load_unaligned(image + id - 1);
                acc += left * batch_f(minor_weight);

                // right
                batch_f right = batch_f::load_unaligned(image + id + 1);
                acc += right * batch_f(minor_weight);

                // up
                if (j > 0)
                {
                    batch_f up = batch_f::load_aligned(image + id - strideY);
                    acc += up * batch_f(minor_weight);
                }

                // down
                if (j < height - 1)
                {
                    batch_f down = batch_f::load_aligned(image + id + strideY);
                    acc += down * batch_f(minor_weight);
                }

                acc.store_aligned(&result[id]);
            }

            // right block
            for (; i < iEnd; i++)
            {
                const int id = base + i;

                float r = major_weight * image[id];

                r += minor_weight * image[id - 1];
                if (i < width - 1)
                    r += minor_weight * image[id + 1];
                if (j > 0)
                    r += minor_weight * image[id - strideY];
                if (j < height - 1)
                    r += minor_weight * image[id + strideY];

                result[id] = r;
            }
        }
    }
}

void stencil_naive_xsimd_fp16(const int nx, const int ny, const int width, const int height,
    const uint16_t* __restrict image, uint16_t* __restrict result)
{
    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    for (int j = 0; j < ny; j++)
    {
        const int base = j * width;

        int i = 0;

        // First batch in scalar
        for (; i < VS; i++)
        {
            const int id = base + i;

            float r = major_weight * fp16_to_float(image[id]);

            if (i > 0)
                r += minor_weight * fp16_to_float(image[id - 1]);
            if (i < nx - 1)
                r += minor_weight * fp16_to_float(image[id + 1]);
            if (j > 0)
                r += minor_weight * fp16_to_float(image[id - width]);
            if (j < ny - 1)
                r += minor_weight * fp16_to_float(image[id + width]);

            result[id] = float_to_fp16(r);
        }

        // --- SIMD ---
        for (; i + VS <= (nx - VS); i += VS)
        {
            const int id = base + i;

            batch_f center = load_xsimd_fp16_to_float(image + id);
            batch_f acc = center * batch_f(major_weight);

            // left
            if (i > 0)
            {
                batch_f left = load_xsimd_fp16_to_float(image + id - 1);
                acc += left * batch_f(minor_weight);
            }

            // right
            if (i + VS < nx)
            {
                batch_f right = load_xsimd_fp16_to_float(image + id + 1);
                acc += right * batch_f(minor_weight);
            }

            // up
            if (j > 0)
            {
                batch_f up = load_xsimd_fp16_to_float(image + id - width);
                acc += up * batch_f(minor_weight);
            }

            // down
            if (j < ny - 1)
            {
                batch_f down = load_xsimd_fp16_to_float(image + id + width);
                acc += down * batch_f(minor_weight);
            }

            store_xsimd_float_to_fp16(result + id, acc);
        }

        // --- Trailing scalar ---
        for (; i < nx; i++)
        {
            const int id = base + i;

            float r = major_weight * fp16_to_float(image[id]);

            if (i > 0)
                r += minor_weight * fp16_to_float(image[id - 1]);
            if (i < nx - 1)
                r += minor_weight * fp16_to_float(image[id + 1]);
            if (j > 0)
                r += minor_weight * fp16_to_float(image[id - width]);
            if (j < ny - 1)
                r += minor_weight * fp16_to_float(image[id + width]);

            result[id] = float_to_fp16(r);
        }
    }
}

void stencil_naive_parallel_xsimd(const int width, const int height, 
    const int strideY, const float* __restrict image, float* __restrict result)
{
    // On suppose width == strideY

    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);
    //ASSUME_ALIGNED(width, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(minor_weight);
    const batch_f batch_major_weight(major_weight);

    const int nbRows = width / VS;

    #pragma omp parallel for schedule(static) default(none) \
        shared(image, result, width, height, strideY, nbRows, batch_minor_weight, batch_major_weight)
    for (int j = 0; j < height; j++)
    {
        // SIMD

        const float* base = &image[j * strideY];
        float* baseResult = &result[j * strideY];
        const float* baseUp = &image[(j - 1) * strideY];
        const float* baseDown = &image[(j + 1) * strideY];

        batch_f center;
        batch_f left;

        int y = 0;
        {
            center = batch_f::load_aligned(base + (y * VS));
            batch_f acc = center * batch_major_weight;

            // right
            batch_f right = batch_f::load_aligned(base + ((y + 1) * VS));
            acc += right * batch_minor_weight;

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
        }

        for (y = 1; y < nbRows - 1; y++)
        {
            batch_f acc = center * batch_major_weight;

            // left
            acc += left * batch_minor_weight;

            // right
            batch_f right = batch_f::load_aligned(base + ((y + 1) * VS));
            acc += right * batch_minor_weight;

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));

            left = center;
            center = right;
        }

        // Right
        {
            batch_f acc = center * batch_major_weight;

            // left
            acc += left * batch_minor_weight;

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                acc += up * batch_minor_weight;
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                acc += down * batch_minor_weight;
            }

            acc.store_aligned(baseResult + (y * VS));
        }

        // gestion frontiere sur row[0] et row[max]
        const float* baseBottom = base + ((nbRows - 1) * VS);
        float* baseBottomResult = baseResult + ((nbRows - 1) * VS);
        for(int i = 0; i < VS; i++)
        {
            if(i > 0)
            {
                baseResult[i] += baseBottom[i - 1] * minor_weight;
            }
            if(i < VS - 1)
            {
                baseBottomResult[i] += base[i + 1] * minor_weight;
            }
        }
    }
}

void stencil_shared_parallel_xsimd(const int width, const int height, const int strideY, 
    const float* __restrict image, float* __restrict result)
{
    // On suppose width == strideY
    // On suppose height % nbRowsPerBlock == 0
    // On suppose omp_get_num_threads() % nbThreadsPerBlock == 0

    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);
    //ASSUME_ALIGNED(width, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    const batch_f batch_minor_weight(0.5f / 5.f);
    const batch_f batch_major_weight(3.0f / 5.f);

    const int nbRows = width / VS;

    int nbThreads = 0;
    constexpr int nbThreadsPerBlock = 4; 
    constexpr int nbRowsPerBlock = 8;

    int nbBlocks = height / nbRowsPerBlock;

    #pragma omp parallel
    {
        #pragma omp master
        {
            nbThreads = omp_get_num_threads();
        }
    }

    int nbThreadsMaster = nbThreads / nbThreadsPerBlock;

    #pragma omp parallel for schedule(static) default(none) \
        shared(image, result, width, height, strideY, nbRows, batch_minor_weight, batch_major_weight, \
            nbBlocks, nbRowsPerBlock) \
        /*proc_bind(spread)*/ num_threads(nbThreadsMaster)
    for (int idBlock = 0; idBlock < nbBlocks; idBlock++)
    {
        #pragma omp parallel for schedule(static, 1) default(none) \
            shared(image, result, width, height, \
                strideY, nbRows, batch_minor_weight, batch_major_weight, \
                nbRowsPerBlock, idBlock) \
            /*proc_bind(close)*/ num_threads(4)
        for (int k = 0; k < nbRowsPerBlock; k++)
        {
            int j = k + idBlock * nbRowsPerBlock;

            // SIMD
            const float* base = &image[j * strideY];
            float* baseResult = &result[j * strideY];
            const float* baseUp = &image[(j - 1) * strideY];
            const float* baseDown = &image[(j + 1) * strideY];

            batch_f center;
            batch_f left;

            int y = 0;
            {
                center = batch_f::load_aligned(base + (y * VS));
                batch_f acc = center * batch_major_weight;

                // right
                batch_f right = batch_f::load_aligned(base + ((y + 1) * VS));
                acc += right * batch_minor_weight;

                // up
                if (j > 0)
                {
                    batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                    acc += up * batch_minor_weight;
                }

                // down
                if (j < height - 1)
                {
                    batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                    acc += down * batch_minor_weight;
                }

                acc.store_aligned(baseResult + (y * VS));

                left = center;
                center = right;
            }

            for (y = 1; y < nbRows - 1; y++)
            {
                batch_f acc = center * batch_major_weight;

                // left
                acc += left * batch_minor_weight;
                
                // right
                batch_f right = batch_f::load_aligned(base + ((y + 1) * VS));
                acc += right * batch_minor_weight;

                // up
                if (j > 0)
                {
                    batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                    acc += up * batch_minor_weight;
                }

                // down
                if (j < height - 1)
                {
                    batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                    acc += down * batch_minor_weight;
                }

                acc.store_aligned(baseResult + (y * VS));

                left = center;
                center = right;
            }

            // Right
            {
                batch_f acc = center * batch_major_weight;

                // left
                acc += left * batch_minor_weight;

                // up
                if (j > 0)
                {
                    batch_f up = batch_f::load_aligned(baseUp + (y * VS));
                    acc += up * batch_minor_weight;
                }

                // down
                if (j < height - 1)
                {
                    batch_f down = batch_f::load_aligned(baseDown + (y * VS));
                    acc += down * batch_minor_weight;
                }

                acc.store_aligned(baseResult + (y * VS));
            }

            // gestion frontiere sur row[0] et row[max]
            const float* baseBottom = base + ((nbRows - 1) * VS);
            float* baseBottomResult = baseResult + ((nbRows - 1) * VS);
            for(int i = 0; i < VS; i++)
            {
                if(i > 0)
                {
                    baseResult[i] += baseBottom[i - 1] * minor_weight;
                }
                if(i < VS - 1)
                {
                    baseBottomResult[i] += base[i + 1] * minor_weight;
                }
            }
        }
    }
}

#ifdef USE_AVX2

void stencil_prefetch_xsimd_float(const int width, const int height, const int strideY,
    const float* __restrict image, float* __restrict result)
{
    ASSUME_ALIGNED(image, 32);
    ASSUME_ALIGNED(result, 32);

    using batch_f = xsimd::batch<float>;
    constexpr int VS = batch_f::size;

    const int nxBlock = width - (width % VS);
    ASSUME(nxBlock % VS == 0);

    int lastBlock = 0;
    if(width % VS == 0)
        lastBlock = VS;

    constexpr float minor_weight = 0.5f / 5.f;
    constexpr float major_weight = 3.0f / 5.f;

    for (int j = 0; j < height; j++)
    {
        const int base = j * strideY;

        int i = 0;

        int leftBlock = VS;
        if(base % VS != 0)
            leftBlock = base % VS;

        // left block
        for (; i < leftBlock; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            if (i > 0)
                r += minor_weight * image[id - 1];
            r += minor_weight * image[id + 1];
            if (j > 0)
                r += minor_weight * image[id - strideY];
            if (j < height - 1)
                r += minor_weight * image[id + strideY];

            result[id] = r;
        }

        // SIMD
        for (; i + VS <= (nxBlock - lastBlock); i += VS)
        {
            const int id = base + i;

            constexpr int PFA = 128;

            int pf = id + PFA;
            if (pf < base + width)
                _mm_prefetch((const char*)(image + pf), _MM_HINT_T1);

            if (j + 1 < height)
            {
                int pf2 = id + strideY + PFA;
                int pf2_end = (j + 1)*strideY + width;
                if (pf2 < pf2_end)
                    _mm_prefetch((const char*)(image + pf2), _MM_HINT_T1);
            }

            batch_f center = batch_f::load_aligned(image + id);
            batch_f acc = center * batch_f(major_weight);

            // left
            batch_f left = batch_f::load_unaligned(image + id - 1);
            acc += left * batch_f(minor_weight);

            // right
            batch_f right = batch_f::load_unaligned(image + id + 1);
            acc += right * batch_f(minor_weight);

            // up
            if (j > 0)
            {
                batch_f up = batch_f::load_aligned(image + id - strideY);
                acc += up * batch_f(minor_weight);
            }

            // down
            if (j < height - 1)
            {
                batch_f down = batch_f::load_aligned(image + id + strideY);
                acc += down * batch_f(minor_weight);
            }

            acc.store_aligned(&result[id]);
        }

        // right block
        for (; i < width; i++)
        {
            const int id = base + i;

            float r = major_weight * image[id];

            r += minor_weight * image[id - 1];
            if (i < width - 1)
                r += minor_weight * image[id + 1];
            if (j > 0)
                r += minor_weight * image[id - strideY];
            if (j < height - 1)
                r += minor_weight * image[id + strideY];

            result[id] = r;
        }
    }
}

#endif
