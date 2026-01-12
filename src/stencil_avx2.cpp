#include <cstdio>
#include <cstdlib>
#include <iostream>

#include <fstencil/stencil.h>

#ifdef USE_AVX2

#include <immintrin.h>

// TO_DO : __restrict

void stencil_avx2_naive_unaligned_double(const int nx, const int ny, const int width, 
    const int height,  const double* __restrict image, double* __restrict result)
{
    constexpr int simdSizeRow = 4;

    constexpr double minorWeight = 0.5 / 5.0;
    constexpr double majorWeight = 3.0 / 5.0;

    alignas(32) constexpr double minorWeights[4] = { 
        minorWeight, minorWeight, minorWeight, minorWeight,
    };

    alignas(32) constexpr double majorWeights[4] = {
        majorWeight, majorWeight, majorWeight, majorWeight,
    };

    __m256d smidMinorWeights = _mm256_load_pd(minorWeights);
    __m256d smidMajorWeights = _mm256_load_pd(majorWeights);

    for (int j = 0; j < ny; j++) 
    {
        if(j == 0)
        {
            for (int i = 0; i < nx; i += simdSizeRow) 
            {
                // Assign current line
                int id = j * width + i;

                __m256d currentRow = _mm256_load_pd(&image[id]);
                
                __m256d newCurrentRow = _mm256_mul_pd(smidMajorWeights, currentRow);
                _mm256_store_pd(&result[id], newCurrentRow);
            }
        }
        
        for (int i = 0; i < nx; i += simdSizeRow) 
        {
            int id = j * width + i;

            __m256d currentRow = _mm256_load_pd(&image[id]);
            __m256d minorCurrentRow = _mm256_mul_pd(smidMinorWeights, currentRow);

            if(j > 0)
            {
                // update top row
                int topIdRow = (j - 1) * width + i;
                __m256d topRow = _mm256_load_pd(&result[topIdRow]);
                __m256d updatedTopRow = _mm256_add_pd(minorCurrentRow, topRow);
                _mm256_store_pd(&result[topIdRow], updatedTopRow);

                // update current line
                __m256d toUpdateRow = _mm256_load_pd(&result[id]);
                __m256d updatedCurrentRow = _mm256_fmadd_pd(smidMajorWeights, currentRow, toUpdateRow);
                _mm256_store_pd(&result[id], updatedCurrentRow);
            }

            // update left row
            if(i > 0)
            {
                int leftIdRow = j * width + (i - 1);
                __m256d leftRow = _mm256_loadu_pd(&result[leftIdRow]);
                __m256d updatedLeftRow = _mm256_add_pd(minorCurrentRow, leftRow);
                _mm256_storeu_pd(&result[leftIdRow], updatedLeftRow);
            }
            else
            {
                for(int tmpi = 1; tmpi < simdSizeRow; tmpi++)
                {
                    int leftId = j * width + (tmpi - 1);
                    int srcId = j * width + tmpi;
                    result[leftId] += image[srcId] * minorWeight;
                }
            }

            // assign first time bottom row
            if(j < ny - 1)
            {
                int bottomIdRow = (j + 1) * width + i;
                _mm256_store_pd(&result[bottomIdRow], minorCurrentRow);
            }

            // right row
            if(i < nx - simdSizeRow)
            {
                int rightIdRow = j * width + (i + 1);

                __m256d rightRow = _mm256_loadu_pd(&result[rightIdRow]);
                __m256d updatedRightRow = _mm256_add_pd(minorCurrentRow, rightRow);
                _mm256_storeu_pd(&result[rightIdRow], updatedRightRow);
            }
            else // TO_DO Handle last i + 1 dans i < nx - simdSizeRow
            {
                for(int tmpi = i; tmpi < nx - 1; tmpi++)
                {
                    int rightId = j * width + (tmpi + 1);
                    int srcId = j * width + tmpi;
                    result[rightId] += image[srcId] * minorWeight;
                }
            }
        }
    }
}

#if defined(__AVX512F__) || defined(USE_MSVC)
void stencil_avx512_naive_unaligned_double(const int nx, const int ny, const int width, 
    const int height, const double* image, double* result)
{
    constexpr int simdSizeRow = 6;

    // TO_DO Ajouter le *1/5

    alignas(64) constexpr double weightsTopBottom[8] = { 
        0, 0.5, 0, 
        0, 0.5, 0,
        0, 0, // Padding
    };

    alignas(64) constexpr double weightMiddle[8] = {
        0.5, 3, 0.5,
        0.5, 3, 0.5,
        0, 0 // Padding
    };

    __m512d smidWeightsTopBottom = _mm512_loadu_pd(weightsTopBottom);
    __m512d smidWeightMiddle = _mm512_loadu_pd(weightMiddle);

    for (int j = 0; j < ny; j++) 
    {
        for (int i = 0; i < nx; i += simdSizeRow) 
        {
            int id = j * width + i;

            __m512d currentRow = _mm512_loadu_pd(&image[id]);

            // update top row
            if(j > 0)
            {
                int topIdRow = (j - 1) * width + i;
                __m512d topRow = _mm512_loadu_pd(&result[topIdRow]);
                __m512d updatedTopRow = _mm512_fmadd_pd(smidWeightsTopBottom, currentRow, topRow);
                _mm512_storeu_pd(&result[topIdRow], updatedTopRow);
            }

            if(j == 0) // Assign current line
            {
                __m512d newTopRow = _mm512_mul_pd(smidWeightMiddle, currentRow);
                _mm512_storeu_pd(&result[id], newTopRow);
            }
            else // update current line
            {
                __m512d toUpdateRow = _mm512_loadu_pd(&result[id]);
                __m512d updatedBottomRow = _mm512_fmadd_pd(smidWeightMiddle, currentRow, toUpdateRow);
                _mm512_storeu_pd(&result[id], updatedBottomRow);
            }

            // assign first time bottom row
            if(j < ny - 1)
            {
                int bottomIdRow = (j + 1) * width + i;
                __m512d updatedBottomRow = _mm512_mul_pd(smidWeightsTopBottom, currentRow);
                _mm512_storeu_pd(&result[bottomIdRow], updatedBottomRow);
            }
        }
    }
}
#endif

#endif