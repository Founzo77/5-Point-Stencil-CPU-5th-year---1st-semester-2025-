#include <fstencil/matrix.h>
#include <fstencil/stencil.h>
#include <fstencil/types.h>

#include <iostream>

MatrixDouble::MatrixDouble(int w, int h) : MatrixBase(w, h)
{
    image = aligned_alloc_double(w * h);
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(double));
}

MatrixDouble::~MatrixDouble()
{
    if(image)
    {
        aligned_free(image);
        image = nullptr;
    }
}

void MatrixDouble::resize(int w, int h)
{
    MatrixBase::resize(w, h);
    if(image)
        aligned_free(image);

    image = aligned_alloc_double(w * h);
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(double));
}

void MatrixDouble::initializeImage()
{
    const int tile = 64;

    for (int jb = 0; jb < height; jb += tile) 
    {
        int jlim = (jb + tile < height) ? jb + tile : height;

        for (int ib = 0; ib < width; ib += tile) 
        {
            int ilim = (ib + tile < width) ? ib + tile : width;

            if ((ib + jb) % (tile * 2)) 
            {
                for (int j = jb; j < jlim; ++j) 
                {
                    double* row = image + (size_t)j * width + ib;

                    for (int i = ib; i < ilim; ++i)
                        row[i - ib] = 100.0f;
                }
            }
        }
    }
}

void MatrixDouble::applyStencil(MatrixBase& tmp)
{
    double* dst = reinterpret_cast<double*>(tmp.data());
    stencil_naive_scalar_double(width, height, width, height, image, dst);
}

void MatrixDouble::toOutputImage(const char *file_name) const
{
    FILE* fp = std::fopen(file_name, "wb");
    if (!fp) { perror("open"); exit(1); }

    fprintf(fp, "P5 %d %d 255\n", width, height);

    double maxv = 0.0;
    for (int j=0; j<height; j++)
        for (int i=0; i<width; i++)
            maxv = std::max(maxv, image[j*width + i]);

    for (int j=0; j<height; j++)
        for (int i=0; i<width; i++)
            std::fputc((unsigned char)(255.0 * image[j*width+i] / maxv), fp);

    fclose(fp);
}

void MatrixDouble::toOutputAsciiImage(const char* file_name) const
{
    FILE* fp = std::fopen(file_name, "w");
    if (!fp) { perror("open"); exit(1); }

    fprintf(fp, "P2\n%d %d\n255\n", width, height);

    double maxv = 0.0;
    for (int i = 0, n = width * height; i < n; i++)
        maxv = std::max(maxv, image[i]);

    if (maxv == 0) maxv = 1;

    for (int j = 0; j < height; j++) {
        for (int i = 0; i < width; i++) {
            int val = (int)(255.0 * image[j * width + i] / maxv);
            fprintf(fp, "%d ", val);
        }
        fprintf(fp, "\n");
    }

    fclose(fp);
}

void MatrixReference::applyStencil(MatrixBase& tmp)
{
    double* dst = reinterpret_cast<double*>(tmp.data());
    stencil_reference(width, height, width, height, image, dst);
}

MatrixFloat::MatrixFloat(int w, int h) : MatrixBase(w, h)
{
    image = aligned_alloc_float(w*h);
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(float));
}

MatrixFloat::~MatrixFloat()
{
    if(image)
    {
        aligned_free(image);
        image = nullptr;
    }
}

void MatrixFloat::resize(int w, int h)
{
    MatrixBase::resize(w, h);
    if(image)
        aligned_free(image);

    image = aligned_alloc_float(w*h);
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(float));
}

void MatrixFloat::initializeImage()
{
    const int tile = 64;

    for (int jb = 0; jb < height; jb += tile) 
    {
        int jlim = (jb + tile < height) ? jb + tile : height;

        for (int ib = 0; ib < width; ib += tile) 
        {
            int ilim = (ib + tile < width) ? ib + tile : width;

            if ((ib + jb) % (tile * 2)) 
            {
                for (int j = jb; j < jlim; ++j) 
                {
                    float* row = image + (size_t)j * width + ib;

                    for (int i = ib; i < ilim; ++i)
                        row[i - ib] = 100.0f;
                }
            }
        }
    }
}

void MatrixFloat::applyStencil(MatrixBase &tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_naive_scalar_float(width, height, width, height, image, dst);
}

void MatrixFloat::toOutputImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    convert_float_to_double(image, (double*)tmp.data(), width * height);
    tmp.toOutputImage(file_name);
}

void MatrixFloat::toOutputAsciiImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    convert_float_to_double(image, (double*)tmp.data(), width * height);
    tmp.toOutputAsciiImage(file_name);
}

MatrixTrueAlignedFloat::MatrixTrueAlignedFloat(int w, int h) : MatrixBase(0, 0)
{
    resize(w, h);
}

MatrixTrueAlignedFloat::~MatrixTrueAlignedFloat()
{
    if(image)
    {
        aligned_free(image);
        image = nullptr;
    }
}

void MatrixTrueAlignedFloat::resize(int w, int h)
{
    width = w;
    height = h;
    int alignBytes = alignementWidth(); // ex: 32 (AVX)
    int alignElems = alignBytes / sizeof(float); // ex: 32/4 = 8 floats

    strideY = ((width + alignElems - 1) / alignElems) * alignElems;

    MatrixBase::resize(w, h);

    if(image)
        aligned_free(image);

    size_t n = (size_t) strideY * (size_t) height;
    image = aligned_alloc_float(n);
    memset(image, 0, n * sizeof(float));
}

void MatrixTrueAlignedFloat::initializeImage()
{
    const int tile = 64;

    for (int jb = 0; jb < height; jb += tile) 
    {
        int jlim = std::min(jb + tile, height);

        for (int ib = 0; ib < width; ib += tile) 
        {
            int ilim = std::min(ib + tile, width);

            if ((ib + jb) % (tile * 2)) 
            {
                for (int j = jb; j < jlim; ++j) 
                {
                    float* row = image + (size_t)j * strideY;

                    for (int i = ib; i < ilim; ++i)
                        row[i] = 100.0f;
                }
            }
        }
    }
}

void MatrixTrueAlignedFloat::toOutputImage(const char *file_name) const
{
    MatrixDouble tmp(width, height);
    double* out = (double*)tmp.data();

    for (int j = 0; j < height; j++)
    {
        const float* src = image + j * strideY;
        for (int i = 0; i < width; i++)
            out[j * width + i] = src[i];
    }
    tmp.toOutputImage(file_name);
}

void MatrixTrueAlignedFloat::toOutputAsciiImage(const char *file_name) const
{
    MatrixDouble tmp(width, height);
    double* out = (double*)tmp.data();

    for (int j = 0; j < height; j++)
    {
        const float* src = image + j * strideY;
        for (int i = 0; i < width; i++)
            out[j * width + i] = src[i];
    }
    tmp.toOutputAsciiImage(file_name);
}

MatrixAlignedFloat::MatrixAlignedFloat(int w, int h) : MatrixFloat(w, h)
{

}

void MatrixAlignedFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_aligned_scalar_float(width, height, width, height, image, dst);
}

MatrixVectorizedFloat::MatrixVectorizedFloat(int w, int h) : MatrixFloat(w, h)
{

}

void MatrixVectorizedFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_vectorized_scalar_float(width, height, width, height, image, dst);
}

MatrixPaddingFloat::MatrixPaddingFloat(int w, int h) : MatrixFloat(0, 0)
{
    resize(w, h);
}

void MatrixPaddingFloat::resize(int w, int h)
{
    width = w;
    height = h;

    int paddedWidth  = w + 2 * blockSize;
    int paddedHeight = h + 2 * blockSize;

    if (image)
        aligned_free(image);

    image = aligned_alloc_float((size_t)paddedWidth * paddedHeight);

    memset(image, 0, sizeof(float) * (size_t)paddedWidth * paddedHeight);

}

void MatrixPaddingFloat::initializeImage()
{
    int paddedWidth  = width  + 2 * blockSize;
    int paddedHeight = height + 2 * blockSize;

    memset(image, 0, sizeof(float) * paddedWidth * paddedHeight);

    const int tile = 64;

    for (int jb = 0; jb < height; jb += tile)
    {
        int jlim = (jb + tile < height) ? jb + tile : height;

        for (int ib = 0; ib < width; ib += tile)
        {
            int ilim = (ib + tile < width) ? ib + tile : width;

            if ((ib + jb) % (tile * 2))
            {
                for (int j = jb; j < jlim; ++j)
                {
                    float* row = image + (size_t)(j + blockSize) * paddedWidth + (ib + blockSize);

                    for (int i = ib; i < ilim; ++i)
                        row[i - ib] = 100.0f;
                }
            }
        }
    }
}

void MatrixPaddingFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_padding_scalar_float(width, height, image, dst);
}

void MatrixPaddingFloat::toOutputImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);

    int paddedWidth = width + 2 * blockSize;

    // Copie de la zone utile seulement
    for (int j = 0; j < height; ++j)
    {
        const float* src = image + (size_t)(j + blockSize) * paddedWidth + blockSize;
        double* dst = ((double*)tmp.data()) + (size_t)j * width;

        for (int i = 0; i < width; ++i)
            dst[i] = src[i];
    }

    tmp.toOutputImage(file_name);
}

void MatrixPaddingFloat::toOutputAsciiImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);

    int paddedWidth = width + 2 * blockSize;

    for (int j = 0; j < height; ++j)
    {
        const float* src = image + (size_t)(j + blockSize) * paddedWidth + blockSize;
        double* dst = ((double*)tmp.data()) + (size_t)j * width;

        for (int i = 0; i < width; ++i)
            dst[i] = src[i];
    }

    tmp.toOutputAsciiImage(file_name);
}

MatrixTiledFloat::MatrixTiledFloat(int w, int h) : MatrixFloat(w, h)
{

}

void MatrixTiledFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_tiled_scalar_float(width, height, width, height, image, dst);
}

MatrixXsimdFloat::MatrixXsimdFloat(int w, int h) : MatrixTrueAlignedFloat(w, h)
{

}

void MatrixXsimdFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_naive_xsimd_float(width, height, strideY, image, dst);
}

int MatrixXsimdFloat::alignementWidth()
{
    return xsimd::batch<float>::arch_type::alignment();
}

MatrixVectorizedXsimdFloat::MatrixVectorizedXsimdFloat(int w, int h) : MatrixTrueAlignedFloat(w, h)
{

}

void MatrixVectorizedXsimdFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_vectorized_xsimd_float(width, height, strideY, image, dst);
}

MatrixTiledXsimdFloat::MatrixTiledXsimdFloat(int w, int h) : MatrixTrueAlignedFloat(w, h)
{

}

void MatrixTiledXsimdFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_tiled_xsimd_float(width, height, strideY, image, dst);
}

int MatrixTiledXsimdFloat::alignementWidth()
{
    return xsimd::batch<float>::arch_type::alignment();
}

MatrixLayoutXsimdFloat::MatrixLayoutXsimdFloat(int w, int h) : MatrixTrueAlignedFloat(w, h)
{

}

void MatrixLayoutXsimdFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_layout_xsimd_float(width, height, strideY, image, dst);
}

int MatrixLayoutXsimdFloat::alignementWidth()
{
    return VS;
}

void MatrixLayoutXsimdFloat::initializeImage()
{
    const int tile = 64;

    for (int jb = 0; jb < height; jb += tile) 
    {
        int jlim = std::min(jb + tile, height);

        for (int ib = 0; ib < width; ib += tile) 
        {
            int ilim = std::min(ib + tile, width);

            if ((ib + jb) % (tile * 2)) 
            {
                for (int j = jb; j < jlim; ++j) 
                {
                    for (int i = ib; i < ilim; ++i)
                    {
                        image[toId(strideY, i, j)] = 100.0f;
                    }
                }
            }
        }
    }
}

void MatrixLayoutXsimdFloat::toOutputImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    double* out = (double*)tmp.data();

    for (int j = 0; j < height; j++)
    {
        for (int i = 0; i < width; i++)
            out[j * width + i] = image[toId(strideY, i, j)];
    }
    tmp.toOutputImage(file_name);
}

void MatrixLayoutXsimdFloat::toOutputAsciiImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    double* out = (double*)tmp.data();

    for (int j = 0; j < height; j++)
    {
        for (int i = 0; i < width; i++)
            out[j * width + i] = image[toId(strideY, i, j)];
    }
    tmp.toOutputAsciiImage(file_name);
}

MatrixSlidingXsimdFloat::MatrixSlidingXsimdFloat(int w, int h) : MatrixLayoutXsimdFloat(w, h)
{
    
}

void MatrixSlidingXsimdFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_sliding_xsimd_float(width, height, strideY, image, dst);
}

MatrixTemporalXsimdFloat::MatrixTemporalXsimdFloat(int w, int h) : MatrixLayoutXsimdFloat(w, h)
{

}

void MatrixTemporalXsimdFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_temporal_xsimd_float(width, height, strideY, image, dst);
}

MatrixTemporalOptimizedXsimdFloat::MatrixTemporalOptimizedXsimdFloat(int w, int h) : 
    MatrixLayoutXsimdFloat(w, h)
{

}

void MatrixTemporalOptimizedXsimdFloat::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_temporal_optimized_xsimd_float(width, height, strideY, image, dst);
}

MatrixNaiveParallelXsimd::MatrixNaiveParallelXsimd(int w, int h) : MatrixLayoutXsimdFloat(w, h)
{

}

void MatrixNaiveParallelXsimd::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_naive_parallel_xsimd(width, height, strideY, image, dst);
}

MatrixSharedParallelXsimd::MatrixSharedParallelXsimd(int w, int h) : MatrixLayoutXsimdFloat(w, h)
{

}

void MatrixSharedParallelXsimd::applyStencil(MatrixBase& tmp)
{
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_shared_parallel_xsimd(width, height, strideY, image, dst);
}

MatrixFP16::MatrixFP16(int w, int h) : MatrixBase(w, h)
{
    image = aligned_alloc_u16(w*h);
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(uint16_t));
}

MatrixFP16::~MatrixFP16()
{
    if(image)
    {
        aligned_free(image);
        image = nullptr;
    }
}

void MatrixFP16::resize(int w, int h)
{
    MatrixBase::resize(w, h);
    if(image)
        aligned_free(image);

    image = aligned_alloc_u16(w*h);
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(uint16_t));
}

void MatrixFP16::initializeImage()
{
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(uint16_t));

    const int tile = 64;

    uint16_t encoded100 = float_to_fp16(100.0f);

    for (int jb = 0; jb < height; jb += tile) 
    {
        int jlim = (jb + tile < height) ? jb + tile : height;

        for (int ib = 0; ib < width; ib += tile) 
        {
            int ilim = (ib + tile < width) ? ib + tile : width;

            if ((ib + jb) % (tile * 2)) 
            {
                for (int j = jb; j < jlim; ++j)
                {
                    uint16_t* row = image + (size_t)j * width + ib;

                    for (int i = ib; i < ilim; ++i)
                        row[i - ib] = encoded100;
                }
            }
        }
    }
}

void MatrixFP16::applyStencil(MatrixBase& tmp)
{
    uint16_t* dst = reinterpret_cast<uint16_t*>(tmp.data());
    stencil_naive_scalar_fp16(width, height, width, height, image, dst);
}

void MatrixFP16::toOutputImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    convert_u16_fp16_to_double(image, (double*)tmp.data(), width * height);
    tmp.toOutputImage(file_name);
}

void MatrixFP16::toOutputAsciiImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    convert_u16_fp16_to_double(image, (double*)tmp.data(), width * height);
    tmp.toOutputAsciiImage(file_name);
}

MatrixNativeFP16::MatrixNativeFP16(int w, int h) : MatrixBase(w, h)
{
    image = reinterpret_cast<fp16_t*>(aligned_alloc_u16(w*h));
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(fp16_t));
}

MatrixNativeFP16::~MatrixNativeFP16()
{
    if(image)
    {
        aligned_free(image);
        image = nullptr;
    }
}

void MatrixNativeFP16::resize(int w, int h)
{
    MatrixBase::resize(w, h);
    if(image)
        aligned_free(image);

    image = reinterpret_cast<fp16_t*>(aligned_alloc_u16(w*h));
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(uint16_t));
}

void MatrixNativeFP16::initializeImage()
{
    size_t n = (size_t)width * (size_t)height;
    memset(image, 0, n * sizeof(fp16_t));

    const int tile = 64;

    fp16_t encoded100 = static_cast<fp16_t>(100.0f);

    for (int jb = 0; jb < height; jb += tile) 
    {
        int jlim = (jb + tile < height) ? jb + tile : height;

        for (int ib = 0; ib < width; ib += tile) 
        {
            int ilim = (ib + tile < width) ? ib + tile : width;

            if ((ib + jb) % (tile * 2)) 
            {
                for (int j = jb; j < jlim; ++j)
                {
                    fp16_t* row = image + (size_t)j * width + ib;

                    for (int i = ib; i < ilim; ++i)
                        row[i - ib] = encoded100;
                }
            }
        }
    }
}

void MatrixNativeFP16::applyStencil(MatrixBase& tmp)
{
    fp16_t* dst = reinterpret_cast<fp16_t*>(tmp.data());
    stencil_naive_scalar_native_fp16(width, height, width, height, image, dst);
}

void MatrixNativeFP16::toOutputImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    double* data = reinterpret_cast<double*>(tmp.data());
    for (std::size_t i = 0; i < width * height; ++i)
        data[i] = static_cast<double>(image[i]);
    tmp.toOutputImage(file_name);
}

void MatrixNativeFP16::toOutputAsciiImage(const char* file_name) const
{
    MatrixDouble tmp(width, height);
    double* data = reinterpret_cast<double*>(tmp.data());
    for (std::size_t i = 0; i < width * height; ++i)
        data[i] = static_cast<double>(image[i]);
    tmp.toOutputAsciiImage(file_name);
}

MatrixXsimdFP16::MatrixXsimdFP16(int w, int h) : MatrixFP16(w, h)
{

}

void MatrixXsimdFP16::applyStencil(MatrixBase& tmp)
{
    uint16_t* dst = reinterpret_cast<uint16_t*>(tmp.data());
    stencil_naive_xsimd_fp16(width, height, width, height, image, dst);
}

MatrixPrefetchXsimdFloat::MatrixPrefetchXsimdFloat(int w, int h) : MatrixTrueAlignedFloat(w, h)
{

}

void MatrixPrefetchXsimdFloat::applyStencil(MatrixBase& tmp)
{
#ifdef USE_AVX2
    float* dst = reinterpret_cast<float*>(tmp.data());
    stencil_prefetch_xsimd_float(width, height, strideY, image, dst);
#endif
}
