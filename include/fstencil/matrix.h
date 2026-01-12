#pragma once

#include "types.h"

#include <xsimd/xsimd.hpp>

#include <cstdint>
#include <cstddef>

class MatrixBase
{
protected:
    int width;
    int height;

public:
    MatrixBase(int w, int h) : width(w), height(h) {}
    virtual ~MatrixBase() {}

    int getWidth() const { return width; }
    int getHeight() const { return height; }

    virtual void resize(int w, int h) { width = w; height = h; }
    virtual void initializeImage() = 0;

    virtual void* data() = 0;
    virtual const void* data() const = 0;

    virtual void applyStencil(MatrixBase& tmp) = 0;
    virtual void toOutputImage(const char* file_name) const = 0;
    virtual void toOutputAsciiImage(const char* file_name) const = 0;

    virtual const char* getDTypeStr() const = 0;
    virtual const double getDTypeSize() const = 0;
};

class MatrixDouble : public MatrixBase
{
protected:
    double* image;

public:
    MatrixDouble(int w, int h);
    MatrixDouble() : MatrixBase(0, 0), image(nullptr) {}
    virtual ~MatrixDouble() override;

    virtual void resize(int w, int h) override;
    void initializeImage() override;

    void* data() override { return image; }
    const void* data() const override { return image; }

    virtual void applyStencil(MatrixBase& tmp) override;
    void toOutputImage(const char* file_name) const override;
    void toOutputAsciiImage(const char* file_name) const override;

    virtual const char* getDTypeStr() const override { return "double"; };
    virtual const double getDTypeSize() const override { return sizeof(double); };
};

class MatrixReference : public MatrixDouble
{
public:
    MatrixReference(int w, int h) : MatrixDouble(w, h) {}
    MatrixReference() : MatrixDouble() {}
    virtual ~MatrixReference() override = default;

    virtual void applyStencil(MatrixBase& tmp) override;
};

class MatrixFloat : public MatrixBase
{
protected:
    float* image;

public:
    MatrixFloat(int w, int h);
    MatrixFloat() : MatrixBase(0, 0), image(nullptr) {}
    ~MatrixFloat() override;

    virtual void resize(int w, int h) override;
    virtual void initializeImage() override;

    void* data() override { return image; }
    const void* data() const override { return image; }

    virtual void applyStencil(MatrixBase& tmp) override;
    virtual void toOutputImage(const char* file_name) const override;
    virtual void toOutputAsciiImage(const char* file_name) const override;

    virtual const char* getDTypeStr() const override { return "float"; };
    virtual const double getDTypeSize() const override { return sizeof(float); };
};

class MatrixTrueAlignedFloat : public MatrixBase
{
protected:
    float* image = nullptr;
    int strideY;

public:
    MatrixTrueAlignedFloat(int w, int h);
    MatrixTrueAlignedFloat() : MatrixBase(0, 0), image(nullptr) {}
    ~MatrixTrueAlignedFloat() override;

    virtual void resize(int w, int h) override;
    virtual void initializeImage() override;

    void* data() override { return image; }
    const void* data() const override { return image; }

    virtual void applyStencil(MatrixBase& tmp) override = 0;
    virtual void toOutputImage(const char* file_name) const override;
    virtual void toOutputAsciiImage(const char* file_name) const override;

    virtual const char* getDTypeStr() const override { return "float"; };
    virtual const double getDTypeSize() const override { return sizeof(float); };

    virtual int alignementWidth() { return 32; }
};

class MatrixAlignedFloat : public MatrixFloat
{
public:
    MatrixAlignedFloat(int w, int h);
    MatrixAlignedFloat() : MatrixFloat(0, 0) {}
    ~MatrixAlignedFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixVectorizedFloat : public MatrixFloat
{
public:
    MatrixVectorizedFloat(int w, int h);
    MatrixVectorizedFloat() : MatrixFloat(0, 0) {}
    ~MatrixVectorizedFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixPaddingFloat : public MatrixFloat
{
public:
    // TO_DO Faire un padding qui prend en charge les width qui ne sont pas 
    // modulo les blockSize
    static constexpr int blockSize = 4;

public:
    MatrixPaddingFloat(int w, int h);
    MatrixPaddingFloat() : MatrixFloat(0, 0) {}
    ~MatrixPaddingFloat() override = default;

    virtual void resize(int w, int h) override;
    virtual void initializeImage() override;

    void applyStencil(MatrixBase& tmp) override;
    virtual void toOutputImage(const char* file_name) const override;
    virtual void toOutputAsciiImage(const char* file_name) const override;
};

class MatrixTiledFloat : public MatrixFloat
{
public:
    MatrixTiledFloat(int w, int h);
    MatrixTiledFloat() : MatrixFloat(0, 0) {}
    ~MatrixTiledFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixXsimdFloat : public MatrixTrueAlignedFloat
{
public:
    MatrixXsimdFloat(int w, int h);
    MatrixXsimdFloat() : MatrixTrueAlignedFloat(0, 0) {}
    ~MatrixXsimdFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
    virtual int alignementWidth() override;
};

class MatrixVectorizedXsimdFloat : public MatrixTrueAlignedFloat
{
public:
    MatrixVectorizedXsimdFloat(int w, int h);
    MatrixVectorizedXsimdFloat() : MatrixTrueAlignedFloat(0, 0) {}
    ~MatrixVectorizedXsimdFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixTiledXsimdFloat : public MatrixTrueAlignedFloat
{
public:
    MatrixTiledXsimdFloat(int w, int h);
    MatrixTiledXsimdFloat() : MatrixTrueAlignedFloat(0, 0) {}
    ~MatrixTiledXsimdFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
    virtual int alignementWidth() override;
};

class MatrixLayoutXsimdFloat : public MatrixTrueAlignedFloat
{
public:
    static constexpr int VS = xsimd::batch<float>::size;

    MatrixLayoutXsimdFloat(int w, int h);
    MatrixLayoutXsimdFloat() : MatrixTrueAlignedFloat(0, 0) {}
    ~MatrixLayoutXsimdFloat() override = default;

    virtual void applyStencil(MatrixBase& tmp) override;
    virtual int alignementWidth() override;

    virtual void initializeImage() override;
    virtual void toOutputImage(const char* file_name) const override;
    virtual void toOutputAsciiImage(const char* file_name) const override;
public:
    static inline constexpr int toId(int strideY, int x, int y)
    {
        int row = strideY / VS;
        int i = x / row;
        int j = x % row;

        return y * strideY + j * VS + i;
    }
};

class MatrixSlidingXsimdFloat : public MatrixLayoutXsimdFloat
{
public:
    static constexpr int VS = xsimd::batch<float>::size;

    MatrixSlidingXsimdFloat(int w, int h);
    MatrixSlidingXsimdFloat() : MatrixLayoutXsimdFloat(0, 0) {}
    ~MatrixSlidingXsimdFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixTemporalXsimdFloat : public MatrixLayoutXsimdFloat
{
public:
    static constexpr int VS = xsimd::batch<float>::size;

    MatrixTemporalXsimdFloat(int w, int h);
    MatrixTemporalXsimdFloat() : MatrixLayoutXsimdFloat(0, 0) {}
    ~MatrixTemporalXsimdFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixTemporalOptimizedXsimdFloat : public MatrixLayoutXsimdFloat
{
public:
    static constexpr int VS = xsimd::batch<float>::size;

    MatrixTemporalOptimizedXsimdFloat(int w, int h);
    MatrixTemporalOptimizedXsimdFloat() : MatrixLayoutXsimdFloat(0, 0) {}
    ~MatrixTemporalOptimizedXsimdFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixNaiveParallelXsimd : public MatrixLayoutXsimdFloat
{
public:
    static constexpr int VS = xsimd::batch<float>::size;

    MatrixNaiveParallelXsimd(int w, int h);
    MatrixNaiveParallelXsimd() : MatrixLayoutXsimdFloat(0, 0) {}
    ~MatrixNaiveParallelXsimd() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixSharedParallelXsimd : public MatrixLayoutXsimdFloat
{
public:
    static constexpr int VS = xsimd::batch<float>::size;

    MatrixSharedParallelXsimd(int w, int h);
    MatrixSharedParallelXsimd() : MatrixLayoutXsimdFloat(0, 0) {}
    ~MatrixSharedParallelXsimd() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

class MatrixFP16 : public MatrixBase
{
protected:
    uint16_t* image;

public:
    MatrixFP16(int w, int h);
    MatrixFP16() : MatrixBase(0, 0), image(nullptr) {}
    ~MatrixFP16() override;

    virtual void resize(int w, int h) override;
    void initializeImage() override;

    void* data() override { return image; }
    const void* data() const override { return image; }

    void applyStencil(MatrixBase& tmp) override;
    void toOutputImage(const char* file_name) const override;
    void toOutputAsciiImage(const char* file_name) const override;

    virtual const char* getDTypeStr() const override { return "fp16"; };
    virtual const double getDTypeSize() const override { return sizeof(uint16_t); };
};

class MatrixNativeFP16 : public MatrixBase
{
protected:
    fp16_t* image;

public:
    MatrixNativeFP16(int w, int h);
    MatrixNativeFP16() : MatrixBase(0, 0), image(nullptr) {}
    ~MatrixNativeFP16() override;

    virtual void resize(int w, int h) override;
    void initializeImage() override;

    void* data() override { return image; }
    const void* data() const override { return image; }

    void applyStencil(MatrixBase& tmp) override;
    void toOutputImage(const char* file_name) const override;
    void toOutputAsciiImage(const char* file_name) const override;

    virtual const char* getDTypeStr() const override { return "fp16"; };
    virtual const double getDTypeSize() const override { return sizeof(uint16_t); };
};

class MatrixXsimdFP16 : public MatrixFP16
{

public:
    MatrixXsimdFP16(int w, int h);
    MatrixXsimdFP16() : MatrixFP16(0, 0) {}
    ~MatrixXsimdFP16() override = default;

    void applyStencil(MatrixBase& tmp) override;
};

// On ne le met pas par simplicite, seulement dans applyStencil
// #ifdef USE_AVX2
class MatrixPrefetchXsimdFloat : public MatrixTrueAlignedFloat
{

public:
    MatrixPrefetchXsimdFloat(int w, int h);
    MatrixPrefetchXsimdFloat() : MatrixTrueAlignedFloat(0, 0) {}
    ~MatrixPrefetchXsimdFloat() override = default;

    void applyStencil(MatrixBase& tmp) override;
};
//#endif
