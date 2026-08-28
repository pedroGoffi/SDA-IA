#include "backend/backend.hpp"
#include "backend/kernel/BackendKernels.hpp"
#include <CL/cl.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace training {

auto getDeviceString(
    cl_device_id device,
    cl_device_info parameter
) -> std::string
{
    std::size_t size = 0;

    cl_int error =
        clGetDeviceInfo(
            device,
            parameter,
            0,
            nullptr,
            &size
        );

    if (error != CL_SUCCESS) {
        return {};
    }

    std::string value(size, '\0');

    clGetDeviceInfo(
        device,
        parameter,
        size,
        value.data(),
        nullptr
    );

    if (!value.empty() && value.back() == '\0') {
        value.pop_back();
    }

    return value;
}


Backend::Backend()
{
    initialize();
}



Backend::~Backend()
{
    clear();
}


void Backend::initialize()
{
    if (initialized_) {
        return;
    }

    cl_uint platformCount = 0;

    checkError(
        clGetPlatformIDs(
            0,
            nullptr,
            &platformCount
        ),
        "clGetPlatformIDs"
    );

    if (platformCount == 0) {
        throw std::runtime_error(
            "No OpenCL platform found"
        );
    }

    std::vector<cl_platform_id> platforms(
        platformCount
    );

    checkError(
        clGetPlatformIDs(
            platformCount,
            platforms.data(),
            nullptr
        ),
        "clGetPlatformIDs"
    );

    platform_ = nullptr;
    device_ = nullptr;

    for (const auto platform : platforms) {

        cl_uint deviceCount = 0;

        const cl_int result =
            clGetDeviceIDs(
                platform,
                CL_DEVICE_TYPE_GPU,
                0,
                nullptr,
                &deviceCount
            );

        if (
            result == CL_SUCCESS &&
            deviceCount > 0
        ) {
            platform_ = platform;

            std::vector<cl_device_id> devices(
                deviceCount
            );

            checkError(
                clGetDeviceIDs(
                    platform,
                    CL_DEVICE_TYPE_GPU,
                    deviceCount,
                    devices.data(),
                    nullptr
                ),
                "clGetDeviceIDs"
            );

            device_ = devices.front();

            break;
        }
    }

    if (device_ == nullptr) {
        throw std::runtime_error(
            "No OpenCL GPU device found"
        );
    }

    context_ =
        clCreateContext(
            nullptr,
            1,
            &device_,
            nullptr,
            nullptr,
            nullptr
        );

    if (context_ == nullptr) {
        throw std::runtime_error(
            "Unable to create OpenCL context"
        );
    }

    cl_int error = CL_SUCCESS;

    queue_ =
        clCreateCommandQueue(
            context_,
            device_,
            0,
            &error
        );

    checkError(
        error,
        "clCreateCommandQueue"
    );

    buildProgram();

    matmulKernel_ =
        createKernel("matmul");

    matmulTransposeBKernel_ =
        createKernel("matmul_transpose_b");

    matmulTransposeAKernel_ =
        createKernel("matmul_transpose_a");

    addKernel_ =
        createKernel("add");

    multiplyKernel_ =
        createKernel("multiply");

    scaleKernel_ =
        createKernel("scale");

    geluKernel_ =
        createKernel("gelu");

    geluBackwardKernel_ =
        createKernel("gelu_backward");

    softmaxKernel_ =
        createKernel("softmax");

    crossEntropyKernel_ =
        createKernel("cross_entropy");

    crossEntropyBackwardKernel_ =
        createKernel("cross_entropy_backward");

    causalMaskKernel_ =
        createKernel("causal_mask");

    attentionSoftmaxKernel_ =
        createKernel("attention_softmax");

    embeddingLookupKernel_ =
        createKernel("embedding_lookup");

    embeddingBackwardKernel_ =
        createKernel("embedding_backward");

    layerNormKernel_ =
        createKernel("layer_norm");

    layerNormBackwardKernel_ =
        createKernel("layer_norm_backward");

    sgdKernel_ =
        createKernel("sgd");

    initialized_ = true;
}


void Backend::checkError(
    cl_int error,
    const char* operation
) const
{
    if (error == CL_SUCCESS) {
        return;
    }

    throw std::runtime_error(
        std::string(operation) +
        " failed with OpenCL error code: " +
        std::to_string(error)
    );
}

void Backend::buildProgram()
{
    const char* source =
        backendKernels;

    const std::size_t sourceLength =
        std::strlen(source);

    cl_int error = CL_SUCCESS;

    program_ =
        clCreateProgramWithSource(
            context_,
            1,
            &source,
            &sourceLength,
            &error
        );

    checkError(
        error,
        "clCreateProgramWithSource"
    );

    error =
        clBuildProgram(
            program_,
            1,
            &device_,
            nullptr,
            nullptr,
            nullptr
        );

    if (error != CL_SUCCESS) {

        std::size_t logSize = 0;

        clGetProgramBuildInfo(
            program_,
            device_,
            CL_PROGRAM_BUILD_LOG,
            0,
            nullptr,
            &logSize
        );

        std::string log(
            logSize,
            '\0'
        );

        clGetProgramBuildInfo(
            program_,
            device_,
            CL_PROGRAM_BUILD_LOG,
            logSize,
            log.data(),
            nullptr
        );

        std::ostringstream message;

        message
            << "OpenCL program build failed\n"
            << log;

        throw std::runtime_error(
            message.str()
        );
    }
}


auto Backend::createKernel(
    const char* name
) -> cl_kernel
{
    cl_int error = CL_SUCCESS;

    cl_kernel kernel =
        clCreateKernel(
            program_,
            name,
            &error
        );

    checkError(
        error,
        name
    );

    return kernel;
}


void Backend::synchronize()
{
    checkError(
        clFinish(queue_),
        "clFinish"
    );
}


void Backend::clear()
{
    if (matmulKernel_) {
        clReleaseKernel(matmulKernel_);
        matmulKernel_ = nullptr;
    }

    if (matmulTransposeBKernel_) {
        clReleaseKernel(matmulTransposeBKernel_);
        matmulTransposeBKernel_ = nullptr;
    }

    if (matmulTransposeAKernel_) {
        clReleaseKernel(matmulTransposeAKernel_);
        matmulTransposeAKernel_ = nullptr;
    }

    if (addKernel_) {
        clReleaseKernel(addKernel_);
        addKernel_ = nullptr;
    }

    if (multiplyKernel_) {
        clReleaseKernel(multiplyKernel_);
        multiplyKernel_ = nullptr;
    }

    if (scaleKernel_) {
        clReleaseKernel(scaleKernel_);
        scaleKernel_ = nullptr;
    }

    if (geluKernel_) {
        clReleaseKernel(geluKernel_);
        geluKernel_ = nullptr;
    }

    if (geluBackwardKernel_) {
        clReleaseKernel(geluBackwardKernel_);
        geluBackwardKernel_ = nullptr;
    }

    if (softmaxKernel_) {
        clReleaseKernel(softmaxKernel_);
        softmaxKernel_ = nullptr;
    }

    if (crossEntropyKernel_) {
        clReleaseKernel(crossEntropyKernel_);
        crossEntropyKernel_ = nullptr;
    }

    if (crossEntropyBackwardKernel_) {
        clReleaseKernel(
            crossEntropyBackwardKernel_
        );

        crossEntropyBackwardKernel_ = nullptr;
    }

    if (causalMaskKernel_) {
        clReleaseKernel(causalMaskKernel_);
        causalMaskKernel_ = nullptr;
    }

    if (attentionSoftmaxKernel_) {
        clReleaseKernel(
            attentionSoftmaxKernel_
        );

        attentionSoftmaxKernel_ = nullptr;
    }

    if (embeddingLookupKernel_) {
        clReleaseKernel(
            embeddingLookupKernel_
        );

        embeddingLookupKernel_ = nullptr;
    }

    if (embeddingBackwardKernel_) {
        clReleaseKernel(
            embeddingBackwardKernel_
        );

        embeddingBackwardKernel_ = nullptr;
    }

    if (layerNormKernel_) {
        clReleaseKernel(layerNormKernel_);
        layerNormKernel_ = nullptr;
    }

    if (layerNormBackwardKernel_) {
        clReleaseKernel(
            layerNormBackwardKernel_
        );

        layerNormBackwardKernel_ = nullptr;
    }

    if (sgdKernel_) {
        clReleaseKernel(sgdKernel_);
        sgdKernel_ = nullptr;
    }

    if (program_) {
        clReleaseProgram(program_);
        program_ = nullptr;
    }

    if (queue_) {
        clReleaseCommandQueue(queue_);
        queue_ = nullptr;
    }

    if (context_) {
        clReleaseContext(context_);
        context_ = nullptr;
    }

    device_ = nullptr;
    platform_ = nullptr;
    initialized_ = false;
}


auto Backend::allocate(
    std::size_t elements
) -> float*
{
    if (elements == 0) {
        return nullptr;
    }

    cl_int error = CL_SUCCESS;

    cl_mem buffer =
        clCreateBuffer(
            context_,
            CL_MEM_READ_WRITE,
            elements * sizeof(float),
            nullptr,
            &error
        );

    checkError(
        error,
        "clCreateBuffer"
    );

    return reinterpret_cast<float*>(buffer);
}


void Backend::deallocate(
    float* device
)
{
    if (device == nullptr) {
        return;
    }

    checkError(
        clReleaseMemObject(
            reinterpret_cast<cl_mem>(device)
        ),
        "clReleaseMemObject"
    );
}


void Backend::upload(
    const Matrix& host,
    float* device
)
{
    if (host.empty()) {
        return;
    }

    const std::size_t rows =
        host.size();

    const std::size_t columns =
        host.front().size();

    std::vector<float> contiguous(
        rows * columns
    );

    for (std::size_t row = 0; row < rows; ++row) {

        std::copy(
            host[row].begin(),
            host[row].end(),
            contiguous.begin() +
                row * columns
        );
    }

    checkError(
        clEnqueueWriteBuffer(
            queue_,
            reinterpret_cast<cl_mem>(device),
            CL_TRUE,
            0,
            contiguous.size() * sizeof(float),
            contiguous.data(),
            0,
            nullptr,
            nullptr
        ),
        "clEnqueueWriteBuffer"
    );
}


void Backend::download(
    const float* device,
    Matrix& host
)
{
    if (host.empty()) {
        return;
    }

    const std::size_t rows =
        host.size();

    const std::size_t columns =
        host.front().size();

    std::vector<float> contiguous(
        rows * columns
    );

    checkError(
        clEnqueueReadBuffer(
            queue_,
            reinterpret_cast<cl_mem>(
                const_cast<float*>(device)
            ),
            CL_TRUE,
            0,
            contiguous.size() * sizeof(float),
            contiguous.data(),
            0,
            nullptr,
            nullptr
        ),
        "clEnqueueReadBuffer"
    );

    for (std::size_t row = 0; row < rows; ++row) {

        std::copy(
            contiguous.begin() +
                row * columns,
            contiguous.begin() +
                (row + 1) * columns,
            host[row].begin()
        );
    }
}


void Backend::upload(
    const std::vector<float>& host,
    float* device
)
{
    if (host.empty()) {
        return;
    }

    checkError(
        clEnqueueWriteBuffer(
            queue_,
            reinterpret_cast<cl_mem>(device),
            CL_TRUE,
            0,
            host.size() * sizeof(float),
            host.data(),
            0,
            nullptr,
            nullptr
        ),
        "clEnqueueWriteBuffer"
    );
}


void Backend::download(
    const float* device,
    std::vector<float>& host
)
{
    if (host.empty()) {
        return;
    }

    checkError(
        clEnqueueReadBuffer(
            queue_,
            reinterpret_cast<cl_mem>(
                const_cast<float*>(device)
            ),
            CL_TRUE,
            0,
            host.size() * sizeof(float),
            host.data(),
            0,
            nullptr,
            nullptr
        ),
        "clEnqueueReadBuffer"
    );
}


void Backend::upload(
    const std::vector<std::size_t>& host,
    std::size_t* device
)
{
    if (host.empty()) {
        return;
    }

    std::vector<unsigned long> values(
        host.begin(),
        host.end()
    );

    checkError(
        clEnqueueWriteBuffer(
            queue_,
            reinterpret_cast<cl_mem>(device),
            CL_TRUE,
            0,
            values.size() * sizeof(unsigned long),
            values.data(),
            0,
            nullptr,
            nullptr
        ),
        "clEnqueueWriteBuffer"
    );
}


void Backend::matmul(
    const float* A,
    const float* B,
    float* C,
    std::size_t M,
    std::size_t N,
    std::size_t K
)
{
    cl_mem a =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(A)
        );

    cl_mem b =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(B)
        );

    cl_mem c =
        reinterpret_cast<cl_mem>(C);

    clSetKernelArg(
        matmulKernel_,
        0,
        sizeof(cl_mem),
        &a
    );

    clSetKernelArg(
        matmulKernel_,
        1,
        sizeof(cl_mem),
        &b
    );

    clSetKernelArg(
        matmulKernel_,
        2,
        sizeof(cl_mem),
        &c
    );

    cl_ulong m = M;
    cl_ulong n = N;
    cl_ulong k = K;

    clSetKernelArg(
        matmulKernel_,
        3,
        sizeof(cl_ulong),
        &m
    );

    clSetKernelArg(
        matmulKernel_,
        4,
        sizeof(cl_ulong),
        &n
    );

    clSetKernelArg(
        matmulKernel_,
        5,
        sizeof(cl_ulong),
        &k
    );

    const std::size_t global[] = {
        M,
        N
    };

    checkError(
        clEnqueueNDRangeKernel(
            queue_,
            matmulKernel_,
            2,
            nullptr,
            global,
            nullptr,
            0,
            nullptr,
            nullptr
        ),
        "matmul"
    );
}


void Backend::matmulTransposeB(
    const float* A,
    const float* B,
    float* C,
    std::size_t M,
    std::size_t N,
    std::size_t K
)
{
    cl_mem a =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(A)
        );

    cl_mem b =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(B)
        );

    cl_mem c =
        reinterpret_cast<cl_mem>(C);

    clSetKernelArg(
        matmulTransposeBKernel_,
        0,
        sizeof(cl_mem),
        &a
    );

    clSetKernelArg(
        matmulTransposeBKernel_,
        1,
        sizeof(cl_mem),
        &b
    );

    clSetKernelArg(
        matmulTransposeBKernel_,
        2,
        sizeof(cl_mem),
        &c
    );

    cl_ulong m = M;
    cl_ulong n = N;
    cl_ulong k = K;

    clSetKernelArg(
        matmulTransposeBKernel_,
        3,
        sizeof(cl_ulong),
        &m
    );

    clSetKernelArg(
        matmulTransposeBKernel_,
        4,
        sizeof(cl_ulong),
        &n
    );

    clSetKernelArg(
        matmulTransposeBKernel_,
        5,
        sizeof(cl_ulong),
        &k
    );

    const std::size_t global[] = {
        M,
        N
    };

    checkError(
        clEnqueueNDRangeKernel(
            queue_,
            matmulTransposeBKernel_,
            2,
            nullptr,
            global,
            nullptr,
            0,
            nullptr,
            nullptr
        ),
        "matmulTransposeB"
    );
}


void Backend::matmulTransposeA(
    const float* A,
    const float* B,
    float* C,
    std::size_t M,
    std::size_t N,
    std::size_t K
)
{
    cl_mem a =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(A)
        );

    cl_mem b =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(B)
        );

    cl_mem c =
        reinterpret_cast<cl_mem>(C);

    clSetKernelArg(
        matmulTransposeAKernel_,
        0,
        sizeof(cl_mem),
        &a
    );

    clSetKernelArg(
        matmulTransposeAKernel_,
        1,
        sizeof(cl_mem),
        &b
    );

    clSetKernelArg(
        matmulTransposeAKernel_,
        2,
        sizeof(cl_mem),
        &c
    );

    cl_ulong m = M;
    cl_ulong n = N;
    cl_ulong k = K;

    clSetKernelArg(
        matmulTransposeAKernel_,
        3,
        sizeof(cl_ulong),
        &m
    );

    clSetKernelArg(
        matmulTransposeAKernel_,
        4,
        sizeof(cl_ulong),
        &n
    );

    clSetKernelArg(
        matmulTransposeAKernel_,
        5,
        sizeof(cl_ulong),
        &k
    );

    const std::size_t global[] = {
        M,
        N
    };

    checkError(
        clEnqueueNDRangeKernel(
            queue_,
            matmulTransposeAKernel_,
            2,
            nullptr,
            global,
            nullptr,
            0,
            nullptr,
            nullptr
        ),
        "matmulTransposeA"
    );
}

void Backend::gelu(
    const float* input,
    float* output,
    std::size_t elements
)
{
    if (elements == 0) {
        return;
    }

    cl_mem in =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(input)
        );

    cl_mem out =
        reinterpret_cast<cl_mem>(output);

    clSetKernelArg(
        geluKernel_,
        0,
        sizeof(cl_mem),
        &in
    );

    clSetKernelArg(
        geluKernel_,
        1,
        sizeof(cl_mem),
        &out
    );

    cl_ulong n = elements;

    clSetKernelArg(
        geluKernel_,
        2,
        sizeof(cl_ulong),
        &n
    );

    const std::size_t global[] = {
        elements
    };

    checkError(
        clEnqueueNDRangeKernel(
            queue_,
            geluKernel_,
            1,
            nullptr,
            global,
            nullptr,
            0,
            nullptr,
            nullptr
        ),
        "gelu"
    );
}


void Backend::geluBackward(
    const float* input,
    const float* gradient,
    float* output,
    std::size_t elements
)
{
    if (elements == 0) {
        return;
    }

    cl_mem in =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(input)
        );

    cl_mem grad =
        reinterpret_cast<cl_mem>(
            const_cast<float*>(gradient)
        );

    cl_mem out =
        reinterpret_cast<cl_mem>(output);

    clSetKernelArg(
        geluBackwardKernel_,
        0,
        sizeof(cl_mem),
        &in
    );

    clSetKernelArg(
        geluBackwardKernel_,
        1,
        sizeof(cl_mem),
        &grad
    );

    clSetKernelArg(
        geluBackwardKernel_,
        2,
        sizeof(cl_mem),
        &out
    );

    cl_ulong n = elements;

    clSetKernelArg(
        geluBackwardKernel_,
        3,
        sizeof(cl_ulong),
        &n
    );

    const std::size_t global[] = {
        elements
    };

    checkError(
        clEnqueueNDRangeKernel(
            queue_,
            geluBackwardKernel_,
            1,
            nullptr,
            global,
            nullptr,
            0,
            nullptr,
            nullptr
        ),
        "geluBackward"
    );
}

}
