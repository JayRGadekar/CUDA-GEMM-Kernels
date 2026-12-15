// Naive GEMM (C = A * B) vs cuBLAS. Row-major, FP32, square N x N.
// Build: nvcc -arch=native -O3 gemm.cu -o gemm.exe -lcublas
// Run:   gemm.exe [N]     (default N = 4096)

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CUDA_CHECK(x)                                                        \
    do {                                                                     \
        cudaError_t e = (x);                                                 \
        if (e != cudaSuccess) {                                              \
            printf("CUDA error: %s (%s:%d)\n", cudaGetErrorString(e),        \
                   __FILE__, __LINE__);                                      \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// One thread computes one element of C.
__global__ void naive_gemm(int n, const float* A, const float* B, float* C) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < n) {
        float sum = 0.f;
        for (int k = 0; k < n; k++) sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

int main(int argc, char** argv) {
    int n = (argc > 1) ? atoi(argv[1]) : 4096;
    size_t bytes = (size_t)n * n * sizeof(float);
    double flops = 2.0 * n * n * n;

    // Random inputs in [-1, 1]
    std::vector<float> hA((size_t)n * n), hB((size_t)n * n);
    srand(1);
    for (auto& v : hA) v = 2.f * rand() / RAND_MAX - 1.f;
    for (auto& v : hB) v = 2.f * rand() / RAND_MAX - 1.f;

    float *dA, *dB, *dC, *dRef;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMalloc(&dRef, bytes));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle;
    cublasCreate(&handle);
    const float alpha = 1.f, beta = 0.f;

    // cuBLAS is column-major. Row-major C = A*B equals column-major C^T = B^T * A^T,
    // so we pass B first and A second.
    auto run_cublas = [&]() {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                    &alpha, dB, n, dA, n, &beta, dRef, n);
    };

    dim3 block(32, 32);
    dim3 grid((n + block.x - 1) / block.x, (n + block.y - 1) / block.y);
    auto run_naive = [&]() { naive_gemm<<<grid, block>>>(n, dA, dB, dC); };

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);

    // Time a kernel: 1 warmup run, then the average of `reps` runs.
    auto time_ms = [&](auto&& fn, int reps) {
        fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaEventRecord(t0);
        for (int i = 0; i < reps; i++) fn();
        cudaEventRecord(t1);
        CUDA_CHECK(cudaEventSynchronize(t1));
        float ms;
        cudaEventElapsedTime(&ms, t0, t1);
        return ms / reps;
    };

    float ms_cublas = time_ms(run_cublas, 5);
    float ms_naive = time_ms(run_naive, 3);
    CUDA_CHECK(cudaGetLastError());

    // Correctness: compare naive result against cuBLAS.
    std::vector<float> hC((size_t)n * n), hRef((size_t)n * n);
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, bytes, cudaMemcpyDeviceToHost));
    double max_diff = 0;
    for (size_t i = 0; i < hC.size(); i++)
        max_diff = fmax(max_diff, fabs((double)hC[i] - hRef[i]));

    printf("N = %d\n", n);
    printf("cuBLAS : %8.3f ms  %8.1f GFLOPS\n", ms_cublas, flops / (ms_cublas * 1e6));
    printf("naive  : %8.3f ms  %8.1f GFLOPS  (%.1f%% of cuBLAS)\n",
           ms_naive, flops / (ms_naive * 1e6), 100.0 * ms_cublas / ms_naive);
    printf("max |naive - cuBLAS| = %g  %s\n", max_diff,
           max_diff < 1e-2 ? "(OK)" : "(CHECK: too large)");

    cublasDestroy(handle);
    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dRef);
    return 0;
}
