#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cublas_v2.h>

int main(int argc, char** argv)
{
    int n = (argc > 1) ? atoi(argv[1]) : 4096;
    int mode = (argc > 2) ? atoi(argv[2]) : 0;     // 0 = default, 1 = strict FP32, 2 = TF32 tensor cores
    size_t bytes = (size_t)n * n * sizeof(float);

    std::vector<float> hA((size_t)n * n);
    std::vector<float> hB((size_t)n * n);
    std::vector<float> hC((size_t)n * n);

    for (size_t i = 0; i < hA.size(); i++)
    {
        hA[i] = (float)(i % 7) - 3.0f;
        hB[i] = (float)(i % 5) - 2.0f;
    }

    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);
    if (mode == 1) cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
    if (mode == 2) cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH);

    const float alpha = 1.0f, beta = 0.0f;

    // cuBLAS is column-major. Row-major C = A*B is column-major C^T = B^T * A^T,
    // so B goes first and A second.
    for (int w = 0; w < 3; w++)                    // warmup
    {
        cublasStatus_t st = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                                        &alpha, dB, n, dA, n, &beta, dC, n);
        if (st != CUBLAS_STATUS_SUCCESS)
        {
            printf("cuBLAS error: %d\n", (int)st);
            return 1;
        }
    }
    cudaDeviceSynchronize();

    int reps = (n >= 2048) ? 20 : 200;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int r = 0; r < reps; r++)
    {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                    &alpha, dB, n, dA, n, &beta, dC, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= reps;

    double flops = 2.0 * n * n * n;
    double gflops = flops / (ms * 1e6);

    cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);

    int idx[5] = {0, 1, n / 2, n - 2, n - 1};
    int bad = 0;
    for (int a = 0; a < 5; a++)
    {
        for (int b = 0; b < 5; b++)
        {
            int r = idx[a], c = idx[b];
            double ref = 0.0;
            for (int k = 0; k < n; k++)
                ref += (double)hA[(size_t)r * n + k] * hB[(size_t)k * n + c];
            if (hC[(size_t)r * n + c] != (float)ref) bad++;
        }
    }

    const char* names[3] = {"default", "strict FP32", "TF32 tensor cores"};
    printf("cuBLAS SGEMM, N = %d, math mode: %s\n", n, names[mode < 3 ? mode : 0]);
    printf("Time = %.3f\n", ms);
    printf("GFlops = %.3f\n", gflops);
    printf("TFlops = %.3f\n", gflops / 1000.0);
    printf("Check: %s (%d of 25 sampled elements wrong)\n", bad ? "FAILED" : "OK", bad);

    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return bad ? 1 : 0;
}