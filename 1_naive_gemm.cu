#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void gemm(const float* A, const float* B, float* C, int n)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if(row < n && col < n)
    {
        float sum = 0.0f;
        for(int i = 0; i < n; i++)
        {
            sum += A[row * n + i] * B[i * n + col];
        }
        C[row * n + col] = sum;
    }
}

int main(int argc, char** argv)
{
    int n = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)n * n * sizeof(float);

    std::vector<float> hA((size_t)n * n, 1.0f);
    std::vector<float> hB((size_t)n * n, 2.0f);
    std::vector<float> hC((size_t)n * n);

    float *dA, *dB, *dC;
    cudaMalloc(&dA, bytes);
    cudaMalloc(&dB, bytes);
    cudaMalloc(&dC, bytes);
    cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice);

    dim3 block(32, 32);
    dim3 grid((n + 31) / 32, (n + 31) / 32);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    gemm<<<grid, block>>>(dA, dB, dC, n);
    cudaDeviceSynchronize();

    const int reps = 10;
    cudaEventRecord(start);
    for(int r = 0; r < reps; r++)
    {
        gemm<<<grid, block>>>(dA, dB, dC, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= reps;

    double flops = 2.0 * n * n * n;
    double gflops = flops / (ms * 1e6);

    cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);

    printf("N = %d\n", n);
    printf("Time = %.3f\n", ms);
    printf("Flops = %.3f\n", flops);
    printf("GFlops = %.3f\n", gflops);
    printf("TFlops = %.3f\n", gflops / 1000.0);
    printf("C[0] = %.1f (%.1f)\n", hC[0], 2.0f * n);

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return 0;
}