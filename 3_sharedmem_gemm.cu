#include <cstdio>
#include <cstdlib>
#include <vector>

#define TILE 16

__global__ void smem_gemm(const float* A, const float* B, float* C, int n)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int col = blockIdx.x * TILE + tx;
    int row = blockIdx.y * TILE + ty;

    float sum = 0.0f;

    for(int t = 0; t < (n + TILE - 1) / TILE; t++)
    {
        int aCol = t * TILE + tx;
        int bRow = t * TILE + ty;
        
        As[ty][tx] = (row < n && col < n) ? A[(size_t)row * n + aCol] : 0.0f;
        Bs[ty][tx] = (row < n && col < n) ? B[(size_t)bRow * n + col] : 0.0f;
        __syncthreads();

        for(int k = 0; k < TILE; k++)
        {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if(row < n && col < n)
    {
        C[(size_t)row * n + col] = sum;
    }
}

int main(int argc, char** argv)
{
    int n = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)n * n * sizeof(float);

    std::vector<float> hA((size_t)n * n);
    std::vector<float> hB((size_t)n * n);
    std::vector<float> hC((size_t)n * n);

    for(size_t i = 0; i < hA.size(); i++)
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

    dim3 block(TILE, TILE);
    dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    smem_gemm<<<grid, block>>>(dA, dB, dC, n);
    cudaDeviceSynchronize();

    const int reps = 10;
    cudaEventRecord(start);
    for(int r = 0; r < reps; r++)
    {
        smem_gemm<<<grid, block>>>(dA, dB, dC, n);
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

    printf("N = %d\n", n);
    printf("Time = %.3f\n", ms);
    printf("Flops = %.3f\n", flops);
    printf("GFlops = %.3f\n", gflops);
    printf("TFlops = %.3f\n", gflops / 1000.0);
    printf("Check: %s (%d of 25 sampled elements wrong)\n", bad ? "FAILED" : "OK", bad);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
}