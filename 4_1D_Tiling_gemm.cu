#include <cstdio>
#include <cstdlib>
#include <vector>

#define BM 64
#define BN 64 
#define BK 8
#define TM 8

__global__ void tiling_gemm(const float* A, const float* B, float* C, int n)
{
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;
    int threadCol = tid % BN;
    int threadRow = tid / BN;

    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    int aRow = tid / BK;
    int aCol = tid % BK;
    int bRow = tid / BN;
    int bCol = tid % BN;

    float acc[TM] = {0.0f};
    
    for(int t = 0; t < (n + BK - 1) / BK; t++)
    {
        int k0 = t * BK;

        int ar = blockRow + aRow, ac = k0 + aCol;
        As[aRow][aCol] = (ar < n && ac < n) ? A[(size_t)ar * n + ac] : 0.0f;

        int br = k0 + bRow, bc = blockCol + bCol;
        Bs[bRow][bCol] = (br < n && bc < n) ? B[(size_t)br * n + bc] : 0.0f;
        __syncthreads();

        for(int k = 0; k < BK; k++)
        {
            float b = Bs[k][threadCol];
            for(int r = 0; r < TM; r++)
            {
                acc[r] += As[threadRow * TM + r][k] * b;
            }
        }
        __syncthreads();
    }
    int col = blockCol + threadCol;
    for(int r = 0; r < TM; r++)
    {
        int row = blockRow + threadRow * TM + r;
        if(row < n && col < n)
        {
            C[(size_t)row * n + col] = acc[r];
        }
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

    dim3 block(512);
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    tiling_gemm<<<grid, block>>>(dA, dB, dC, n);

    cudaDeviceSynchronize();

    const int reps = 10;
    cudaEventRecord(start);
    for(int r = 0; r < reps; r++)
    {
        tiling_gemm<<<grid, block>>>(dA, dB, dC, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess)
    {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= reps;

    double flops = 2.0 * n * n * n;
    double gflops = flops / (ms * 1e6);

    cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);

    int idx[5] = {0, 1, n / 2, n - 2, n - 1};
    int bad = 0;
    for(int a = 0; a < 5; a++)
    {
        for(int b = 0; b < 5; b++)
        {
            int r = idx[a], c = idx[b];
            double ref = 0.0;
            for(int k = 0; k < n; k++)
            {
                ref += (double)hA[(size_t)r * n + k] * hB[(size_t)k * n + c];
            }
            if(hC[(size_t)r * n + c] != (float)ref)
            {
                bad++;
            }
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
    return bad ? 1 : 0;
}