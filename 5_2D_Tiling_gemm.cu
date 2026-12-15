#include <cstdio>
#include <cstdlib>
#include <vector>

#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8
#define NTHREADS 256

__global__ void Tiling_gemm_2D(const float* A, const float* B, float* C, int n)
{
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    int tid = threadIdx.x;
    int threadCol = tid % (BN / TN);
    int threadRow = tid / (BN / TN);

    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    int aRow = tid / BK;
    int aCol = tid % BK;
    int bRow = tid / BN;
    int bCol = tid % BN;

    float acc[TM][TN] = {0.0f};
    float regM[TM];
    float regN[TN];

    for(int t = 0; t < (n + BK - 1) / BK; t++)
    {
        int k0 = t * BK;
        
        for(int off = 0; off < BM; off += NTHREADS / BK)
        {
            int r = blockRow + aRow + off, c = k0 + aCol;
            As[aRow + off][aCol] = (r < n && c < n) ? A[(size_t)r * n + c] : 0.0f;
        }
        for(int off = 0; off < BK; off += NTHREADS / BN)
        {
            int r = k0 + bRow + off, c = blockCol + bCol;
            Bs[bRow + off][bCol] = (r < n && c < n) ? B[(size_t)r * n + c] : 0.0f;
        }
        __syncthreads();

        for(int k = 0; k < BK; k++)
        {
            #pragma unroll
            for(int i = 0; i < TM; i++) regM[i] = As[threadRow * TM + i][k];
            #pragma unroll
            for(int j = 0; j < TN; j++) regN[j] = Bs[k][threadCol * TN + j];

            #pragma unroll 
            for(int i = 0; i < TM; i++)
            {
                #pragma unroll
                for(int j = 0; j < TN; j++)
                {
                    acc[i][j] += regM[i] * regN[j];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for(int i = 0; i < TM; i++)
    {
        #pragma unroll
        for(int j = 0; j < TN; j++)
        {
            int row = blockRow + threadRow * TM + i;
            int col = blockCol + threadCol * TN + j;
            if(row < n && col < n)
            {
                C[(size_t)row * n + col] = acc[i][j];
            }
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

    for(int i = 0; i < hA.size(); i++)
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

    dim3 block(NTHREADS);
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    Tiling_gemm_2D<<<grid, block>>>(dA, dB, dC, n);
    cudaDeviceSynchronize();

    const int reps = 10;
    cudaEventRecord(start);
    for(int i = 0; i < reps; i++)
    {
        Tiling_gemm_2D<<<grid, block>>>(dA, dB, dC, n);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaError_t err = cudaGetLastError();
    if(err != cudaSuccess)
    {
        printf("Cuda Error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= reps;

    double flops = 2.0 * n * n * n;
    double gflops = flops / (ms * 1e6);

    cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost);

    int idx[5] = {0, 1, n /2, n - 2, n - 1};
    int bad = 0; 
    for(int a = 0; a < 5; a++)
    {
        for(int b = 0; b < 5; b++)
        {
            int r = idx[a], c = idx[b];
            double ref = 0.0f;
            for(int k = 0; k < n; k++)
            {
                ref += (double)hA[(size_t)r * n + k] * (double)hB[(size_t)k * n + c];
            }
            if(hC[(size_t)r * n + c] != (float)ref) bad++;
        }
    }

    printf("N = %d\n", n);
    printf("Time = %.3f\n", ms);
    printf("flops = %.3f\n", flops);
    printf("Gflops = %.3f\n", gflops);
    printf("Tflops = %.3f\n", gflops / 1000.0);
    printf("Check %s (%d of 25 sampled elements wrong)\n", bad ? "FAILED" : "OK", bad);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return bad ? 1 : 0;
}