#include <cstdio>
#include <cstdlib>
#include <vector>

#define BM 128
#define BN 128
#define BK 8
#define TM 8
#define TN 8
#define NTHREADS 256

template <bool VEC>

__global__ void vector_gemm(const float* A, const float* B, float* C, int n)
{
    __shared__ __align__(16) float As[BK][BM];
    __shared__ __align__(16) float Bs[BK][BN];

    int tid = threadIdx.x;
    int threadCol = tid % (BN / TN);
    int threadRow = tid / (BN / TN);

    int blockRow = blockIdx.y * BM;
    int blockCol = blockIdx.x * BN;

    int aRow = tid / 2;
    int aCol4 = (tid % 2) * 4;
    int bRow = tid / 32;
    int bCol4 = (tid % 32) * 4;

    float acc[TM][TN] = {0.0f};
    float regM[TM];
    float regN[TN];

    for(int t = 0; t < (n + BK - 1) / BK; t++)
    {
        int k0 = t * BK;
        
        int ar = blockRow + aRow, ac = k0 + aCol4;
        float4 a4;
        if(VEC)
        {
            a4 = (ar < n && ac < n) ? *reinterpret_cast<const float4*>(&A[(size_t)ar * n + ac]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        else
        {
            a4.x = (ar < n && ac + 0 < n) ? A[(size_t)ar * n + ac + 0] : 0.0f;
            a4.y = (ar < n && ac + 1 < n) ? A[(size_t)ar * n + ac + 1] : 0.0f;
            a4.z = (ar < n && ac + 2 < n) ? A[(size_t)ar * n + ac + 2] : 0.0f;
            a4.w = (ar < n && ac + 3 < n) ? A[(size_t)ar * n + ac + 3] : 0.0f;
        }

        As[aCol4 + 0][aRow] = a4.x;
        As[aCol4 + 1][aRow] = a4.y;
        As[aCol4 + 2][aRow] = a4.z;
        As[aCol4 + 3][aRow] = a4.w;


        int br = k0 + bRow, bc = blockCol + bCol4;
        float4 b4;
        if(VEC)
        {
            b4 = (br < n && bc < n) ? *reinterpret_cast<const float4*>(&B[(size_t)br * n + bc]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        else
        {
            b4.x = (br < n && bc + 0 < n) ? B[(size_t)br * n + bc + 0] : 0.0f;
            b4.y = (br < n && bc + 1 < n) ? B[(size_t)br * n + bc + 1] : 0.0f;
            b4.z = (br < n && bc + 2 < n) ? B[(size_t)br * n + bc + 2] : 0.0f;
            b4.w = (br < n && bc + 3 < n) ? B[(size_t)br * n + bc + 3] : 0.0f;  
        }

        *reinterpret_cast<float4*>(&Bs[bRow][bCol4]) = b4;
        __syncthreads();

        #pragma unroll
        for(int k = 0; k < BK; k++)
        {
            float4 m0 = *reinterpret_cast<const float4*>(&As[k][threadRow * TM]);
            float4 m1 = *reinterpret_cast<const float4*>(&As[k][threadRow * TM + 4]);
            float4 n0 = *reinterpret_cast<const float4*>(&Bs[k][threadCol * TN]);
            float4 n1 = *reinterpret_cast<const float4*>(&Bs[k][threadCol * TN + 4]);

            regM[0] = m0.x; regM[1] = m0.y; regM[2] = m0.z; regM[3] = m0.w;
            regM[4] = m1.x; regM[5] = m1.y; regM[6] = m1.z; regM[7] = m1.w;
            regN[0] = n0.x; regN[1] = n0.y; regN[2] = n0.z; regN[3] = n0.w;
            regN[4] = n1.x; regN[5] = n1.y; regN[6] = n1.z; regN[7] = n1.w;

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
        int row = blockRow + threadRow * TM + i;
        if(row < n)
        {
            int col0 = blockCol + threadCol * TN;
            float* cp = C + (size_t)row * n + col0;
            if(VEC)
            {
                if(col0 < n)
                {
                    *reinterpret_cast<float4*>(cp) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                }
                if(col0 + 4 < n)
                {
                    *reinterpret_cast<float4*>(cp + 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
                }
            }
            else
            {
                #pragma unroll
                for(int j = 0; j < TN; j++)
                {
                    if(col0 + j < n)
                    {
                        cp[j] = acc[i][j];
                    } 
                }
            }
        }
    }
} 

static void launch(const float* A, const float* B, float* C, int n, dim3 grid, dim3 block)
{
    if(n % 4 == 0)
    {
        vector_gemm<true><<<grid, block>>>(A, B, C, n);
    }
    else
    {
        vector_gemm<false><<<grid, block>>>(A, B, C, n);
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

    dim3 block(NTHREADS);
    dim3 grid((n + BN - 1) / BN, (n + BM - 1) / BM);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    launch(dA, dB, dC, n, grid, block);
    cudaDeviceSynchronize();

    const int reps = 10;
    cudaEventRecord(start);
    for(int r = 0; r < reps; r++)
    {
        launch(dA, dB, dC, n, grid, block);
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
            if(hC[(size_t)r * n + c] != (float)ref) bad++;
        }
    }

    printf("N = %d (%s path)\n", n, (n % 4 == 0) ? "float4" : "scalar");
    printf("Time = %.3f\n", ms);
    printf("Flops =  %.3f\n", flops);
    printf("GFlops = %.3f\n", gflops);
    printf("TFlops = %.3f\n", gflops / 1000.0);
    printf("Check: %s (%d of 25 sample elements wrong)\n", bad ? "FAILED" : "OK", bad);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return bad ? 1 : 0;
}