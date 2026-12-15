#include <cstdio>

int main() {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("%s: %d SMs, %d threads/block, %d threads/SM, grid.x max %d\n", p.name, p.multiProcessorCount, p.maxThreadsPerBlock, p.maxThreadsPerMultiProcessor, p.maxGridSize[0]);
    return 0;
}
