#include <math.h>
#include <iostream>
#include <iomanip>

void prettyPrint(int N, float *x) {
    int valuesPerLine = 16;
    for (int i = 0; i < N; i++) {
        std::cout << std::setw(3) << x[i] << " ";
        if ((i + 1) % valuesPerLine == 0)
            std::cout << "\n";
    }
    std::cout << "\n";
}

void printHeader(const std::string& label) {
    const int totalWidth = 60;
    int textWidth = static_cast<int>(label.size());
    int side = (totalWidth - textWidth) / 2;
    std::cout << std::string(side, '-') << label << std::string(side, '-') << "\n\n";
}


__global__
void threadPattern(int n, float *x)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int j = i; j < n; j += stride) x[j] = threadIdx.x;
}

__global__
void blockPattern(int n, float *x)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int j = i; j < n; j += stride) x[j] = blockIdx.x;
}

__global__ void globalIndexPattern(int n, float *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int j = i; j < n; j += stride) x[j] = i;  // store global linear thread index
}

void runPatterns(int numBlocks, int blockSize, int N, float *buffer) {
    std::string label = std::to_string(numBlocks) + " Block(s), " +
                        std::to_string(blockSize) + " Thread(s) on " +
                        std::to_string(N) + " elements";
    printHeader(label);

    std::cout << "Thread pattern:\n";
    threadPattern<<<numBlocks, blockSize>>>(N, buffer);
    cudaDeviceSynchronize();
    prettyPrint(N, buffer);

    std::cout << "Block pattern:\n";
    blockPattern<<<numBlocks, blockSize>>>(N, buffer);
    cudaDeviceSynchronize();
    prettyPrint(N, buffer);

    std::cout << "Global index pattern:\n";
    globalIndexPattern<<<numBlocks, blockSize>>>(N, buffer);
    cudaDeviceSynchronize();
    prettyPrint(N, buffer);

    std::cout << "\n";
}


int main()
{
    int N = 128;
    float *example;
    cudaMallocManaged(&example, N * sizeof(float));

    runPatterns(1, 128, N, example);
    runPatterns(2, 32, N, example);
    runPatterns(4, 16, N, example);


    cudaFree(example);

    return 0;
}