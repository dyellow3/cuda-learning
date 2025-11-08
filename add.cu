// Following https://developer.nvidia.com/blog/even-easier-introduction-cuda/

#include <iostream>
#include <math.h>

__global__
void add(int n, float *x, float *y)
{
    // blockIdx.x  -> current block in the grid
    // blockDim.x  -> threads per block
    // threadIdx.x -> thread's index within its block

	// Use grid stripe loop -> https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/
	// allows total threads < total elements
	int index = blockIdx.x * blockDim.x + threadIdx.x;
	int stride = blockDim.x * gridDim.x;
	for (int i = index; i < n; i += stride)
		y[i] = x[i] + y[i];
}

int main(void)
{
	int N = (1 << 20) * 10; // 10M elements

	// Allocate Unified Memory (accessible from GPU or CPU) -> https://developer.nvidia.com/blog/unified-memory-in-cuda-6/
	float *x, *y, *sum;
	// With cudaMalloc, arrays initalzied on CPU, we get memory bottleneck when transferring to GPU
	// Can use cudaMemPrefetchAsync later to prefetch, ensures data is on GPU before kernel needs
	cudaMallocManaged(&x, N*sizeof(float));
	cudaMallocManaged(&y, N*sizeof(float));

	for (int i = 0; i < N; i++) {
		x[i] = 1.0f;
		y[i] = 2.0f;
	}

	// Prefetch data to GPU before kernel launch
	cudaMemLocation location;
	location.type = cudaMemLocationTypeDevice;
    location.id = 0;
    cudaMemPrefetchAsync(x, N * sizeof(float), location, 0);
    cudaMemPrefetchAsync(y, N * sizeof(float), location, 0);

	// Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
	
	// Grid:   Collection of all blocks launched by a kernel
	// Block:  Collection of threads (grouped into warps) that execute together on a single SM
	// Thread: Individual execution unit (executed by one CUDA core)

	// Each block runs entirely on one SM, one SM can run many blocks.
	// Choosing block sizes that are multiples of 32 ensures full warp utilization.
	// ex: blocksize = 256 threads (8 warps per block)
	int blockSize = 256;
	int numBlocks = (N + blockSize - 1) / blockSize;

	// Run kernel on N elements on GPU
    // Each thread within block executes the kernel function (SIMT)
	add<<<numBlocks, blockSize>>>(N, x, y);
	
	// Wait for GPU to finish before accessing on host
	cudaDeviceSynchronize();
	
	cudaEventRecord(stop);

    // Wait for kernel to finish
    cudaEventSynchronize(stop);

    // Get elapsed time (ms)
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "Kernel execution time: " << milliseconds << " ms" << std::endl;

	// Check for errors
	float maxError = 0.0f;
	for (int i = 0; i < N; i++)
		maxError = fmax(maxError, fabs(y[i]-3.0f));
	std::cout << "Max error: " << maxError << std::endl;

	// Free memory
	cudaFree(x);
	cudaFree(y);

	// Destroy events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

	return 0;
}

