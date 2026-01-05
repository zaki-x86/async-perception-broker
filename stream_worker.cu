#include <cuda_runtime.h>
#include "utils.cu"
#include "vision_kernels.cuh"

/**
 * StreamWorker: The Execution Lane
 * Each instance owns its own CUDA stream and device memory.
 */
 class StreamWorker {
    public:
        cudaStream_t stream;
        float *d_buffer;
        float *h_pinned_output; // Pinned memory for fast read-back
        size_t size;
        int id;
    
        StreamWorker(int workerId, size_t bufferSize) : id(workerId), size(bufferSize) {
            gpuErrchk(cudaStreamCreate(&stream));
            gpuErrchk(cudaMalloc(&d_buffer, size));
            
            // Allocate Pinned Host Memory for the output
            // This allows the GPU to write back while the CPU continues other tasks
            gpuErrchk(cudaHostAlloc(&h_pinned_output, size, cudaHostAllocDefault));
        }
    
        ~StreamWorker() {
            gpuErrchk(cudaFree(d_buffer));
            gpuErrchk(cudaFreeHost(h_pinned_output));
            gpuErrchk(cudaStreamDestroy(stream));
        }
    
        void processAsync(const float* h_input) {
            // 1. ASYNC UPLOAD: PCIe transfer starts, CPU returns immediately
            gpuErrchk(cudaMemcpyAsync(d_buffer, h_input, size, cudaMemcpyHostToDevice, stream));
    
            // 2. KERNEL DISPATCH: (Placeholder for our Vision Kernel)
            VisionKernels::applyThresholdAsync(d_buffer, size, 0.5f, stream);
    
            // 3. ASYNC DOWNLOAD: Start moving result back to pinned host memory
            gpuErrchk(cudaMemcpyAsync(h_pinned_output, d_buffer, size, cudaMemcpyDeviceToHost, stream));
        }
    };