#ifndef VISION_KERNELS_CUH
#define VISION_KERNELS_CUH

#include <cuda_runtime.h>

/**
 * Interface for the Vision Processing logic.
 * We pass the stream handle to ensure the kernel is queued in the correct async lane.
 */
namespace VisionKernels {
    void applyThresholdAsync(float* d_data, int n, float threshold, cudaStream_t stream);
}

/**
 * The actual GPU code. 
 * Every thread checks its specific data point against a threshold.
 */
 __global__ 
 void thresholdKernel(float* data, int n, float threshold) {
     int idx = blockIdx.x * blockDim.x + threadIdx.x;
 
     if (idx < n) {
         // Simple logic: if signal is below threshold, kill it.
         // Otherwise, normalize it to a 0.0 - 1.0 range.
         float val = data[idx];
         if (val < threshold) {
             data[idx] = 0.0f;
         } else {
             // Mock normalization
             data[idx] = (val - threshold) / (1.0f - threshold);
         }
     }
 }

 namespace VisionKernels {
    void applyThresholdAsync(float* d_data, int n, float threshold, cudaStream_t stream) {
        // Grid math optimized for our 1024-element mock frames
        int blockSize = 256;
        int gridSize = (n + blockSize - 1) / blockSize;

        // Launching on the specific stream provided by the StreamWorker
        thresholdKernel<<<gridSize, blockSize, 0, stream>>>(d_data, n, threshold);
    }
}

#endif