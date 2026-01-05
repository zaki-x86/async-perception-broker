#ifndef UTILS_CU_H
#define UTILS_CU_H

#include <cstdio>
#include <cuda_runtime.h>
#include <cstdlib>

// Error handling macro (Standard for our project)
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true) {
    if (code != cudaSuccess) {
        fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

#endif // UTILS_CU_H