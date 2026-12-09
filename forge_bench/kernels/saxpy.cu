// Section 3, lab 3.6 — launch configuration.
// One thread per element. blockIdx/blockDim/threadIdx give each thread its global index.
extern "C" __global__
void saxpy(const float a, const float* __restrict__ x, float* __restrict__ y, const long long n)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // global thread id
    if (i < n) {                                                      // the last block may overhang
        y[i] = a * x[i] + y[i];
    }
}

// Same math with a grid-stride loop: a fixed number of blocks walks over any n.
extern "C" __global__
void saxpy_grid_stride(const float a, const float* __restrict__ x, float* __restrict__ y, const long long n)
{
    long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = a * x[i] + y[i];
    }
}
