// Section 3, lessons 3.5 / lab 3.6 — warp divergence.
// A warp (32 threads) executes one instruction stream. If threads of the SAME warp take
// different branches, the warp runs both paths one after the other with lanes masked off.
// The two paths are separate loops with different constants; the compiled PTX keeps two
// loops (it does not fuse them into one loop with selected constants), so a split warp
// really runs one loop and then the other.

__device__ __forceinline__ float path_a(float v, int iters) {
    for (int k = 0; k < iters; ++k) v = v * 1.000001f + 0.5f;
    return v;
}
__device__ __forceinline__ float path_b(float v, int iters) {
    for (int k = 0; k < iters; ++k) v = v * 0.999999f - 0.25f;
    return v;
}

// 1) every thread takes path A — no branch at all
extern "C" __global__
void branch_uniform(float* __restrict__ out, const long long n, const int iters)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = path_a((float)i, iters);
}

// 2) branch on the WARP index: whole warps go one way → no divergence
extern "C" __global__
void branch_warp_aligned(float* __restrict__ out, const long long n, const int iters)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = (float)i;
    if ((threadIdx.x / 32) % 2 == 0) v = path_a(v, iters);
    else                             v = path_b(v, iters);
    out[i] = v;
}

// 3) branch on odd/even lane: every warp is split in half → both paths run serially
extern "C" __global__
void branch_divergent(float* __restrict__ out, const long long n, const int iters)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = (float)i;
    if (threadIdx.x % 2 == 0) v = path_a(v, iters);
    else                      v = path_b(v, iters);
    out[i] = v;
}
