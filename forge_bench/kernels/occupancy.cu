// Section 8, lab 8.5 — occupancy vs latency hiding.
// A memory-bound read kernel. Dynamic shared memory per block is NOT needed by the math:
// we request it only to limit how many blocks fit on one SM, which lowers occupancy.
// The size passed at launch (shared_mem=...) is reserved for every block whether the
// kernel touches it or not; the code below only uses smem[0].
extern "C" __global__
void read_sum(const float* __restrict__ x, float* __restrict__ out, const long long n)
{
    extern __shared__ float smem[];
    if (threadIdx.x == 0) smem[0] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        acc += x[i];
    }
    atomicAdd(&smem[0], acc);              // block sum (keeps the loads from being dead code)
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(out, smem[0]);
}
