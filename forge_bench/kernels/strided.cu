// Section 4, lab 4.6 — memory coalescing.
// Neighbouring threads reading neighbouring addresses → one wide transaction per warp.
// With a stride, each thread touches its own 32-byte sector → most fetched bytes are wasted.
extern "C" __global__
void strided_read(const float* __restrict__ in, float* __restrict__ out, const long long n_out, const int stride)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_out) {
        out[i] = in[i * stride];
    }
}
