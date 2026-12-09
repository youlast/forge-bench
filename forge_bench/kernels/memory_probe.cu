// Section 4, lab 4.6 — where do caches end and VRAM begin?
// Read the same working set (n4 float4 = 16·n4 bytes) over and over inside ONE kernel,
// so launch overhead does not hide the cache effect.
//
//  * blockIdx.x  walks the working set (grid-stride loop, coalesced 16-byte loads)
//  * blockIdx.y  picks a "copy": every row of blocks reads the SAME bytes `reps` times,
//                so even a 64 KiB working set keeps every SM busy
//  * __ldcg()    = ld.global.cg: cache in L2 only, bypass L1. Without it each SM would
//                  re-read its own slice from its private L1 and we would measure L1, not L2.
// Total bytes read = 16 · n4 · gridDim.y · reps.
extern "C" __global__
void probe_read(const float4* __restrict__ x, const long long n4, const int reps, float* __restrict__ out)
{
    const long long start  = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)blockDim.x * gridDim.x;
    float acc = 0.0f;
    for (int r = 0; r < reps; ++r) {
        #pragma unroll 4
        for (long long i = start; i < n4; i += stride) {
            const float4 v = __ldcg(x + i);
            acc += (v.x + v.y) + (v.z + v.w);
        }
    }
    // The input is all ones, so this is never true; but the compiler cannot know that,
    // so it must keep every load (an unused sum would be deleted as dead code).
    if (acc == -1.0f) out[0] = acc;
}
