// Section 8, lab 8.5 / util-trap — one tiny block that keeps "a kernel running".
// nvidia-smi GPU-Util counts time when ANY kernel runs, not how many SMs are busy.
extern "C" __global__
void spin(float* __restrict__ out, const int iters)
{
    float v = threadIdx.x;
    for (int k = 0; k < iters; ++k) v = v * 1.0000001f + 1e-7f;   // 2 FLOP per iteration
    out[threadIdx.x] = v;
}
