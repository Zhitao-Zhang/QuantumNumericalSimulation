__device__ __forceinline__ float add_down(float a, float b) {
    float result;
    asm("add.rm.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// The matrix has already been checked for symmetry. Sum its lower triangle
// with downward rounding to obtain a lower bound on the exact spin energy.
__device__ __noinline__ void check_direct_energy(const float* matrix, const unsigned* signs,
                                                 float threshold, int* status) {
    constexpr int warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ unsigned words[(N + 31) / 32];
    __shared__ float partial[warps];
    __shared__ int slot;
    if (threadIdx.x == 0) slot = atomicAdd(status + 1, 1);
    if (threadIdx.x < (N + 31) / 32) words[threadIdx.x] = signs[threadIdx.x];
    __syncthreads();
    // A few uncertain states can be cheaper to score than replaying 64
    // trajectories. Fall back to the checked prefix for widespread misses.
    if (slot >= 4) {
        if (threadIdx.x == 0) atomicOr(status, 2);
        return;
    }

    float sum = 0.f;
    for (int i = warp; i < N; i += warps) {
        const unsigned spin = (words[i / 32] >> (i % 32)) & 1u;
        for (int j = lane; j < i; j += 32) {
            const unsigned other = (words[j / 32] >> lane) & 1u;
            const unsigned negate = (1u ^ spin ^ other) << 31;
            // Keep the sign flip in integer PTX so NVRTC cannot flush a
            // subnormal coupling while converting it to a signed addend.
            asm("{.reg .b32 v; xor.b32 v, %2, %3; add.rm.f32 %0, %1, v;}"
                : "=f"(sum) : "f"(sum), "r"(__float_as_uint(matrix[i * N + j])), "r"(negate));
        }
        if (lane == 0) {
            float diagonal;
            asm("mul.rm.f32 %0, %1, %2;" : "=f"(diagonal) : "f"(matrix[i * N + i]), "f"(-.5f));
            sum = add_down(sum, diagonal);
        }
    }
    for (int d = 16; d; d /= 2) sum = add_down(sum, __shfl_down_sync(0xffffffff, sum, d));
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float lower = 0.f;
        for (float value : partial) lower = add_down(lower, value);
        // Preserve subnormal energy bounds when the module enables FTZ.
        int passed;
        asm("{.reg .pred p; setp.gt.f32 p, %1, %2; selp.s32 %0, 1, 0, p;}"
            : "=r"(passed) : "f"(lower), "f"(threshold));
        if (!passed) atomicOr(status, 2);
    }
}

// For every spin vector s, 2H(s) >= ||s F||^2 - N*limit. Each signed
// integer feature dot is exact; a power-of-two scale restores its FP32 weight.
extern "C" __global__ void verify_scores(
    const unsigned* signs, const unsigned* planes, const int* sums,
    const float* scales, const float* limit, const float* best, int* status,
    const float* matrix) {
    constexpr int warps = 8, words = (N + 31) / 32;
    const int tick = blockIdx.y, row = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned positive = signs[(tick * B + row) * words + lane];
    const float threshold = best[row] + 257.f;
    // Shorter late prefixes reduce work. Any prefix gives a valid lower bound.
    const int rank = tick < 4 ? RANK : tick < 12 ? 160 : tick < 28 ? 128 : 56;
    __shared__ float contributions[warps], total;
    __shared__ int passed;
    if (threadIdx.x == 0) total = 0.f;
    __syncthreads();
    for (int first = 0; first < rank; first += warps) {
        const int feature = first + warp;
        int sum = 0;
        #pragma unroll
        for (int bit = 0; bit < 8; bit++) {
            const int count = __popc(positive & planes[(feature * 8 + bit) * words + lane]);
            sum += (bit == 7 ? -128 : 1 << bit) * count;
        }
        const int dot = 2 * __reduce_add_sync(0xffffffff, sum) - sums[feature];
        if (lane == 0) {
            const float value = dot * scales[feature];
            contributions[warp] = __fmul_rn(value, value);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float score = total;
            #pragma unroll
            for (float value : contributions) score = __fadd_rn(score, value);
            total = score;
            // Cover positive FP32 accumulation, the reference spin scores, and tanh saturation.
            passed = .5f * (__fmul_rn(score, .9998f) - N * limit[0]) > threshold;
        }
        __syncthreads();
        if (passed) return;
    }
    check_direct_energy(matrix, signs + (tick * B + row) * words, threshold, status);
}
