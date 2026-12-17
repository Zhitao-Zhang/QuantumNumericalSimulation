// Explicit PTX preserves IEEE subnormals with the NVRTC options used by CuPy.
__device__ __forceinline__ float add_rn(float a, float b) {
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ float mul_rn(float a, float b) {
    float result;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// Match the contiguous FP32 row sum in ATen 2.8: four accumulators per lane,
// then a left fold followed by ascending shuffle offsets.
extern "C" __global__ void sum_spin_products(const float* product, const float* spins, float* energy) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const int offset = row * N, misalignment = offset % 4;
    const int head = misalignment ? 4 - misalignment : 0;
    const int tail = head + (N - head) / 4 * 4;
    float sums[4] = {};
    if (misalignment && lane >= misalignment && lane < 4) {
        const int i = offset + lane - misalignment;
        sums[0] = add_rn(sums[0], mul_rn(product[i], spins[i]));
    }
    #pragma unroll
    for (int col = head + 4 * lane; col < tail; col += 128) {
        const float4 p = *reinterpret_cast<const float4*>(product + offset + col);
        const float4 s = *reinterpret_cast<const float4*>(spins + offset + col);
        sums[0] = add_rn(sums[0], mul_rn(p.x, s.x));
        sums[1] = add_rn(sums[1], mul_rn(p.y, s.y));
        sums[2] = add_rn(sums[2], mul_rn(p.z, s.z));
        sums[3] = add_rn(sums[3], mul_rn(p.w, s.w));
    }
    if (tail + lane < N) {
        const int i = offset + tail + lane;
        sums[0] = add_rn(sums[0], mul_rn(product[i], spins[i]));
    }
    float sum = add_rn(add_rn(add_rn(sums[0], sums[1]), sums[2]), sums[3]);
    #pragma unroll
    for (int step = 1; step < 32; step *= 2)
        sum = add_rn(sum, __shfl_down_sync(0xffffffff, sum, step));
    if (lane == 0) energy[row] = mul_rn(sum, -.5f);
}
