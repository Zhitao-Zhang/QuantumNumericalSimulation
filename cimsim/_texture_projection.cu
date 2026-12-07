// Four K partitions. One warp packs each column in increasing source-row order.
constexpr int tiles = (N + 31) / 32;
constexpr int prefix = 60;

extern "C" __global__ void pack_columns(const float* matrix, int2* edges, int* lengths) {
    const int lane = threadIdx.x % 32;
    const int col = blockIdx.x * 8 + threadIdx.x / 32;
    const int part = blockIdx.y;
    const int base = (part * tiles + col / 32) * 256 * 32 + col % 32;
    int count = 0;
    for (int group = 0; group < 8; ++group) {
        const int k = part * 256 + group * 32 + lane;
        const float value = k < N && col < N ? matrix[k * N + col] : 0.f;
        const bool nonzero = (__float_as_uint(value) & 0x7fffffffU) != 0;
        const unsigned mask = __ballot_sync(0xffffffff, nonzero);
        if (nonzero) {
            const int slot = count + __popc(mask & ((1u << lane) - 1));
            edges[base + slot * 32] = make_int2(k, __float_as_int(value));
        }
        count += __popc(mask);
    }
    for (int slot = count + lane; slot < prefix; slot += 32)
        edges[base + slot * 32] = make_int2(0, 0);
    if (lane == 0) lengths[part * tiles * 32 + col] = count;
}

// CuPy enables FTZ for NVRTC. Explicit PTX preserves IEEE subnormals.
__device__ __forceinline__ float add_rn(float a, float b) {
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float result;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(result) : "f"(a), "f"(b), "f"(c));
    return result;
}

__device__ __forceinline__ float4 amplitudes(cudaTextureObject_t texture, int index) {
    const int4 bits = tex1Dfetch<int4>(texture, index);
    return make_float4(__int_as_float(bits.x), __int_as_float(bits.y),
                       __int_as_float(bits.z), __int_as_float(bits.w));
}

__device__ __forceinline__ void accumulate(float4& sum, float4 x, float weight) {
    sum.x = fma_rn(x.x, weight, sum.x);
    sum.y = fma_rn(x.y, weight, sum.y);
    sum.z = fma_rn(x.z, weight, sum.z);
    sum.w = fma_rn(x.w, weight, sum.w);
}

extern "C" __global__ void project_and_score(
    cudaTextureObject_t amplitude, const int2* __restrict__ edges, const int* lengths,
    float* __restrict__ field, const float* symmetric, const int* counts, const int* flips,
    const float* stable, float* change, const float* matrix, const int* nonfinite,
    const unsigned* flip_words, const unsigned* positive_words, int use_masks, int score_only) {
    const int t = threadIdx.x;
    if (score_only || blockIdx.x >= tiles * 8) {
        const int row = score_only ? blockIdx.x : blockIdx.x - tiles * 8;
        const int warp = t / 32, lane = t % 32, count = counts[row];
        float sum = 0.f;
        if (use_masks) {
            const unsigned flips_word = lane < tiles ? flip_words[row * tiles + lane] : 0;
            const unsigned signs_word = lane < tiles ? positive_words[row * tiles + lane] : 0;
            unsigned active = __ballot_sync(0xffffffff, flips_word != 0);
            float delta[4] = {};
            while (active) {
                const int word = __ffs(active) - 1;
                active &= active - 1;
                unsigned bits = __shfl_sync(0xffffffff, flips_word, word);
                const unsigned signs = __shfl_sync(0xffffffff, signs_word, word);
                while (bits) {
                    const int bit = __ffs(bits) - 1;
                    bits &= bits - 1;
                    const unsigned sign = (signs & (1U << bit)) ? 0U : 0x80000000U;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const int col = warp * 128 + g * 32 + lane;
                        if (col < N) {
                            const float w = symmetric[(32 * word + bit) * N + col];
                            delta[g] = add_rn(delta[g], __uint_as_float(__float_as_uint(w) ^ sign));
                        }
                    }
                }
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int col = warp * 128 + g * 32 + lane;
                if (col < N) sum = fma_rn(delta[g], stable[row * N + col], sum);
            }
        } else {
            for (int group = 0; group < 4; ++group) {
                const int col = warp * 128 + lane + group * 32;
                if (count && col < N) {
                    float delta = 0.f;
                    for (int i = 0; i < count; ++i) {
                        const int code = flips[row * N + i];
                        const float weight = symmetric[(abs(code) - 1) * N + col];
                        const unsigned sign = code > 0 ? 0U : 0x80000000U;
                        delta = add_rn(delta, __uint_as_float(__float_as_uint(weight) ^ sign));
                    }
                    sum = fma_rn(delta, stable[row * N + col], sum);
                }
            }
        }
        for (int d = 16; d; d /= 2) sum = add_rn(sum, __shfl_down_sync(0xffffffff, sum, d));
        __shared__ float warp_sums[8];
        if (lane == 0) warp_sums[warp] = sum;
        __syncthreads();
        if (t < (N + 255) / 256) change[row * ((N + 255) / 256) + t] = add_rn(warp_sums[2*t], warp_sums[2*t+1]);
        return;
    }

    const int tile = blockIdx.x % tiles, part = blockIdx.x / tiles % 4;
    const int batch4 = (blockIdx.x / (4 * tiles)) * 8 + t % 8;
    const int col = tile * 32 + t / 8;
    if (col >= N) return;
    const int base = (part * tiles + tile) * 256 * 32 + col % 32;
    const int4 flags = reinterpret_cast<const int4*>(nonfinite)[batch4];
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    if (flags.x | flags.y | flags.z | flags.w) {
        // A zero weight multiplied by infinity or NaN must still participate.
        for (int k = part * 256; k < (part + 1) * 256 && k < N; ++k)
            accumulate(sum, amplitudes(amplitude, k * 16 + batch4), matrix[k * N + col]);
    } else {
        #pragma unroll
        for (int slot = 0; slot < prefix; ++slot) {
            const int2 edge = edges[base + slot * 32];
            accumulate(sum, amplitudes(amplitude, edge.x * 16 + batch4), __int_as_float(edge.y));
        }
        const int count = lengths[part * tiles * 32 + col];
        for (int slot = prefix; slot < count; ++slot) {
            const int2 edge = edges[base + slot * 32];
            accumulate(sum, amplitudes(amplitude, edge.x * 16 + batch4), __int_as_float(edge.y));
        }
    }
    float* dst = field + (part * 64 + batch4 * 4) * N + col;
    dst[0] = sum.x;
    dst[N] = sum.y;
    dst[2*N] = sum.z;
    dst[3*N] = sum.w;
}
