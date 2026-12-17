// Four K partitions retain increasing source-row order in each column.
constexpr int tiles = (N + 31) / 32;
constexpr int field_tiles = (N + FIELD_COLUMNS - 1) / FIELD_COLUMNS;
constexpr int prefix = 60;
#ifdef ALIGN_SPARSE_COLUMNS
constexpr bool align_columns = true;
#else
constexpr bool align_columns = false;
#endif
// Real weights omit both signs of zero. Negative zero marks a hole with no FMA.
constexpr unsigned skipped_weight = 0x80000000U;
#ifdef USE_BORDER_PREFIX
constexpr int border_packets = 8;
static_assert(N < 1023, "The border row must be outside the amplitude texture");
#else
constexpr int border_packets = 0;
#endif

// One 128-bit packet holds three 10-bit absolute row indices and three FP32 weights.
constexpr int edges_per_packet = 3;
constexpr int packets_per_column = PACKETS_PER_COLUMN;
constexpr int capacity = packets_per_column * edges_per_packet;
static_assert(capacity >= prefix, "Packets must hold the unrolled prefix");
static_assert(N <= 1024 && prefix % edges_per_packet == 0, "Invalid edge packet dimensions");

__device__ __forceinline__ int packet_offset(int part, int col, int packet) {
    return ((part * tiles + col / 32) * packets_per_column + packet) * 32 + col % 32;
}

extern "C" __global__ void pack_columns(const float* matrix, uint4* packets, int* lengths) {
    constexpr int rows_per_thread = PACK_COLUMNS;
    constexpr int segments = 256 / rows_per_thread;
    const int part = blockIdx.y, lane_col = threadIdx.x % PACK_COLUMNS;
    const int segment = threadIdx.x / PACK_COLUMNS, col = blockIdx.x * PACK_COLUMNS + lane_col;
    __shared__ int offsets[segments + 1][PACK_COLUMNS];
    __shared__ unsigned weights[256][PACK_COLUMNS];
    __shared__ unsigned char rows[256][PACK_COLUMNS];

    // Adjacent threads read adjacent columns. Keep each weight's original FP32 bits.
    unsigned bits[rows_per_thread], mask = 0;
    #pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
        const int k = part * 256 + segment * rows_per_thread + i;
        bits[i] = k < N && col < N ? __float_as_uint(matrix[k * N + col]) : 0U;
        mask |= static_cast<unsigned>((bits[i] & 0x7fffffffU) != 0) << i;
    }
    offsets[segment][lane_col] = __popc(mask);
    __syncthreads();
    if (segment == 0) {
        int total = 0;
        #pragma unroll
        for (int s = 0; s < segments; ++s) {
            const int count = offsets[s][lane_col];
            offsets[s][lane_col] = total;
            total += count;
        }
        offsets[segments][lane_col] = total;
    }
    __syncthreads();

    const int count = offsets[segments][lane_col];
    int anchor = lane_col, slots = count, shift = 0;
    bool align = false;
    if (align_columns) {
        // Pick the longest column in each group of four, breaking ties by column.
        int code = count * PACK_COLUMNS + PACK_COLUMNS - 1 - lane_col;
        int shortest = count;
        #pragma unroll
        for (int d = 1; d < 4; d *= 2) {
            code = max(code, __shfl_xor_sync(0xffffffff, code, d, 4));
            shortest = min(shortest, __shfl_xor_sync(0xffffffff, shortest, d, 4));
        }
        const int longest = code / PACK_COLUMNS;
        align = shortest > 0 && longest < 256;
        // Do not spill a short column solely because its neighbor is long.
        align = align && longest + int(count < prefix && longest >= prefix) <= capacity;
        if (align) {
            slots = longest;
            anchor = PACK_COLUMNS - 1 - code % PACK_COLUMNS;
            // Nondecreasing shifts insert holes while preserving each column's K order.
            #pragma unroll
            for (int b = 0; b < segments; ++b)
                if (b <= segment) shift = max(shift, offsets[b][anchor] - offsets[b][lane_col]);
            shift = min(shift, slots - count);
        }
        #pragma unroll
        for (int i = 0; i < rows_per_thread; ++i)
            weights[segment * rows_per_thread + i][lane_col] = 0;
        __syncthreads();
    }
    // Preserve one original row-zero FMA after the last real term for short columns.
    // Repeating that FMA cannot change its result, including the sign of zero.
    const int limit = slots + int(align && count < prefix && slots >= prefix);
    // Negative length skips the tail and joins the exceptional projection path.
    if (segment == 0) lengths[part * tiles * 32 + col] = limit > capacity ? -1 : limit;
    int slot = offsets[segment][lane_col] + shift;
    #pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
        if (mask & (1U << i)) {
            rows[slot][lane_col] = segment * rows_per_thread + i;
            weights[slot][lane_col] = bits[i];
            ++slot;
        }
    }
    __syncthreads();
    const int end = (min(capacity, max(limit, prefix)) + edges_per_packet - 1) / edges_per_packet;
    for (int packet = segment; packet < end; packet += segments) {
        unsigned indices = 0, values[edges_per_packet];
        #pragma unroll
        for (int i = 0; i < edges_per_packet; ++i) {
            const int pos = packet * edges_per_packet + i;
            unsigned row = 0, value = 0;
            if (pos < slots) {
                value = weights[pos][lane_col];
                row = part * 256 + rows[pos][align && !value ? anchor : lane_col];
                if (align && !value) value = skipped_weight;
            } else if (align && pos != slots) {
                value = skipped_weight;
            }
            // Positive zero from the texture border times negative zero preserves either zero sign.
            if (packet < border_packets && value == skipped_weight) row = 1023;
            indices |= row << (10 * i);
            values[i] = value;
        }
        packets[packet_offset(part, col, packet)] = make_uint4(indices, values[0], values[1], values[2]);
    }
}

// The shared reduction source also supplies add_rn and mul_rn.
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

__device__ __forceinline__ void accumulate_packet(float4& sum, cudaTextureObject_t amplitude,
                                                  int batch4, uint4 packet, int used, bool border_holes = false) {
    const unsigned weights[] = {packet.y, packet.z, packet.w};
    #pragma unroll
    for (int i = 0; i < edges_per_packet; ++i) {
        if (i < used && (border_holes || !align_columns || weights[i] != skipped_weight)) {
            const unsigned row = (packet.x >> (10 * i)) & 1023u;
            accumulate(sum, amplitudes(amplitude, row * 16 + batch4), __uint_as_float(weights[i]));
        }
    }
}

// Nonfinite groups require zero products. Finite overflow columns omit both
// signs of zero just like the original sparse loop, preserving signed underflow.
__device__ __noinline__ float4 replay_projection(cudaTextureObject_t amplitude, const float* matrix,
                                               int part, int batch4, int col, int nonfinite) {
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 32
    for (int k = part * 256; k < (part + 1) * 256 && k < N; ++k) {
        const float w = matrix[k * N + col];
        if (capacity >= 256 || nonfinite || (__float_as_uint(w) & 0x7fffffffU))
            accumulate(sum, amplitudes(amplitude, k * 16 + batch4), w);
    }
    return sum;
}

template<bool use_masks>
__device__ __forceinline__ void score_row(int row, const float* symmetric, const int* counts,
                                          const int* flips, const float* stable, float* change,
                                          const unsigned* flip_words, const unsigned* positive_words,
                                          float* warp_sums) {
    const int t = threadIdx.x;
    const int warp = t / 32, lane = t % 32;
    float sum = 0.f;
    // Only the first eight warps score a row; all threads reach the block barrier.
    const bool scoring_warp = FIELD_COLUMNS == 32 || warp < 8;
    if (use_masks && scoring_warp) {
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
            const unsigned flipped = __shfl_sync(0xffffffff, flips_word, warp * 4 + g);
            const unsigned signs = __shfl_sync(0xffffffff, signs_word, warp * 4 + g);
            const unsigned bit = 1U << lane;
            const float spin = (flipped & bit) ? 0.f : (signs & bit) ? 1.f : -1.f;
            if (col < N) sum = fma_rn(delta[g], spin, sum);
        }
    } else if (scoring_warp) {
        const int count = counts[row];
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
    if (lane == 0 && scoring_warp) warp_sums[warp] = sum;
    __syncthreads();
    if (t < (N + 255) / 256) change[row * ((N + 255) / 256) + t] = add_rn(warp_sums[2*t], warp_sums[2*t+1]);
}

__device__ __forceinline__ void project_field_tile(
    cudaTextureObject_t amplitude, const uint4* __restrict__ packets, const int* lengths,
    float* __restrict__ field, const float* matrix, const int* nonfinite) {
    const int t = threadIdx.x;
    // Group both trajectory halves and all four partitions of each complete aligned tile.
    constexpr bool group_by_tile = align_columns && N % FIELD_COLUMNS == 0;
    const int tile = group_by_tile ? blockIdx.x / 8 : blockIdx.x % field_tiles;
    const int part = group_by_tile ? blockIdx.x / 2 % 4 : blockIdx.x / field_tiles % 4;
    const int half_batch = group_by_tile ? blockIdx.x % 2 : blockIdx.x / (4 * field_tiles);
    const int batch4 = half_batch * 8 + t % 8;
    const int col = tile * FIELD_COLUMNS + t / 8;
    if (col >= N) return;
    const int4 flags = reinterpret_cast<const int4*>(nonfinite)[batch4];
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int packet = 0; packet < prefix / edges_per_packet; ++packet) {
        accumulate_packet(sum, amplitude, batch4, packets[packet_offset(part, col, packet)],
                          edges_per_packet, packet < border_packets);
    }
    const int count = lengths[part * tiles * 32 + col];
    for (int slot = prefix; slot < count; slot += edges_per_packet) {
        const int packet = slot / edges_per_packet;
        accumulate_packet(sum, amplitude, batch4, packets[packet_offset(part, col, packet)], count - slot);
    }
    const int invalid = flags.x | flags.y | flags.z | flags.w;
    if (invalid | (count < 0))
        sum = replay_projection(amplitude, matrix, part, batch4, col, invalid);
    float* dst = field + (part * 64 + batch4 * 4) * N + col;
    dst[0] = sum.x;
    dst[N] = sum.y;
    dst[2*N] = sum.z;
    dst[3*N] = sum.w;
}

template<bool use_masks, bool score_only>
__global__ void project_and_score(
    cudaTextureObject_t amplitude, const uint4* __restrict__ packets, const int* lengths,
    float* __restrict__ field, const float* symmetric, const int* counts, const int* flips,
    const float* stable, float* change, const float* matrix, const int* nonfinite,
    const unsigned* flip_words, const unsigned* positive_words) {
    if (score_only || blockIdx.x >= field_tiles * 8) {
        const int row = score_only ? blockIdx.x : blockIdx.x - field_tiles * 8;
        __shared__ float warp_sums[8];
        score_row<use_masks>(row, symmetric, counts, flips, stable, change,
                             flip_words, positive_words, warp_sums);
        return;
    }

    project_field_tile(amplitude, packets, lengths, field, matrix, nonfinite);
}

// NVRTC enables FTZ. Keep each FP32 update operation and comparison explicit.
