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
__device__ __forceinline__ float sub_rn(float a, float b) {
    float result;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ float minimum_with_nan(float a, float b) {
    float result;
    asm("min.NaN.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

__device__ __forceinline__ bool less_than(float a, float b) {
    int result;
    asm("{.reg .pred p; setp.lt.f32 p, %1, %2; selp.s32 %0, 1, 0, p;}"
        : "=r"(result) : "f"(a), "f"(b));
    return result != 0;
}

struct RowScore {
    float interaction;
    bool improved;
};

__device__ __forceinline__ RowScore apply_score_change(
    float4 parts, int row, bool publish, const float* previous_best, float* next_best,
    const float* previous_q, float* next_q) {
    constexpr int batch = 64;
    const float best = previous_best[row], previous = previous_q[row];
    const float total = add_rn(add_rn(parts.x, parts.z), add_rn(parts.y, parts.w));
    const float delta = sub_rn(mul_rn(4.f, total), previous_q[batch + row]);
    const float interaction = add_rn(previous, delta);
    const float energy = mul_rn(-.5f, interaction);
    if (publish) {
        next_q[row] = interaction;
        next_q[batch + row] = sub_rn(sub_rn(interaction, previous), delta);
        next_best[row] = minimum_with_nan(energy, best);
    }
    return {interaction, less_than(energy, best)};
}

__device__ __forceinline__ float4 score_parts(const float* sums) {
    return make_float4(add_rn(sums[0], sums[1]), add_rn(sums[2], sums[3]),
                       add_rn(sums[4], sums[5]), add_rn(sums[6], sums[7]));
}

__device__ __forceinline__ float row_target(float interaction, float feedback, float base) {
    float per_spin;
    asm("div.full.f32 %0, %1, %2;" : "=f"(per_spin) : "f"(interaction), "f"(float(N)));
    return add_rn(base, mul_rn(feedback, per_spin));
}

extern "C" __global__ void project_with_feedback(
    cudaTextureObject_t amplitude, const uint4* packets, const int* lengths, float* field,
    const float* matrix, const int* nonfinite, const float* symmetric, float* change,
    const unsigned* flips, const unsigned* signs, const float* old_best, float* next_best,
    const float* old_q, float* next_q, float2* feedback_rows, float feedback, float base) {
    if (blockIdx.x < field_tiles * 8) {
        project_field_tile(amplitude, packets, lengths, field, matrix, nonfinite);
        return;
    }
    const int row = blockIdx.x - field_tiles * 8;
    __shared__ float sums[8];
    score_row<true>(row, symmetric, nullptr, nullptr, nullptr, change, flips, signs, sums);
    if (threadIdx.x == 0) {
        const RowScore score = apply_score_change(score_parts(sums), row, true, old_best, next_best, old_q, next_q);
        feedback_rows[row] = make_float2(row_target(score.interaction, feedback, base),
                                         score.improved ? 1.f : 0.f);
    }
}

// The final tick scores its input spins without another amplitude update.
extern "C" __global__ void finish_ahc_score(
    const float* symmetric, float* change, const unsigned* flip_words, const unsigned* positive_words,
    const float* spins, float* best_spins, const float* previous_best, float* next_best,
    const float* previous_q, float* next_q, signed char* result_spins) {
    const int row = blockIdx.x, t = threadIdx.x;
    __shared__ float warp_sums[8];
    score_row<true>(row, symmetric, nullptr, nullptr, nullptr, change, flip_words, positive_words, warp_sums);
    const RowScore score = apply_score_change(score_parts(warp_sums), row, t == 0,
                                              previous_best, next_best, previous_q, next_q);
    for (int col = t; col < N; col += blockDim.x) {
        const int index = row * N + col;
        const float spin = score.improved ? spins[index] : best_spins[index];
        if (score.improved) best_spins[index] = spin;
        result_spins[index] = static_cast<signed char>(spin);
    }
}

extern "C" __global__ void initialize_ahc(const float* initial, float* state, float* errors,
                                           float* best_spins, float* best_energy) {
    constexpr int batch = 64, size = batch * N;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        const float x = initial[i];
        state[i] = x;
        state[size + i] = less_than(0.f, x) ? 1.f : -1.f;
        errors[i] = 1.f;
        best_spins[i] = 0.f;
    }
    if (i < batch) best_energy[i] = 1e20f;
}

extern "C" __global__ void prepare_initial_columns(const float* draws, float* state, float* errors,
                                                   float* best, float* best_energy, float* columns,
                                                   int* nonfinite) {
    constexpr int batch = 64, tile_rows = 8;
    const int t = threadIdx.x, block = blockIdx.x;
    if (block >= tiles * (batch / tile_rows)) {
        const int row = block - tiles * (batch / tile_rows);
        bool invalid = false;
        for (int col = t; col < N; col += blockDim.x)
            invalid |= (__float_as_uint(draws[row * N + col]) & 0x7fffffffU) >= 0x7f800000U;
        const int any = __syncthreads_or(invalid);
        if (!t) nonfinite[row] = any;
        return;
    }
    const int col_base = (block / (batch / tile_rows)) * 32;
    const int row_base = (block % (batch / tile_rows)) * tile_rows;
    const int row = row_base + t / 32, col = col_base + t % 32;
    float x = 0.f;
    if (col < N) {
        const int i = row * N + col;
        x = draws[i];
        state[i] = x;
        state[batch * N + i] = less_than(0.f, x) ? 1.f : -1.f;
        errors[i] = 1.f;
        best[i] = 0.f;
    }
    if (!col_base && t < tile_rows) best_energy[row_base + t] = 1e20f;
    __shared__ float tile[tile_rows][33];
    tile[t / 32][t % 32] = x;
    __syncthreads();
    const int dest_col = col_base + t / tile_rows;
    if (dest_col < N) columns[dest_col * batch + row_base + t % tile_rows] = tile[t % tile_rows][t / tile_rows];
}

__device__ __forceinline__ float4 initial_signs(float4 x) {
    return make_float4(less_than(0.f, x.x) ? 1.f : -1.f, less_than(0.f, x.y) ? 1.f : -1.f,
                       less_than(0.f, x.z) ? 1.f : -1.f, less_than(0.f, x.w) ? 1.f : -1.f);
}

__device__ __forceinline__ void initial_packet(float4& ax, float4& sx, uint4 packet, int used,
                                                cudaTextureObject_t tex, int batch4) {
    const unsigned weights[] = {packet.y, packet.z, packet.w};
    #pragma unroll
    for (int i = 0; i < edges_per_packet; ++i) {
        if (i < used) {
            const int k = (packet.x >> (10 * i)) & 1023;
            const float4 x = amplitudes(tex, k * 16 + batch4);
            const float w = __uint_as_float(weights[i]);
            accumulate(ax, x, w);
            accumulate(sx, initial_signs(x), w);
        }
    }
}

__device__ __forceinline__ bool initial_needs_dense(float v) {
    const unsigned mag = __float_as_uint(v) & 0x7fffffffU;
    return !mag || mag >= 0x7f800000U;
}

extern "C" __global__ void project_initial_fields(cudaTextureObject_t tex, const uint4* packets,
                                                  const int* lengths, const float* matrix,
                                                  float* field, const int* nonfinite) {
    const int tile = blockIdx.x % field_tiles, part = blockIdx.x / field_tiles % 4;
    const int batch4 = blockIdx.x / (field_tiles * 4) * 8 + threadIdx.x % 8;
    const int col = tile * FIELD_COLUMNS + threadIdx.x / 8;
    if (col >= N) return;
    const int count = lengths[part * tiles * 32 + col];
    float4 ax = {}, sx = {};
    if (count > 0) {
        #pragma unroll
        for (int packet = 0; packet < prefix / edges_per_packet; ++packet)
            initial_packet(ax, sx, packets[packet_offset(part, col, packet)], edges_per_packet, tex, batch4);
        for (int slot = prefix; slot < count; slot += edges_per_packet)
            initial_packet(ax, sx, packets[packet_offset(part, col, slot / edges_per_packet)], count - slot, tex, batch4);
    }
    const int4 flags = reinterpret_cast<const int4*>(nonfinite)[batch4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        float xsum = reinterpret_cast<float*>(&ax)[u], ssum = reinterpret_cast<float*>(&sx)[u];
        // A missing zero product can affect the sign of zero or propagate a nonfinite draw.
        // A finite spin is exactly +/-1. Exact cancellation of its FP32 weights gives +0.
        const unsigned spin_magnitude = __float_as_uint(ssum) & 0x7fffffffU;
        if (!spin_magnitude) ssum = 0.f;
        if (reinterpret_cast<const int*>(&flags)[u] ||
            (count && (initial_needs_dense(xsum) || spin_magnitude >= 0x7f800000U))) {
            xsum = 0.f;
            ssum = 0.f;
            for (int k = part * 256; k < (part + 1) * 256 && k < N; ++k) {
                const float4 xs = amplitudes(tex, k * 16 + batch4);
                const float x = reinterpret_cast<const float*>(&xs)[u], w = matrix[k * N + col];
                xsum = fma_rn(x, w, xsum);
                ssum = fma_rn(less_than(0.f, x) ? 1.f : -1.f, w, ssum);
            }
            if ((part + 1) * 256 > N) {
                xsum = fma_rn(0.f, 0.f, xsum);
                ssum = fma_rn(0.f, 0.f, ssum);
            }
        }
        float* dest = field + (part * 128 + 4 * batch4 + u) * N + col;
        dest[0] = xsum;
        dest[64 * N] = ssum;
    }
}

template<bool use_spin_words, bool publish_spins, bool prepared = false>
__global__ void advance_ahc(
    float* state, const float* field, float* errors, float* best_spins,
    const float* previous_best, float* next_best, const float* previous_q, float* next_q,
    const float* change, float* stable, unsigned* flip_words, unsigned* positive_words,
    float* columns, int* nonfinite, float dt, float rate, float mu, float negative_beta,
    float feedback, float target_base, float gain, const float2* feedback_rows,
    unsigned long long* pending_best) {
    constexpr int batch = 64, stride = batch * N;
    constexpr int words_per_warp = prepared ? 2 : 1;
    constexpr int warp_rows = 8 / words_per_warp, width = 32 * words_per_warp;
    static_assert(!prepared || tiles % 2 == 0, "The paired update needs complete word pairs");
    const int first_word = blockIdx.x / (batch / warp_rows) * words_per_warp;
    const int row_base = blockIdx.x % (batch / warp_rows) * warp_rows;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = row_base + warp;
    float target;
    bool improved;
    if (prepared) {
        const float2 entry = feedback_rows[row];
        target = entry.x;
        improved = entry.y != 0.f;
    } else {
        const float4 parts = reinterpret_cast<const float4*>(change)[row];
        const RowScore score = apply_score_change(parts, row, first_word == 0 && lane == 0,
                                                  previous_best, next_best, previous_q, next_q);
        target = row_target(score.interaction, feedback, target_base);
        improved = score.improved;
    }
    // Each prepared warp advances two adjacent words with the same row feedback.
    float amplitudes[words_per_warp], next_errors[words_per_warp];
    unsigned old_words[words_per_warp];
    #pragma unroll
    for (int i = 0; i < words_per_warp; ++i) {
        const int word = first_word + i, col = word * 32 + lane;
        const int index = row * N + col;
        const float x = col < N ? state[index] : 0.f;
        const float error = col < N ? errors[index] : 0.f;
        float parts[4];
        #pragma unroll
        for (int part = 0; part < 4; ++part)
            parts[part] = col < N ? field[part * stride + index] : 0.f;
        const float projection = add_rn(add_rn(parts[0], parts[2]), add_rn(parts[1], parts[3]));
        const float pump = sub_rn(rate, mul_rn(mu, mul_rn(x, x)));
        const float amplitude = add_rn(add_rn(x, mul_rn(dt, mul_rn(x, pump))),
                                       mul_rn(gain, mul_rn(projection, error)));
        const float deviation = sub_rn(mul_rn(amplitude, amplitude), target);
        const float adjusted = add_rn(error, mul_rn(dt, mul_rn(mul_rn(negative_beta, deviation), error)));
        amplitudes[i] = amplitude;
        next_errors[i] = minimum_with_nan(adjusted, 32.f);
        if (use_spin_words) old_words[i] = positive_words[row * tiles + word];
    }
    __shared__ float transpose[warp_rows][width + 1];
    unsigned new_words[words_per_warp], flip_masks[words_per_warp];
    bool nonfinite_lane = false;
    #pragma unroll
    for (int i = 0; i < words_per_warp; ++i) {
        const int word = first_word + i, col = word * 32 + lane, index = row * N + col;
        const float a = amplitudes[i];
        bool positive = false, changed = false;
        if (col < N) {
            const float spin = use_spin_words
                ? ((old_words[i] & (1u << lane)) ? 1.f : -1.f) : state[stride + index];
            const unsigned long long saved = prepared && publish_spins ? pending_best[row * tiles + word] : 0;
            if (!prepared || publish_spins) {
                if (improved) best_spins[index] = spin;
                else if (saved >> 32) best_spins[index] = (unsigned(saved) & (1u << lane)) ? 1.f : -1.f;
            }
            state[index] = a;
            errors[index] = next_errors[i];
            positive = less_than(0.f, a);
            const float sign = positive ? 1.f : -1.f;
            changed = __float_as_uint(sign) != __float_as_uint(spin);
            if (publish_spins) {
                state[stride + index] = sign;
                stable[index] = changed ? 0.f : sign;
            }
            nonfinite_lane |= (__float_as_uint(a) & 0x7f800000u) == 0x7f800000u;
        }
        new_words[i] = __ballot_sync(0xffffffffu, positive);
        if (!prepared) flip_masks[i] = __ballot_sync(0xffffffffu, changed);
        transpose[warp][32 * i + lane] = a;
    }
    const bool invalid = __any_sync(0xffffffffu, nonfinite_lane);
    if (lane < words_per_warp) {
        const int offset = row * tiles + first_word + lane;
        const unsigned signs = new_words[lane];
        if (prepared) {
            const unsigned old = old_words[lane];
            const unsigned valid = first_word + lane == tiles - 1 && N % 32
                ? (1u << (N % 32)) - 1u : ~0u;
            flip_words[offset] = (old ^ signs) & valid;
            if (publish_spins) pending_best[offset] = 0;
            else if (improved) pending_best[offset] = (1ULL << 32) | old;
        } else {
            flip_words[offset] = flip_masks[lane];
        }
        positive_words[offset] = signs;
        if (lane == 0 && invalid) atomicOr(nonfinite + row, 1);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < words_per_warp; ++i) {
        const int index = threadIdx.x + i * warp_rows * 32;
        const int col = index / warp_rows, out_col = first_word * 32 + col;
        const int out_row = index % warp_rows;
        if (out_col < N) columns[out_col * batch + row_base + out_row] = transpose[out_row][col];
    }
}
