#include <stdint.h>

/* Strictly integer cross-shard offset & tier routing verifier (Day-0 SAVCE Zero-Float).
 * Returns 0 iff every entry's shard_id, byte bounds, and tensor length are valid.
 */
int32_t vlo_route_and_verify_shards(
    int32_t n_entries,
    const uint32_t *shard_ids,
    const uint8_t *tier_codes,
    const uint64_t *abs_starts,
    const uint64_t *abs_ends,
    const uint64_t *tensor_bytes,
    int32_t n_shards,
    const uint64_t *shard_total_bytes,
    int32_t *out_tier1_count,
    int32_t *out_tier0_count
) {
    int32_t violations = 0;
    int32_t t1 = 0;
    int32_t t0 = 0;
    for (int32_t i = 0; i < n_entries; ++i) {
        uint32_t sid = shard_ids[i];
        uint64_t s0 = abs_starts[i];
        uint64_t s1 = abs_ends[i];
        uint64_t tlen = tensor_bytes[i];
        if ((int32_t)sid >= n_shards) {
            violations += 1;
            continue;
        }
        if (s0 > s1 || s1 >= shard_total_bytes[sid]) {
            violations += 1;
        }
        uint64_t span = (s1 - s0) + 1ULL;
        if (span > tlen) {
            violations += 1;
        }
        if (tier_codes[i] == 1U) {
            t1 += 1;
        } else if (tier_codes[i] == 0U) {
            t0 += 1;
        } else {
            violations += 1;
        }
    }
    *out_tier1_count = t1;
    *out_tier0_count = t0;
    return violations;
}

/* Strictly integer BF16 bit-unpack to signed fixed-point Q8 + deterministic probe dot-product.
 * Must match Python _bf16_u16_to_q8_int with 0 LSB drift.
 */
int64_t vlo_bf16_q8_dot_checksum(const uint16_t *words, int32_t n_words) {
    int64_t acc = 0;
    for (int32_t i = 0; i < n_words; ++i) {
        uint16_t w = words[i];
        uint32_t sign = (uint32_t)((w >> 15) & 1U);
        uint32_t exp = (uint32_t)((w >> 7) & 0xFFU);
        uint32_t frac = (uint32_t)(w & 0x7FU);
        int64_t qv = 0;
        if (exp != 0U && exp != 255U) {
            int64_t mant = (int64_t)(128U + frac);
            int32_t shift = (int32_t)exp - 126;
            int64_t val = 0;
            if (shift >= 0) {
                int32_t s = shift > 16 ? 16 : shift;
                val = mant << s;
            } else {
                int32_t ns = -shift;
                int32_t s = ns > 24 ? 24 : ns;
                val = mant >> s;
            }
            qv = sign ? -val : val;
        }
        int64_t probe_w = (int64_t)((i % 7) - 3);
        acc += qv * probe_w;
    }
    return acc;
}
