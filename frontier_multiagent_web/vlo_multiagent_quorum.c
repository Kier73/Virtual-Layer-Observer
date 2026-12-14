#include <stdint.h>

/* Standalone Zero-Float C11 Byzantine Multi-Agent Quorum & Sheaf H^1 Arbiter.
 *
 * Performs 2-of-3 integer digest quorum identification across (schema_digest, etag_hash)
 * and exact integer Cech H^1 triangle holonomy auditing for N targets.
 *
 * Quorum status codes:
 *   2 = UNANIMOUS_3_OF_3 (byzantine_agent = -1)
 *   1 = QUORUM_2_OF_3_BYZANTINE_DETECTED (byzantine_agent in {0, 1, 2})
 *   0 = SPLIT_NO_QUORUM (byzantine_agent = -2)
 */
int32_t vlo_byzantine_quorum_arbiter(
    int32_t n_targets,
    const uint64_t *schema_a0,
    const uint64_t *schema_a1,
    const uint64_t *schema_a2,
    const uint64_t *etag_a0,
    const uint64_t *etag_a1,
    const uint64_t *etag_a2,
    uint64_t *out_quorum_schema,
    uint64_t *out_quorum_etag,
    int32_t *out_byzantine_agent,
    int32_t *out_quorum_status,
    int64_t *out_triangle_defect,
    int64_t *out_total_defect,
    int64_t *out_total_h1_energy
) {
    int32_t frustrated = 0;
    int64_t total_def = 0;
    int64_t total_energy = 0;

    for (int32_t i = 0; i < n_targets; ++i) {
        int64_t d01 = ((schema_a0[i] != schema_a1[i]) ? 500000LL : 0LL)
                    + ((etag_a0[i] != etag_a1[i]) ? 500000LL : 0LL);
        int64_t d12 = ((schema_a1[i] != schema_a2[i]) ? 500000LL : 0LL)
                    + ((etag_a1[i] != etag_a2[i]) ? 500000LL : 0LL);
        int64_t d02 = ((schema_a0[i] != schema_a2[i]) ? 500000LL : 0LL)
                    + ((etag_a0[i] != etag_a2[i]) ? 500000LL : 0LL);

        int32_t m01 = (d01 == 0LL) ? 1 : 0;
        int32_t m12 = (d12 == 0LL) ? 1 : 0;
        int32_t m02 = (d02 == 0LL) ? 1 : 0;

        if (m01 && m12 && m02) {
            out_quorum_schema[i] = schema_a0[i];
            out_quorum_etag[i] = etag_a0[i];
            out_byzantine_agent[i] = -1;
            out_quorum_status[i] = 2;
        } else if (m12 && !m01) {
            out_quorum_schema[i] = schema_a1[i];
            out_quorum_etag[i] = etag_a1[i];
            out_byzantine_agent[i] = 0;
            out_quorum_status[i] = 1;
        } else if (m02 && !m01) {
            out_quorum_schema[i] = schema_a0[i];
            out_quorum_etag[i] = etag_a0[i];
            out_byzantine_agent[i] = 1;
            out_quorum_status[i] = 1;
        } else if (m01 && !m12) {
            out_quorum_schema[i] = schema_a0[i];
            out_quorum_etag[i] = etag_a0[i];
            out_byzantine_agent[i] = 2;
            out_quorum_status[i] = 1;
        } else {
            out_quorum_schema[i] = 0ULL;
            out_quorum_etag[i] = 0ULL;
            out_byzantine_agent[i] = -2;
            out_quorum_status[i] = 0;
        }

        int64_t imb = d01 + d12 - d02;
        if (imb < 0LL) {
            imb = -imb;
        }
        int64_t disc_sum = d01 + d12 + d02;
        int64_t defect = (imb > 0LL) ? imb : disc_sum;

        if (defect != 0LL) {
            frustrated += 1;
        }
        out_triangle_defect[i] = defect;
        total_def += defect;
        total_energy += disc_sum;
    }

    *out_total_defect = total_def;
    *out_total_h1_energy = total_energy;
    return frustrated;
}
