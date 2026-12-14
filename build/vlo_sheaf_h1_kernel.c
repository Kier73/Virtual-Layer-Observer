#include <stdint.h>

/* Strictly integer Cech H^1 triangle holonomy auditor (zero floats).
 * Returns count of frustrated triangles where |d_uv + d_vw - d_uw| > 0 or (d_uv + d_vw + d_uw) > 0.
 */
int32_t vlo_sheaf_count_frustrated(
    int32_t n_triangles,
    const int64_t *d_uv,
    const int64_t *d_vw,
    const int64_t *d_uw,
    int64_t *out_total_defect
) {
    int32_t frustrated = 0;
    int64_t total_def = 0;
    for (int32_t i = 0; i < n_triangles; ++i) {
        int64_t imb = d_uv[i] + d_vw[i] - d_uw[i];
        if (imb < 0) imb = -imb;
        int64_t sum = d_uv[i] + d_vw[i] + d_uw[i];
        int64_t def = (imb > 0) ? imb : sum;
        if (def != 0) {
            frustrated += 1;
        }
        total_def += def;
    }
    *out_total_defect = total_def;
    return frustrated;
}
