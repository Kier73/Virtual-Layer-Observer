#include <stdint.h>

#define VLO_Q_STATES 6
#define VLO_N_EVENTS 6
#define VLO_FNV_OFFSET_BASIS UINT64_C(14695981039346656037)
#define VLO_FNV_PRIME UINT64_C(1099511628211)

static const int32_t VLO_Q_TRANS[VLO_Q_STATES][VLO_N_EVENTS] = {
    {1, 0, 0, 0, 0, 0},
    {1, 2, 1, 1, 1, 0},
    {2, 2, 3, 2, 2, 1},
    {3, 3, 3, 4, 3, 1},
    {4, 4, 3, 4, 5, 1},
    {5, 5, 3, 5, 5, 1}
};

static const int32_t VLO_Q_OUT[VLO_Q_STATES] = { 0, 1, 2, 3, 4, 5 };

static uint64_t vlo_fnv1a_mix(uint64_t acc, uint64_t val) {
    return (acc ^ val) * VLO_FNV_PRIME;
}

int32_t vlo_webapi_fsm_step(int32_t q_state, int32_t event_id) {
    if (q_state < 0 || q_state >= VLO_Q_STATES) {
        return -1;
    }
    if (event_id < 0 || event_id >= VLO_N_EVENTS) {
        return -1;
    }
    return VLO_Q_TRANS[q_state][event_id];
}

int32_t vlo_webapi_fsm_output(int32_t q_state) {
    if (q_state < 0 || q_state >= VLO_Q_STATES) {
        return -1;
    }
    return VLO_Q_OUT[q_state];
}

int32_t vlo_webapi_fsm_run_trace(
    int32_t start_state,
    const int32_t *events,
    int32_t n_events,
    int32_t *out_final_output
) {
    int32_t cur = start_state;
    if (cur < 0 || cur >= VLO_Q_STATES) {
        if (out_final_output) {
            *out_final_output = -1;
        }
        return -1;
    }
    for (int32_t i = 0; i < n_events; ++i) {
        cur = vlo_webapi_fsm_step(cur, events[i]);
        if (cur < 0) {
            if (out_final_output) {
                *out_final_output = -1;
            }
            return -1;
        }
    }
    if (out_final_output) {
        *out_final_output = VLO_Q_OUT[cur];
    }
    return cur;
}

uint64_t vlo_webapi_schema_fingerprint_u64(
    int32_t field_count,
    int32_t unique_key_count,
    int32_t max_depth,
    int32_t byte_size,
    const int32_t *type_hist_7,
    const uint64_t *key_hashes,
    int32_t n_key_hashes
) {
    uint64_t h = VLO_FNV_OFFSET_BASIS;
    h = vlo_fnv1a_mix(h, (uint64_t)(uint32_t)field_count);
    h = vlo_fnv1a_mix(h, (uint64_t)(uint32_t)unique_key_count);
    h = vlo_fnv1a_mix(h, (uint64_t)(uint32_t)max_depth);
    h = vlo_fnv1a_mix(h, (uint64_t)(uint32_t)byte_size);
    for (int32_t i = 0; i < 7; ++i) {
        h = vlo_fnv1a_mix(h, (uint64_t)(uint32_t)type_hist_7[i]);
    }
    for (int32_t i = 0; i < n_key_hashes; ++i) {
        h = vlo_fnv1a_mix(h, key_hashes[i]);
    }
    return h;
}

int32_t vlo_webapi_verify_h1_triangle(
    int64_t d_uv,
    int64_t d_vw,
    int64_t d_uw,
    int64_t *out_defect
) {
    int64_t imb = d_uv + d_vw - d_uw;
    if (imb < 0) {
        imb = -imb;
    }
    int64_t sum = d_uv + d_vw + d_uw;
    int64_t def = (imb > 0) ? imb : sum;
    if (out_defect) {
        *out_defect = def;
    }
    return (def != 0) ? 1 : 0;
}
