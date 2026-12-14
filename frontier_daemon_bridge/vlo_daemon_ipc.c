/* Zero-Float C11 IPC Packet & ETag-Drift Verifier for VLO <-> GTN v2.2 Daemon.
 * Day-0 SAVCE Zero-Float Purity: strictly integer arithmetic (FP_COMPUTE_COUNT = 0).
 */

#include <stdint.h>
#include <stddef.h>

#define VLO_IPC_MAGIC 0x564C4F44U /* "VLOD" */
#define GTNS_MAGIC_U32 0x534E5447U /* "GTNS" */
#define GTNS_VLO_HDR_BYTES 36ULL
#define GTNS_VLO_ENTRY_BYTES 25ULL

uint64_t vlo_ipc_fnv1a64(const uint8_t *data, uint64_t len) {
    uint64_t h = 14695981039346656037ULL;
    if (data == NULL) {
        return h;
    }
    for (uint64_t i = 0; i < len; ++i) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int32_t vlo_ipc_verify_packet_frame(
    uint32_t magic,
    uint32_t seq_id,
    uint32_t payload_len,
    uint64_t expected_checksum,
    const uint8_t *payload
) {
    if (magic != VLO_IPC_MAGIC) {
        return -1;
    }
    if (seq_id == 0U) {
        return -2;
    }
    if (payload == NULL && payload_len > 0U) {
        return -3;
    }
    uint64_t actual = vlo_ipc_fnv1a64(payload, (uint64_t)payload_len);
    if (actual != expected_checksum) {
        return -4;
    }
    return 0;
}

int32_t vlo_ipc_detect_etag_drift(
    const uint8_t *cached_etag,
    uint32_t cached_len,
    const uint8_t *live_etag,
    uint32_t live_len,
    int32_t http_status_code,
    int32_t *out_h1_frustrated,
    int64_t *out_discrepancy_ppm
) {
    int32_t drift = 0;

    if (http_status_code == 412) {
        drift = 1;
    } else if (cached_etag == NULL || live_etag == NULL) {
        drift = 1;
    } else if (cached_len == 0U || cached_len != live_len) {
        drift = 1;
    } else {
        uint32_t diff = 0U;
        for (uint32_t i = 0U; i < cached_len; ++i) {
            diff |= (uint32_t)(cached_etag[i] ^ live_etag[i]);
        }
        if (diff != 0U) {
            drift = 1;
        }
    }

    if (out_h1_frustrated != NULL) {
        *out_h1_frustrated = drift ? 1 : 0;
    }
    if (out_discrepancy_ppm != NULL) {
        *out_discrepancy_ppm = drift ? 1000000LL : 0LL;
    }
    return drift;
}

static uint16_t read_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static uint64_t read_le64(const uint8_t *p) {
    uint64_t lo = (uint64_t)read_le32(p);
    uint64_t hi = (uint64_t)read_le32(p + 4);
    return lo | (hi << 32);
}

int32_t vlo_ipc_verify_gtns_header(
    const uint8_t *seed_buf,
    uint64_t seed_len,
    uint16_t *out_ver_major,
    uint16_t *out_ver_minor,
    uint64_t *out_remote_bytes,
    uint32_t *out_entry_count,
    uint64_t *out_checksum64
) {
    if (seed_buf == NULL || seed_len < GTNS_VLO_HDR_BYTES) {
        return -1;
    }
    uint32_t magic = read_le32(seed_buf);
    if (magic != GTNS_MAGIC_U32) {
        return -2;
    }
    uint16_t ver_maj = read_le16(seed_buf + 4);
    uint16_t ver_min = read_le16(seed_buf + 6);
    uint64_t remote_bytes = read_le64(seed_buf + 8);
    uint32_t entry_count = read_le32(seed_buf + 16);

    uint64_t expected_len = GTNS_VLO_HDR_BYTES + (uint64_t)entry_count * GTNS_VLO_ENTRY_BYTES;
    if (expected_len != seed_len) {
        return -3;
    }

    uint64_t csum = vlo_ipc_fnv1a64(seed_buf, seed_len);
    if (out_ver_major != NULL) {
        *out_ver_major = ver_maj;
    }
    if (out_ver_minor != NULL) {
        *out_ver_minor = ver_min;
    }
    if (out_remote_bytes != NULL) {
        *out_remote_bytes = remote_bytes;
    }
    if (out_entry_count != NULL) {
        *out_entry_count = entry_count;
    }
    if (out_checksum64 != NULL) {
        *out_checksum64 = csum;
    }
    if (ver_maj != 2U || ver_min != 2U) {
        return -4;
    }
    return 0;
}
