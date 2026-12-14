#include <stdint.h>

static const int32_t COS8_Q12[8] = {4096, 2896, 0, -2896, -4096, -2896, 0, 2896};
static const int32_t SIN8_Q12[8] = {0, 2896, 4096, 2896, 0, -2896, -4096, -2896};

static const int32_t SEG0_OMEGA[2] = {1, 2};
static const int32_t SEG0_PHI0[2]  = {0, 1};
static const int32_t SEG0_AMP[2]   = {6144, 4096};

static const int32_t SEG1_OMEGA[2] = {1, 5};
static const int32_t SEG1_PHI0[2]  = {0, 1};
static const int32_t SEG1_AMP[2]   = {6144, 4096};

static const int32_t SEG2_OMEGA[2] = {1, 3};
static const int32_t SEG2_PHI0[2]  = {0, 1};
static const int32_t SEG2_AMP[2]   = {6144, 4096};

static const int32_t HOP1_T = 1025;
static const int32_t HOP2_T = 2561;

void vlo_rf_sdr_synth_iq(int32_t t, int32_t frame_gauge, int16_t *out_i, int16_t *out_q) {
    const int32_t *omega = (t < HOP1_T) ? SEG0_OMEGA : ((t < HOP2_T) ? SEG1_OMEGA : SEG2_OMEGA);
    const int32_t *phi0  = (t < HOP1_T) ? SEG0_PHI0  : ((t < HOP2_T) ? SEG1_PHI0  : SEG2_PHI0);
    const int32_t *amp   = (t < HOP1_T) ? SEG0_AMP   : ((t < HOP2_T) ? SEG1_AMP   : SEG2_AMP);

    int64_t re_acc = 0;
    int64_t im_acc = 0;
    for (int k = 0; k < 2; ++k) {
        int32_t ph = (phi0[k] + omega[k] * t + frame_gauge) & 7;
        re_acc += ((int64_t)amp[k] * (int64_t)COS8_Q12[ph]) >> 12;
        im_acc += ((int64_t)amp[k] * (int64_t)SIN8_Q12[ph]) >> 12;
    }
    if (re_acc > 32767) re_acc = 32767;
    if (re_acc < -32768) re_acc = -32768;
    if (im_acc > 32767) im_acc = 32767;
    if (im_acc < -32768) im_acc = -32768;
    *out_i = (int16_t)re_acc;
    *out_q = (int16_t)im_acc;
}

void vlo_rf_sdr_synth_iq16_bytes(int32_t n_samples, uint8_t *out_bytes) {
    for (int32_t t = 0; t < n_samples; ++t) {
        int16_t iv = 0;
        int16_t qv = 0;
        vlo_rf_sdr_synth_iq(t, 0, &iv, &qv);
        uint16_t ui = (uint16_t)iv;
        uint16_t uq = (uint16_t)qv;
        int32_t off = t * 4;
        out_bytes[off]     = (uint8_t)(ui & 0xFFU);
        out_bytes[off + 1] = (uint8_t)((ui >> 8) & 0xFFU);
        out_bytes[off + 2] = (uint8_t)(uq & 0xFFU);
        out_bytes[off + 3] = (uint8_t)((uq >> 8) & 0xFFU);
    }
}
