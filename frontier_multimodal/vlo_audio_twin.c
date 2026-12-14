#include <stdint.h>

static const int32_t COS8_Q12[8] = {4096, 2896, 0, -2896, -4096, -2896, 0, 2896};
static const int32_t PRE_OMEGA[3] = {1, 2, 3};
static const int32_t PRE_PHI0[3]  = {0, 1, 0};
static const int32_t PRE_AMP[3]   = {8192, 4096, 4096};
static const int32_t POST_OMEGA[3] = {1, 2, 4};
static const int32_t POST_PHI0[3]  = {0, 1, 0};
static const int32_t POST_AMP[3]   = {8192, 4096, 4096};
static const int32_t SHIFT_T = 129;

int16_t vlo_audio_synth_sample(int32_t t) {
    const int32_t *omega = (t < SHIFT_T) ? PRE_OMEGA : POST_OMEGA;
    const int32_t *phi0  = (t < SHIFT_T) ? PRE_PHI0  : POST_PHI0;
    const int32_t *amp   = (t < SHIFT_T) ? PRE_AMP   : POST_AMP;
    int64_t acc = 0;
    for (int k = 0; k < 3; ++k) {
        int32_t ph = (phi0[k] + omega[k] * t) & 7;
        acc += ((int64_t)amp[k] * (int64_t)COS8_Q12[ph]) >> 12;
    }
    if (acc > 32767) acc = 32767;
    if (acc < -32768) acc = -32768;
    return (int16_t)acc;
}

void vlo_audio_synth_pcm_bytes(int32_t n_samples, uint8_t *out_bytes) {
    for (int32_t t = 0; t < n_samples; ++t) {
        int16_t s = vlo_audio_synth_sample(t);
        uint16_t u = (uint16_t)s;
        out_bytes[2 * t]     = (uint8_t)(u & 0xFFU);
        out_bytes[2 * t + 1] = (uint8_t)((u >> 8) & 0xFFU);
    }
}
