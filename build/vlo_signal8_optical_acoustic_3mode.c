#include <stdint.h>

static const int32_t COS8_Q12[8] = {4096, 2896, 0, -2896, -4096, -2896, 0, 2896};
static const int32_t SIN8_Q12[8] = {0, 2896, 4096, 2896, 0, -2896, -4096, -2896};
static const int32_t OMEGA[3] = {1, 3, 5};
static const int32_t PHI0[3] = {2, 5, 1};
static const int32_t AMP[3] = {4096, 2048, 1024};

void vlo_signal8_eval(int32_t t, int32_t frame_gauge, int32_t *out_re, int32_t *out_im) {
    int64_t re_acc = 0;
    int64_t im_acc = 0;
    for (int k = 0; k < 3; ++k) {
        int32_t ph = (PHI0[k] + OMEGA[k] * t + frame_gauge) & 7;
        re_acc += ((int64_t)AMP[k] * (int64_t)COS8_Q12[ph]) >> 12;
        im_acc += ((int64_t)AMP[k] * (int64_t)SIN8_Q12[ph]) >> 12;
    }
    *out_re = (int32_t)re_acc;
    *out_im = (int32_t)im_acc;
}
