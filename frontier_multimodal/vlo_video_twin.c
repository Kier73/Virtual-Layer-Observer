#include <stdint.h>

static const int32_t COS8_Q12[8] = {4096, 2896, 0, -2896, -4096, -2896, 0, 2896};
static const int32_t SIN8_Q12[8] = {0, 2896, 4096, 2896, 0, -2896, -4096, -2896};

static const int32_t KX = 1;
static const int32_t KY = 2;
static const int32_t OMEGA_PRE = 1;
static const int32_t OMEGA_POST = 3;
static const int32_t PHI0_PRE = 0;
static const int32_t PHI0_POST = 0;
static const int32_t SHIFT_T = 25;

void vlo_video_synth_stream(int32_t num_frames, int32_t height, int32_t width, uint8_t *out_rgb) {
    int32_t idx = 0;
    for (int32_t t = 0; t < num_frames; ++t) {
        int32_t omega = (t < SHIFT_T) ? OMEGA_PRE : OMEGA_POST;
        int32_t phi0  = (t < SHIFT_T) ? PHI0_PRE  : PHI0_POST;
        int32_t wt    = (omega * t + phi0) & 7;
        for (int32_t y = 0; y < height; ++y) {
            int32_t y_term = (KY * y + wt) & 7;
            for (int32_t x = 0; x < width; ++x) {
                int32_t ph = (KX * x + y_term) & 7;
                out_rgb[idx]     = (uint8_t)(64 + ((COS8_Q12[ph] + 4096) >> 6));
                out_rgb[idx + 1] = (uint8_t)(64 + ((SIN8_Q12[ph] + 4096) >> 6));
                out_rgb[idx + 2] = (uint8_t)(64 + ((COS8_Q12[(ph + 2) & 7] + 4096) >> 6));
                idx += 3;
            }
        }
    }
}
