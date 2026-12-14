#include <stdint.h>

/* Auto-transpiled from opaque_target.wasm by VLO Binary WASM Lifter.
 * Strictly zero-float C11 integer arithmetic (uint32_t wraparound semantics).
 */
uint32_t vlo_wasm_step(uint32_t x) {
    return (uint32_t)((uint32_t)((uint32_t)((uint32_t)(x * UINT32_C(1103515245)) + UINT32_C(12345)) ^ (uint32_t)(x >> (UINT32_C(3) & UINT32_C(31)))) & UINT32_C(65535));
}

void vlo_wasm_step_batch(int32_t n, const uint32_t *in_x, uint32_t *out_y) {
    for (int32_t i = 0; i < n; ++i) {
        out_y[i] = vlo_wasm_step(in_x[i]);
    }
}
