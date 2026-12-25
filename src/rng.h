/* Deterministic pseudo-random number generator (PCG32) for mnist-c. */
#ifndef MNISTC_RNG_H
#define MNISTC_RNG_H

#include <stdint.h>

typedef struct {
    uint64_t state;
    uint64_t inc;
} Rng;

/* Seed the generator. `stream` selects an independent subsequence. */
void rng_seed(Rng *rng, uint64_t seed, uint64_t stream);
uint32_t rng_u32(Rng *rng);
/* Uniform float in [0, 1). */
float rng_float(Rng *rng);
/* Standard normal via Box-Muller (two uniforms per sample, no state cache). */
float rng_normal(Rng *rng);
/* Uniform integer in [0, bound). */
uint32_t rng_bounded(Rng *rng, uint32_t bound);

#endif
