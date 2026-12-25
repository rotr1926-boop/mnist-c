#include "rng.h"

#include <math.h>

/* PCG32 (pcg32_random_r) with a 64-bit LCG state and XSH-RR output. */
static uint32_t pcg32_next(Rng *rng)
{
    uint64_t oldstate = rng->state;
    rng->state = oldstate * 6364136223846793005ULL + (rng->inc | 1ULL);
    uint32_t xorshifted = (uint32_t)(((oldstate >> 18u) ^ oldstate) >> 27u);
    uint32_t rot = (uint32_t)(oldstate >> 59u);
    return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
}

static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

void rng_seed(Rng *rng, uint64_t seed, uint64_t stream)
{
    uint64_t s = seed;
    rng->state = 0;
    rng->inc = (splitmix64(&s) << 1u) | 1u;
    rng->state = rng->state + splitmix64(&s);
    (void)pcg32_next(rng); /* advance once so the seed is fully mixed */
    rng->inc = (stream << 1u) | 1u;
    rng->state = rng->state + splitmix64(&s);
    (void)pcg32_next(rng);
}

uint32_t rng_u32(Rng *rng)
{
    return pcg32_next(rng);
}

float rng_float(Rng *rng)
{
    /* 24 random bits mapped to [0,1). */
    return (float)(rng_u32(rng) >> 8) * (1.0f / 16777216.0f);
}

float rng_normal(Rng *rng)
{
    float u1 = rng_float(rng);
    float u2 = rng_float(rng);
    if (u1 < 1e-7f) {
        u1 = 1e-7f;
    }
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
}

uint32_t rng_bounded(Rng *rng, uint32_t bound)
{
    /* Unbiased rejection sampling. */
    if (bound <= 1) {
        return 0;
    }
    uint32_t threshold = (uint32_t)(-(int32_t)bound) % bound;
    for (;;) {
        uint32_t r = rng_u32(rng);
        if (r >= threshold) {
            return r % bound;
        }
    }
}
