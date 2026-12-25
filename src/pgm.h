/* Strict 28x28 PGM (P5 binary / P2 ASCII, maxval 255) loader. */
#ifndef MNISTC_PGM_H
#define MNISTC_PGM_H

#include <stddef.h>
#include <stdint.h>

#define PGM_SIDE 28
#define PGM_PIXELS (PGM_SIDE * PGM_SIDE)

typedef struct {
    uint8_t pixels[PGM_PIXELS]; /* row-major grayscale, 0..255 */
} PgmImage;

/* Returns 1 on success. On failure returns 0 and writes a message to err. */
int pgm_load(const char *path, PgmImage *out, char *err, size_t errsz);
/* Parse from memory (used by tests). */
int pgm_parse(const uint8_t *buf, size_t len, PgmImage *out,
              char *err, size_t errsz);

#endif
