/* Loader for MNIST IDX files (big-endian headers, ubyte payloads). */
#ifndef MNISTC_IDX_H
#define MNISTC_IDX_H

#include <stddef.h>
#include <stdint.h>

#define IDX_MAGIC_IMAGES 0x00000803u /* 2051: ubyte, 3 dimensions */
#define IDX_MAGIC_LABELS 0x00000801u /* 2049: ubyte, 1 dimension */

typedef struct {
    uint32_t count;
    uint32_t rows;
    uint32_t cols;
    uint8_t *data;    /* count * rows * cols bytes */
    size_t data_size; /* == count * rows * cols */
} IdxImages;

typedef struct {
    uint32_t count;
    uint8_t *data;    /* count bytes */
    size_t data_size; /* == count */
} IdxLabels;

/* Parse a complete IDX image buffer. On failure returns 0 and fills err. */
int idx_parse_images(const uint8_t *buf, size_t len, IdxImages *out,
                     char *err, size_t errsz);
int idx_parse_labels(const uint8_t *buf, size_t len, IdxLabels *out,
                     char *err, size_t errsz);

/* Load from disk. On failure returns 0, fills err, and leaves *out zeroed. */
int idx_load_images(const char *path, IdxImages *out, char *err, size_t errsz);
int idx_load_labels(const char *path, IdxLabels *out, char *err, size_t errsz);

void idx_free_images(IdxImages *img);
void idx_free_labels(IdxLabels *lab);

#endif
