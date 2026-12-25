#include "idx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t read_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void set_err(char *err, size_t errsz, const char *msg)
{
    if (err != NULL && errsz > 0) {
        snprintf(err, errsz, "%s", msg);
    }
}

static uint8_t *read_whole_file(const char *path, size_t *out_len,
                                char *err, size_t errsz)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "cannot open '%s'", path);
        }
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        set_err(err, errsz, "cannot seek file");
        fclose(f);
        return NULL;
    }
    long end = ftell(f);
    if (end < 0) {
        set_err(err, errsz, "cannot determine file size");
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        set_err(err, errsz, "cannot seek file");
        fclose(f);
        return NULL;
    }
    size_t len = (size_t)end;
    uint8_t *buf = malloc(len > 0 ? len : 1);
    if (buf == NULL) {
        set_err(err, errsz, "out of memory");
        fclose(f);
        return NULL;
    }
    if (len > 0 && fread(buf, 1, len, f) != len) {
        set_err(err, errsz, "short read");
        free(buf);
        fclose(f);
        return NULL;
    }
    if (fclose(f) != 0) {
        set_err(err, errsz, "close failed");
        free(buf);
        return NULL;
    }
    *out_len = len;
    return buf;
}

int idx_parse_images(const uint8_t *buf, size_t len, IdxImages *out,
                     char *err, size_t errsz)
{
    memset(out, 0, sizeof(*out));
    if (buf == NULL) {
        set_err(err, errsz, "null image buffer");
        return 0;
    }
    if (len < 16) {
        set_err(err, errsz, "truncated IDX image header");
        return 0;
    }
    uint32_t magic = read_be32(buf);
    if (magic != IDX_MAGIC_IMAGES) {
        set_err(err, errsz, "bad IDX image magic (expected 0x00000803)");
        return 0;
    }
    uint32_t count = read_be32(buf + 4);
    uint32_t rows = read_be32(buf + 8);
    uint32_t cols = read_be32(buf + 12);
    if (count == 0 || rows == 0 || cols == 0) {
        set_err(err, errsz, "invalid zero dimension in IDX images");
        return 0;
    }
    if (rows > 65536u || cols > 65536u) {
        set_err(err, errsz, "unreasonable IDX image dimensions");
        return 0;
    }
    uint64_t per_image = (uint64_t)rows * (uint64_t)cols;
    uint64_t payload = (uint64_t)count * per_image;
    if (payload > (uint64_t)(SIZE_MAX - 16u)) {
        set_err(err, errsz, "IDX image payload too large");
        return 0;
    }
    if (len - 16u != (size_t)payload) {
        set_err(err, errsz, "IDX image payload size mismatch");
        return 0;
    }
    uint8_t *data = malloc((size_t)payload);
    if (data == NULL) {
        set_err(err, errsz, "out of memory");
        return 0;
    }
    memcpy(data, buf + 16, (size_t)payload);
    out->count = count;
    out->rows = rows;
    out->cols = cols;
    out->data = data;
    out->data_size = (size_t)payload;
    return 1;
}

int idx_parse_labels(const uint8_t *buf, size_t len, IdxLabels *out,
                     char *err, size_t errsz)
{
    memset(out, 0, sizeof(*out));
    if (buf == NULL) {
        set_err(err, errsz, "null label buffer");
        return 0;
    }
    if (len < 8) {
        set_err(err, errsz, "truncated IDX label header");
        return 0;
    }
    uint32_t magic = read_be32(buf);
    if (magic != IDX_MAGIC_LABELS) {
        set_err(err, errsz, "bad IDX label magic (expected 0x00000801)");
        return 0;
    }
    uint32_t count = read_be32(buf + 4);
    if (count == 0) {
        set_err(err, errsz, "invalid zero count in IDX labels");
        return 0;
    }
    if (len - 8u != (size_t)count) {
        set_err(err, errsz, "IDX label payload size mismatch");
        return 0;
    }
    uint8_t *data = malloc(count);
    if (data == NULL) {
        set_err(err, errsz, "out of memory");
        return 0;
    }
    memcpy(data, buf + 8, count);
    out->count = count;
    out->data = data;
    out->data_size = count;
    return 1;
}

static int load_file(const char *path, uint8_t **buf, size_t *len,
                     char *err, size_t errsz)
{
    if (path == NULL || path[0] == '\0') {
        set_err(err, errsz, "empty file path");
        return 0;
    }
    *buf = read_whole_file(path, len, err, errsz);
    return *buf != NULL;
}

int idx_load_images(const char *path, IdxImages *out, char *err, size_t errsz)
{
    memset(out, 0, sizeof(*out));
    uint8_t *buf = NULL;
    size_t len = 0;
    if (!load_file(path, &buf, &len, err, errsz)) {
        return 0;
    }
    int ok = idx_parse_images(buf, len, out, err, errsz);
    free(buf);
    if (!ok && err != NULL && errsz > 0) {
        /* Prefix the failing path to make CLI errors actionable. */
        char detail[192];
        snprintf(detail, sizeof(detail), "%s", err);
        snprintf(err, errsz, "%s: %s", path, detail);
    }
    return ok;
}

int idx_load_labels(const char *path, IdxLabels *out, char *err, size_t errsz)
{
    memset(out, 0, sizeof(*out));
    uint8_t *buf = NULL;
    size_t len = 0;
    if (!load_file(path, &buf, &len, err, errsz)) {
        return 0;
    }
    int ok = idx_parse_labels(buf, len, out, err, errsz);
    free(buf);
    if (!ok && err != NULL && errsz > 0) {
        char detail[192];
        snprintf(detail, sizeof(detail), "%s", err);
        snprintf(err, errsz, "%s: %s", path, detail);
    }
    return ok;
}

void idx_free_images(IdxImages *img)
{
    if (img != NULL) {
        free(img->data);
        memset(img, 0, sizeof(*img));
    }
}

void idx_free_labels(IdxLabels *lab)
{
    if (lab != NULL) {
        free(lab->data);
        memset(lab, 0, sizeof(*lab));
    }
}
