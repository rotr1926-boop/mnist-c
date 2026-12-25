/* Unit tests for mnist-c: IDX, PGM, preprocessing, CNN math, model I/O. */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cnn.h"
#include "idx.h"
#include "pgm.h"
#include "preprocess.h"
#include "rng.h"

static int g_checks = 0;
static int g_failed = 0;
static int g_test_failed = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        g_checks++;                                                            \
        if (!(cond)) {                                                         \
            g_test_failed = 1;                                                 \
            fprintf(stderr, "    FAIL %s:%d: %s\n", __FILE__, __LINE__,        \
                    #cond);                                                    \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        double va_ = (double)(a);                                              \
        double vb_ = (double)(b);                                              \
        g_checks++;                                                            \
        if (!(fabs(va_ - vb_) <= (double)(tol))) {                             \
            g_test_failed = 1;                                                 \
            fprintf(stderr, "    FAIL %s:%d: %s = %g vs %s = %g (tol %g)\n",   \
                    __FILE__, __LINE__, #a, va_, #b, vb_, (double)(tol));      \
        }                                                                      \
    } while (0)

/* ------------------------------------------------------------------ */
/* Helpers                                                            */
/* ------------------------------------------------------------------ */

static void put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static uint8_t *make_idx_images(const uint8_t *pixels, uint32_t count,
                                uint32_t rows, uint32_t cols, size_t *len_out)
{
    size_t len = 16 + (size_t)count * (size_t)rows * (size_t)cols;
    uint8_t *buf = malloc(len);
    put_be32(buf, IDX_MAGIC_IMAGES);
    put_be32(buf + 4, count);
    put_be32(buf + 8, rows);
    put_be32(buf + 12, cols);
    if (pixels != NULL) {
        memcpy(buf + 16, pixels, (size_t)count * (size_t)rows * (size_t)cols);
    }
    *len_out = len;
    return buf;
}

static uint8_t *make_idx_labels(const uint8_t *labels, uint32_t count,
                                size_t *len_out)
{
    size_t len = 8 + (size_t)count;
    uint8_t *buf = malloc(len);
    put_be32(buf, IDX_MAGIC_LABELS);
    put_be32(buf + 4, count);
    memcpy(buf + 8, labels, (size_t)count);
    *len_out = len;
    return buf;
}

/* Write data to a fresh temporary file; returns malloc'd path. */
static char *write_tmp_file(const uint8_t *data, size_t len)
{
    char tmpl[] = "/tmp/mnistc_test_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        return NULL;
    }
    FILE *f = fdopen(fd, "wb");
    if (f == NULL) {
        close(fd);
        unlink(tmpl);
        return NULL;
    }
    if (len > 0 && fwrite(data, 1, len, f) != len) {
        fclose(f);
        unlink(tmpl);
        return NULL;
    }
    if (fclose(f) != 0) {
        unlink(tmpl);
        return NULL;
    }
    char *path = malloc(strlen(tmpl) + 1);
    if (path != NULL) {
        strcpy(path, tmpl);
    }
    return path;
}

static uint8_t *read_file_all(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long end = ftell(f);
    if (end < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    uint8_t *buf = malloc((size_t)end + 1);
    if (buf == NULL) {
        fclose(f);
        return NULL;
    }
    if (end > 0 && fread(buf, 1, (size_t)end, f) != (size_t)end) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)end;
    return buf;
}

static void put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static float rand_unit(Rng *rng)
{
    return 2.0f * rng_float(rng) - 1.0f;
}

/* Relative L1 error between analytic and numerical gradients. */
static double grad_rel_error(const float *ana, const float *num, size_t n)
{
    double abs_diff = 0.0, abs_ref = 0.0;
    for (size_t i = 0; i < n; i++) {
        abs_diff += fabs((double)ana[i] - (double)num[i]);
        abs_ref += fabs((double)num[i]);
    }
    return abs_diff / (abs_ref + 1e-6);
}

static int count_diff(float *dst_floats, size_t n)
{
    int c = 0;
    for (size_t i = 0; i < n; i++) {
        if (dst_floats[i] != 0.0f) {
            c++;
        }
    }
    return c;
}

/* ------------------------------------------------------------------ */
/* RNG                                                                */
/* ------------------------------------------------------------------ */

static void test_rng(void)
{
    Rng a, b, c;
    rng_seed(&a, 1234, 99);
    rng_seed(&b, 1234, 99);
    rng_seed(&c, 1235, 99);
    int same = 1, diff = 0;
    for (int i = 0; i < 20000; i++) {
        uint32_t va = rng_u32(&a);
        uint32_t vb = rng_u32(&b);
        uint32_t vc = rng_u32(&c);
        if (va != vb) {
            same = 0;
        }
        if (va != vc) {
            diff = 1;
        }
    }
    CHECK(same);
    CHECK(diff);
    Rng n;
    rng_seed(&n, 7, 1);
    double sum = 0.0, sum2 = 0.0;
    int range_ok = 1;
    for (int i = 0; i < 20000; i++) {
        float u = rng_float(&n);
        if (!(u >= 0.0f && u < 1.0f)) {
            range_ok = 0;
        }
        float z = rng_normal(&n);
        sum += z;
        sum2 += (double)z * (double)z;
    }
    CHECK(range_ok);
    double mean = sum / 20000.0;
    double var = sum2 / 20000.0 - mean * mean;
    CHECK_NEAR(mean, 0.0, 0.05);
    CHECK_NEAR(var, 1.0, 0.06);
    int seen[7] = {0};
    int bounded_ok = 1;
    for (int i = 0; i < 500; i++) {
        uint32_t v = rng_bounded(&n, 7);
        if (v >= 7) {
            bounded_ok = 0;
        } else {
            seen[v]++;
        }
    }
    CHECK(bounded_ok);
    for (int i = 0; i < 7; i++) {
        CHECK(seen[i] > 0);
    }
    CHECK(rng_bounded(&n, 1) == 0);
}

/* ------------------------------------------------------------------ */
/* IDX                                                                */
/* ------------------------------------------------------------------ */

static void test_idx_valid(void)
{
    uint8_t pixels[2 * 3 * 4];
    for (int i = 0; i < 24; i++) {
        pixels[i] = (uint8_t)(i * 7 + 1);
    }
    size_t len = 0;
    uint8_t *buf = make_idx_images(pixels, 2, 3, 4, &len);
    IdxImages img;
    char err[256];
    CHECK(idx_parse_images(buf, len, &img, err, sizeof(err)));
    CHECK(img.count == 2 && img.rows == 3 && img.cols == 4);
    CHECK(img.data_size == 24);
    CHECK(memcmp(img.data, pixels, 24) == 0);
    idx_free_images(&img);
    free(buf);

    uint8_t labels[5] = {0, 1, 7, 9, 4};
    size_t llen = 0;
    uint8_t *lbuf = make_idx_labels(labels, 5, &llen);
    IdxLabels lab;
    CHECK(idx_parse_labels(lbuf, llen, &lab, err, sizeof(err)));
    CHECK(lab.count == 5 && lab.data_size == 5);
    CHECK(memcmp(lab.data, labels, 5) == 0);
    idx_free_labels(&lab);

    /* File-based loading of a small 28x28 dataset. */
    size_t px_count = 2u * 28u * 28u;
    uint8_t *px = malloc(px_count);
    for (size_t i = 0; i < px_count; i++) {
        px[i] = (uint8_t)(i % 256u);
    }
    uint8_t *fimg = make_idx_images(px, 2, 28, 28, &len);
    char *ipath = write_tmp_file(fimg, len);
    char *lpath = write_tmp_file(lbuf, llen);
    CHECK(ipath != NULL && lpath != NULL);
    if (ipath != NULL) {
        IdxImages fi;
        CHECK(idx_load_images(ipath, &fi, err, sizeof(err)));
        CHECK(fi.count == 2 && fi.rows == 28 && fi.cols == 28);
        CHECK(memcmp(fi.data, px, px_count) == 0);
        idx_free_images(&fi);
        unlink(ipath);
        free(ipath);
    }
    if (lpath != NULL) {
        IdxLabels fl;
        CHECK(idx_load_labels(lpath, &fl, err, sizeof(err)));
        CHECK(fl.count == 5 && fl.data[2] == 7);
        idx_free_labels(&fl);
        unlink(lpath);
        free(lpath);
    }
    free(fimg);
    free(lbuf);
    free(px);
}

static void test_idx_malformed(void)
{
    uint8_t pixels[24] = {0};
    size_t len = 0;
    uint8_t *buf = make_idx_images(pixels, 2, 3, 4, &len);
    IdxImages img;
    IdxLabels lab;
    char err[256];
    uint8_t *bad;

    CHECK(!idx_parse_images(buf, 15, &img, err, sizeof(err)));
    CHECK(img.data == NULL);
    bad = malloc(len);
    memcpy(bad, buf, len);
    bad[3] = 0x04;
    CHECK(!idx_parse_images(bad, len, &img, err, sizeof(err)));
    free(bad);

    uint8_t labels[2] = {1, 2};
    size_t llen = 0;
    uint8_t *lbuf = make_idx_labels(labels, 2, &llen);
    CHECK(!idx_parse_images(lbuf, llen, &img, err, sizeof(err)));
    CHECK(!idx_parse_labels(buf, len, &lab, err, sizeof(err)));
    CHECK(!idx_parse_labels(lbuf, 7, &lab, err, sizeof(err)));
    CHECK(!idx_parse_images(buf, len - 1, &img, err, sizeof(err)));

    bad = malloc(len + 1);
    memcpy(bad, buf, len);
    bad[len] = 0;
    CHECK(!idx_parse_images(bad, len + 1, &img, err, sizeof(err)));
    free(bad);
    CHECK(!idx_parse_labels(lbuf, llen - 1, &lab, err, sizeof(err)));
    bad = malloc(llen + 1);
    memcpy(bad, lbuf, llen);
    bad[llen] = 0;
    CHECK(!idx_parse_labels(bad, llen + 1, &lab, err, sizeof(err)));
    free(bad);

    /* Zero dimensions / counts. */
    bad = malloc(16);
    put_be32(bad, IDX_MAGIC_IMAGES);
    put_be32(bad + 4, 0);
    put_be32(bad + 8, 3);
    put_be32(bad + 12, 4);
    CHECK(!idx_parse_images(bad, 16, &img, err, sizeof(err)));
    put_be32(bad + 4, 1);
    put_be32(bad + 8, 0);
    CHECK(!idx_parse_images(bad, 16, &img, err, sizeof(err)));
    free(bad);
    bad = malloc(8);
    put_be32(bad, IDX_MAGIC_LABELS);
    put_be32(bad + 4, 0);
    CHECK(!idx_parse_labels(bad, 8, &lab, err, sizeof(err)));
    free(bad);

    /* Huge dimensions must not overflow size_t. */
    bad = malloc(16);
    put_be32(bad, IDX_MAGIC_IMAGES);
    put_be32(bad + 4, 0xFFFFFFFFu);
    put_be32(bad + 8, 0xFFFFFFFFu);
    put_be32(bad + 12, 0xFFFFFFFFu);
    CHECK(!idx_parse_images(bad, 16, &img, err, sizeof(err)));
    free(bad);

    CHECK(!idx_parse_images(NULL, 16, &img, err, sizeof(err)));
    CHECK(!idx_parse_labels(NULL, 8, &lab, err, sizeof(err)));

    CHECK(!idx_load_images("/nonexistent/does-not-exist", &img, err, sizeof(err)));
    char *trunc = write_tmp_file(buf, len - 3);
    CHECK(trunc != NULL);
    if (trunc != NULL) {
        CHECK(!idx_load_images(trunc, &img, err, sizeof(err)));
        CHECK(img.data == NULL);
        CHECK(err[0] != '\0');
        unlink(trunc);
        free(trunc);
    }
    char *empty = write_tmp_file(NULL, 0);
    CHECK(empty != NULL);
    if (empty != NULL) {
        CHECK(!idx_load_images(empty, &img, err, sizeof(err)));
        CHECK(!idx_load_labels(empty, &lab, err, sizeof(err)));
        unlink(empty);
        free(empty);
    }
    free(buf);
    free(lbuf);
}

/* ------------------------------------------------------------------ */
/* PGM                                                                */
/* ------------------------------------------------------------------ */

static void test_pgm(void)
{
    PgmImage img;
    char err[256];
    uint8_t pixels[PGM_PIXELS];
    for (int i = 0; i < PGM_PIXELS; i++) {
        pixels[i] = (uint8_t)((i * 13 + 5) % 256);
    }

    /* P5 with comments. */
    const char *hdr = "P5\n# a comment\n28 28\n255\n";
    size_t hlen = strlen(hdr);
    uint8_t *p5 = malloc(hlen + PGM_PIXELS);
    memcpy(p5, hdr, hlen);
    memcpy(p5 + hlen, pixels, PGM_PIXELS);
    CHECK(pgm_parse(p5, hlen + PGM_PIXELS, &img, err, sizeof(err)));
    CHECK(memcmp(img.pixels, pixels, PGM_PIXELS) == 0);
    /* Truncated raster. */
    CHECK(!pgm_parse(p5, hlen + PGM_PIXELS - 1, &img, err, sizeof(err)));
    /* Trailing byte. */
    uint8_t *extra = malloc(hlen + PGM_PIXELS + 1);
    memcpy(extra, p5, hlen + PGM_PIXELS);
    extra[hlen + PGM_PIXELS] = 0;
    CHECK(!pgm_parse(extra, hlen + PGM_PIXELS + 1, &img, err, sizeof(err)));
    free(extra);
    /* Wrong size. */
    const char *bad_hdr = "P5\n27 28\n255\n";
    size_t bhl = strlen(bad_hdr);
    uint8_t *badp = malloc(bhl + PGM_PIXELS);
    memcpy(badp, bad_hdr, bhl);
    memcpy(badp + bhl, pixels, PGM_PIXELS);
    CHECK(!pgm_parse(badp, bhl + PGM_PIXELS, &img, err, sizeof(err)));
    free(badp);
    /* Wrong maxval. */
    const char *mv_hdr = "P5\n28 28\n100\n";
    size_t mhl = strlen(mv_hdr);
    uint8_t *mvp = malloc(mhl + PGM_PIXELS);
    memcpy(mvp, mv_hdr, mhl);
    memcpy(mvp + mhl, pixels, PGM_PIXELS);
    CHECK(!pgm_parse(mvp, mhl + PGM_PIXELS, &img, err, sizeof(err)));
    free(mvp);
    /* Unsupported magic and missing bytes. */
    uint8_t *p6 = malloc(hlen + PGM_PIXELS);
    memcpy(p6, p5, hlen + PGM_PIXELS);
    p6[1] = '6';
    CHECK(!pgm_parse(p6, hlen + PGM_PIXELS, &img, err, sizeof(err)));
    free(p6);
    CHECK(!pgm_parse(NULL, 0, &img, err, sizeof(err)));

    /* P2 ASCII with comments and odd whitespace. */
    char *p2 = malloc(4096 + PGM_PIXELS * 4);
    size_t pos = 0;
    pos += (size_t)snprintf(p2 + pos, 4096 + PGM_PIXELS * 4 - pos,
                            "P2\n# ascii\n28 28\n255\n");
    for (int i = 0; i < PGM_PIXELS; i++) {
        pos += (size_t)snprintf(p2 + pos, 4096 + PGM_PIXELS * 4 - pos,
                                "%u%c", (unsigned)pixels[i],
                                (i % 17 == 16) ? '\n' : ' ');
    }
    CHECK(pgm_parse((const uint8_t *)p2, pos, &img, err, sizeof(err)));
    CHECK(memcmp(img.pixels, pixels, PGM_PIXELS) == 0);
    /* P2 out-of-range value. */
    char *p2bad = malloc(strlen(p2) + 16);
    strcpy(p2bad, p2);
    {
        /* Corrupt the first pixel token after the header. */
        char *first = strstr(p2bad, "255\n") + 4;
        first[0] = '9';
        first[1] = '9';
        first[2] = '9';
    }
    CHECK(!pgm_parse((const uint8_t *)p2bad, strlen(p2bad), &img, err,
                     sizeof(err)));
    free(p2bad);
    free(p2);

    /* File-based load. */
    char *path = write_tmp_file(p5, hlen + PGM_PIXELS);
    CHECK(path != NULL);
    if (path != NULL) {
        CHECK(pgm_load(path, &img, err, sizeof(err)));
        CHECK(memcmp(img.pixels, pixels, PGM_PIXELS) == 0);
        unlink(path);
        free(path);
    }
    CHECK(!pgm_load("/nonexistent/does-not-exist.pgm", &img, err, sizeof(err)));
    free(p5);
}

/* ------------------------------------------------------------------ */
/* Preprocessing                                                      */
/* ------------------------------------------------------------------ */

static void render_seven(float *canvas, int size, float ox, float oy,
                         float extent)
{
    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {
            float u = ((float)x + 0.5f - ox) / extent;
            float v = ((float)y + 0.5f - oy) / extent;
            int ink = 0;
            if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 0.16f) {
                ink = 1;
            }
            float line_u = 0.82f - 0.55f * v;
            if (v >= 0.0f && v <= 1.0f && fabsf(u - line_u) <= 0.085f) {
                ink = 1;
            }
            if (ink) {
                canvas[(size_t)y * (size_t)size + (size_t)x] = 1.0f;
            }
        }
    }
}

static void output_bbox(const float *img, int *x0, int *y0, int *x1, int *y1,
                        float thr)
{
    *x0 = PREP_SIDE;
    *y0 = PREP_SIDE;
    *x1 = -1;
    *y1 = -1;
    for (int y = 0; y < PREP_SIDE; y++) {
        for (int x = 0; x < PREP_SIDE; x++) {
            if (img[y * PREP_SIDE + x] > thr) {
                if (x < *x0) {
                    *x0 = x;
                }
                if (x > *x1) {
                    *x1 = x;
                }
                if (y < *y0) {
                    *y0 = y;
                }
                if (y > *y1) {
                    *y1 = y;
                }
            }
        }
    }
}

static void center_of_mass(const float *img, float *cx, float *cy)
{
    double mass = 0.0, mx = 0.0, my = 0.0;
    for (int y = 0; y < PREP_SIDE; y++) {
        for (int x = 0; x < PREP_SIDE; x++) {
            double v = img[y * PREP_SIDE + x];
            mass += v;
            mx += v * ((double)x + 0.5);
            my += v * ((double)y + 0.5);
        }
    }
    if (mass > 0.0) {
        *cx = (float)(mx / mass);
        *cy = (float)(my / mass);
    } else {
        *cx = 0.0f;
        *cy = 0.0f;
    }
}

static void output_mean_abs_diff(const float *a, const float *b, float *mean,
                                 float *maxd)
{
    double sum = 0.0;
    float mx = 0.0f;
    for (int i = 0; i < PREP_PIXELS; i++) {
        float d = fabsf(a[i] - b[i]);
        sum += d;
        if (d > mx) {
            mx = d;
        }
    }
    *mean = (float)(sum / (double)PREP_PIXELS);
    *maxd = mx;
}

static void test_preprocess_empty(void)
{
    float canvas[280 * 280];
    float out[PREP_PIXELS];
    memset(canvas, 0, sizeof(canvas));
    memset(out, 0x7F, sizeof(out));
    CHECK(preprocess_image(canvas, 280, 280, out) == 0);
    for (int i = 0; i < PREP_PIXELS; i++) {
        CHECK(out[i] == 0.0f);
    }
    /* Sub-threshold noise counts as empty. */
    for (int i = 0; i < 280 * 280; i++) {
        canvas[i] = 0.04f;
    }
    CHECK(preprocess_image(canvas, 280, 280, out) == 0);
    /* Invalid arguments. */
    CHECK(preprocess_image(NULL, 280, 280, out) == 0);
    CHECK(preprocess_image(canvas, 0, 280, out) == 0);
    CHECK(preprocess_image(canvas, 280, 280, NULL) == 0);
}

static void test_preprocess_centering(void)
{
    /* Vertical bar on the left side of a 28x28 canvas: preprocessing keeps
     * its 3x20 shape (20 px tall) and moves its centre of mass to the middle. */
    float src[PREP_PIXELS];
    float out[PREP_PIXELS];
    memset(src, 0, sizeof(src));
    for (int y = 4; y <= 23; y++) {
        for (int x = 4; x <= 6; x++) {
            src[y * PREP_SIDE + x] = 1.0f;
        }
    }
    CHECK(preprocess_image(src, PREP_SIDE, PREP_SIDE, out) == 1);
    int x0, y0, x1, y1;
    output_bbox(out, &x0, &y0, &x1, &y1, 0.05f);
    CHECK(y1 - y0 + 1 == 20);
    CHECK(x1 - x0 + 1 == 3);
    float cx, cy;
    center_of_mass(out, &cx, &cy);
    CHECK_NEAR(cx, 14.0f, 0.75f);
    CHECK_NEAR(cy, 14.0f, 0.75f);
    /* The 3x20 bar survives the 1:1 resample exactly. */
    CHECK_NEAR(out[(y0 + 5) * PREP_SIDE + x0], 1.0f, 1e-6f);
    CHECK(out[(y0 + 5) * PREP_SIDE + x0 - 1] == 0.0f);

    /* Horizontal bar of 20x3 becomes 20 px wide and 3 px tall. */
    memset(src, 0, sizeof(src));
    for (int x = 4; x <= 23; x++) {
        for (int y = 13; y <= 15; y++) {
            src[y * PREP_SIDE + x] = 1.0f;
        }
    }
    CHECK(preprocess_image(src, PREP_SIDE, PREP_SIDE, out) == 1);
    output_bbox(out, &x0, &y0, &x1, &y1, 0.05f);
    CHECK(x1 - x0 + 1 == 20);
    CHECK(y1 - y0 + 1 == 3);
    center_of_mass(out, &cx, &cy);
    CHECK_NEAR(cx, 14.0f, 0.75f);
    CHECK_NEAR(cy, 14.0f, 0.75f);

    /* A tall thin bar must not be stretched into a square. */
    memset(src, 0, sizeof(src));
    for (int y = 2; y <= 25; y++) {
        for (int x = 12; x <= 15; x++) { /* 4 x 24 -> scale 20/24 */
            src[y * PREP_SIDE + x] = 1.0f;
        }
    }
    CHECK(preprocess_image(src, PREP_SIDE, PREP_SIDE, out) == 1);
    output_bbox(out, &x0, &y0, &x1, &y1, 0.05f);
    CHECK(y1 - y0 + 1 >= 19 && y1 - y0 + 1 <= 20);
    CHECK(x1 - x0 + 1 >= 2 && x1 - x0 + 1 <= 5);
}

static void test_preprocess_pose_invariance(void)
{
    const int S = 400;
    float *canvas = malloc(sizeof(float) * (size_t)S * (size_t)S);
    float a[PREP_PIXELS], b[PREP_PIXELS], c[PREP_PIXELS];
    float mean, maxd, cx, cy;
    int x0, y0, x1, y1;

    /* Same synthetic "7" at two positions and two sizes. */
    memset(canvas, 0, sizeof(float) * (size_t)S * (size_t)S);
    render_seven(canvas, S, 40.0f, 60.0f, 150.0f);
    CHECK(preprocess_image(canvas, S, S, a) == 1);

    memset(canvas, 0, sizeof(float) * (size_t)S * (size_t)S);
    render_seven(canvas, S, 180.0f, 90.0f, 150.0f);
    CHECK(preprocess_image(canvas, S, S, b) == 1);

    memset(canvas, 0, sizeof(float) * (size_t)S * (size_t)S);
    render_seven(canvas, S, 110.0f, 130.0f, 240.0f);
    CHECK(preprocess_image(canvas, S, S, c) == 1);

    /* Translation invariance. */
    output_mean_abs_diff(a, b, &mean, &maxd);
    CHECK(mean < 0.02f);
    CHECK(maxd < 0.15f);

    /* Scale invariance (within resampling error). */
    output_mean_abs_diff(a, c, &mean, &maxd);
    CHECK(mean < 0.03f);
    CHECK(maxd < 0.25f);

    /* Outputs are standard MNIST framing: 20 px box, centred by mass. */
    const float *outs[3] = {a, b, c};
    for (int k = 0; k < 3; k++) {
        output_bbox(outs[k], &x0, &y0, &x1, &y1, 0.05f);
        CHECK(x1 >= x0 && y1 >= y0);
        CHECK(x1 - x0 + 1 <= 20);
        CHECK(y1 - y0 + 1 <= 20);
        CHECK((x1 - x0 + 1 >= 19) || (y1 - y0 + 1 >= 19));
        center_of_mass(outs[k], &cx, &cy);
        CHECK_NEAR(cx, 14.0f, 0.75f);
        CHECK_NEAR(cy, 14.0f, 0.75f);
        for (int i = 0; i < PREP_PIXELS; i++) {
            CHECK(outs[k][i] >= 0.0f && outs[k][i] <= 1.0f);
        }
    }
    free(canvas);
}

/* ------------------------------------------------------------------ */
/* Layer forward / backward                                           */
/* ------------------------------------------------------------------ */

static void test_conv_forward_shapes(void)
{
    enum { IC = 2, H = 5, W = 6, OC = 3 };
    float x[IC * H * W];
    float wgt[OC * IC * 9];
    float bias[OC];
    float z[OC * H * W];
    float a[OC * H * W];
    Rng rng;
    rng_seed(&rng, 11, 0);
    for (int i = 0; i < IC * H * W; i++) {
        x[i] = rand_unit(&rng);
    }
    for (int i = 0; i < OC * IC * 9; i++) {
        wgt[i] = rand_unit(&rng);
    }
    for (int i = 0; i < OC; i++) {
        bias[i] = rand_unit(&rng);
    }
    conv3x3_relu_forward(x, IC, H, W, wgt, bias, OC, z, a);
    /* ReLU relation. */
    for (int i = 0; i < OC * H * W; i++) {
        CHECK_NEAR(a[i], z[i] > 0.0f ? z[i] : 0.0f, 1e-6f);
    }
    /* Manual reference computation for every output. */
    double max_err = 0.0;
    for (int o = 0; o < OC; o++) {
        for (int y = 0; y < H; y++) {
            for (int xx = 0; xx < W; xx++) {
                double sum = bias[o];
                for (int c = 0; c < IC; c++) {
                    for (int ky = 0; ky < 3; ky++) {
                        for (int kx = 0; kx < 3; kx++) {
                            int iy = y + ky - 1;
                            int ix = xx + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
                                sum += (double)x[(c * H + iy) * W + ix] *
                                       (double)wgt[((o * IC + c) * 3 + ky) * 3 +
                                                   kx];
                            }
                        }
                    }
                }
                double ref = sum > 0.0 ? sum : 0.0;
                double err = fabs(ref - (double)a[(o * H + y) * W + xx]);
                if (err > max_err) {
                    max_err = err;
                }
            }
        }
    }
    CHECK(max_err < 1e-5);

    /* 28x28 shape check: output has the same spatial size ("same" padding). */
    float x28[28 * 28];
    float w28[8 * 9];
    float b28[8];
    float z28[8 * 28 * 28];
    float a28[8 * 28 * 28];
    memset(x28, 0, sizeof(x28));
    for (int i = 0; i < 28; i++) {
        x28[i * 28 + i] = 1.0f;
    }
    memset(w28, 0, sizeof(w28));
    for (int i = 0; i < 8 * 9; i++) {
        w28[i] = 0.01f * (float)(i % 5);
    }
    memset(b28, 0, sizeof(b28));
    conv3x3_relu_forward(x28, 1, 28, 28, w28, b28, 8, z28, a28);
    for (int i = 0; i < 8 * 28 * 28; i++) {
        CHECK(isfinite(a28[i]));
        CHECK(a28[i] >= 0.0f);
    }
}

static double conv_loss(const float *x, const float *wgt, const float *bias,
                        const float *cot, int ic, int h, int w, int oc)
{
    size_t n = (size_t)oc * (size_t)h * (size_t)w;
    float *z = malloc(n * sizeof(float));
    float *a = malloc(n * sizeof(float));
    conv3x3_relu_forward(x, ic, h, w, wgt, bias, oc, z, a);
    double loss = 0.0;
    for (size_t i = 0; i < n; i++) {
        loss += (double)a[i] * (double)cot[i];
    }
    free(z);
    free(a);
    return loss;
}

static void test_conv_grad(void)
{
    enum { IC = 2, H = 4, W = 5, OC = 3 };
    const size_t nx = IC * H * W;
    const size_t nw = OC * IC * 9;
    const size_t nb = OC;
    const size_t nout = OC * H * W;
    float x[nx], wgt[nw], bias[nb], cot[nout];
    Rng rng;
    rng_seed(&rng, 13, 0); /* seed chosen so no pre-activation sits near 0 */
    for (size_t i = 0; i < nx; i++) {
        x[i] = rand_unit(&rng);
    }
    for (size_t i = 0; i < nw; i++) {
        wgt[i] = rand_unit(&rng);
    }
    for (size_t i = 0; i < nb; i++) {
        bias[i] = 0.2f + 0.3f * rand_unit(&rng);
    }
    for (size_t i = 0; i < nout; i++) {
        cot[i] = rand_unit(&rng);
    }
    float *z = malloc(nout * sizeof(float));
    float *a = malloc(nout * sizeof(float));
    conv3x3_relu_forward(x, IC, H, W, wgt, bias, OC, z, a);
    float dx[nx], dw[nw], db[nb];
    memset(dw, 0, sizeof(dw));
    memset(db, 0, sizeof(db));
    conv3x3_relu_backward(x, IC, H, W, wgt, z, cot, OC, dx, dw, db);

    const float h = 2e-3f;
    float *num = malloc(nw * sizeof(float));
    double loss;
    for (size_t i = 0; i < nw; i++) {
        float orig = wgt[i];
        wgt[i] = orig + h;
        double lp = conv_loss(x, wgt, bias, cot, IC, H, W, OC);
        wgt[i] = orig - h;
        double lm = conv_loss(x, wgt, bias, cot, IC, H, W, OC);
        wgt[i] = orig;
        num[i] = (float)((lp - lm) / (2.0 * (double)h));
    }
    loss = grad_rel_error(dw, num, nw);
    CHECK(loss < 5e-3);
    if (loss >= 5e-3) {
        fprintf(stderr, "    conv dw rel err %g\n", loss);
    }
    for (size_t i = 0; i < nb; i++) {
        float orig = bias[i];
        bias[i] = orig + h;
        double lp = conv_loss(x, wgt, bias, cot, IC, H, W, OC);
        bias[i] = orig - h;
        double lm = conv_loss(x, wgt, bias, cot, IC, H, W, OC);
        bias[i] = orig;
        num[i] = (float)((lp - lm) / (2.0 * (double)h));
    }
    loss = grad_rel_error(db, num, nb);
    CHECK(loss < 5e-3);
    for (size_t i = 0; i < nx; i++) {
        float orig = x[i];
        x[i] = orig + h;
        double lp = conv_loss(x, wgt, bias, cot, IC, H, W, OC);
        x[i] = orig - h;
        double lm = conv_loss(x, wgt, bias, cot, IC, H, W, OC);
        x[i] = orig;
        num[i] = (float)((lp - lm) / (2.0 * (double)h));
    }
    loss = grad_rel_error(dx, num, nx);
    CHECK(loss < 5e-3);
    free(num);
    free(z);
    free(a);
}

static void test_pool(void)
{
    /* Known values: argmax routing and exact backward accumulation. */
    float x[16] = {1, 3, 2, 0,
                   5, 4, 7, 6,
                   9, 8, 11, 10,
                   13, 12, 15, 14};
    float out[4];
    uint8_t arg[4];
    maxpool2x2_forward(x, 1, 4, 4, out, arg);
    CHECK(out[0] == 5.0f && arg[0] == 2);
    CHECK(out[1] == 7.0f && arg[1] == 2);
    CHECK(out[2] == 13.0f && arg[2] == 2);
    CHECK(out[3] == 15.0f && arg[3] == 2);
    float dout[4] = {1.5f, -2.0f, 0.25f, 3.0f};
    float dx[16];
    maxpool2x2_backward(dout, 1, 4, 4, arg, dx);
    CHECK(dx[1 * 4 + 0] == 1.5f);
    CHECK(dx[1 * 4 + 2] == -2.0f);
    CHECK(dx[3 * 4 + 0] == 0.25f);
    CHECK(dx[3 * 4 + 2] == 3.0f);
    CHECK(count_diff(dx, 16) == 4);

    /* Ties keep the first maximum. */
    float tie[4] = {2, 2, 2, 2};
    float tout[1];
    uint8_t targ[1];
    maxpool2x2_forward(tie, 1, 2, 2, tout, targ);
    CHECK(tout[0] == 2.0f && targ[0] == 0);

    /* Numerical gradient check with multiple channels. */
    enum { C = 2, H = 4, W = 6 };
    const size_t n = C * H * W;
    const size_t m = C * (H / 2) * (W / 2);
    float xin[n], cot[m], gout[m], dxin[n];
    Rng rng;
    rng_seed(&rng, 33, 0);
    for (size_t i = 0; i < n; i++) {
        xin[i] = rand_unit(&rng);
    }
    for (size_t i = 0; i < m; i++) {
        cot[i] = rand_unit(&rng);
    }
    uint8_t *larg = malloc(m);
    maxpool2x2_forward(xin, C, H, W, gout, larg);
    maxpool2x2_backward(cot, C, H, W, larg, dxin);
    const float h = 2e-3f;
    float *num = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        float orig = xin[i];
        xin[i] = orig + h;
        float o1[24];
        uint8_t a1[24];
        maxpool2x2_forward(xin, C, H, W, o1, a1);
        double lp = 0.0;
        for (size_t k = 0; k < m; k++) {
            lp += (double)o1[k] * (double)cot[k];
        }
        xin[i] = orig - h;
        maxpool2x2_forward(xin, C, H, W, o1, a1);
        double lm = 0.0;
        for (size_t k = 0; k < m; k++) {
            lm += (double)o1[k] * (double)cot[k];
        }
        xin[i] = orig;
        num[i] = (float)((lp - lm) / (2.0 * (double)h));
    }
    double rel = grad_rel_error(dxin, num, n);
    CHECK(rel < 1e-3);
    free(num);
    free(larg);
}

static double dense_loss(const float *x, const float *wgt, const float *bias,
                         const float *cot, int in, int out, int relu)
{
    float z[16], a[16];
    dense_forward(x, in, wgt, bias, out, z, a, relu);
    double loss = 0.0;
    for (int i = 0; i < out; i++) {
        loss += (double)a[i] * (double)cot[i];
    }
    return loss;
}

static void test_dense_grad(void)
{
    enum { IN = 6, OUT = 4 };
    const int relu_values[2] = {0, 1};
    for (int ri = 0; ri < 2; ri++) {
        int relu = relu_values[ri];
        Rng rng;
        rng_seed(&rng, 44 + (uint64_t)ri, 0);
        float x[IN], wgt[OUT * IN], bias[OUT], cot[OUT];
        for (int i = 0; i < IN; i++) {
            x[i] = rand_unit(&rng);
        }
        for (int i = 0; i < OUT * IN; i++) {
            wgt[i] = rand_unit(&rng);
        }
        for (int i = 0; i < OUT; i++) {
            bias[i] = 0.3f + 0.2f * rand_unit(&rng);
            cot[i] = rand_unit(&rng);
        }
        float z[OUT], a[OUT];
        dense_forward(x, IN, wgt, bias, OUT, z, a, relu);
        double max_err = 0.0;
        for (int o = 0; o < OUT; o++) {
            double sum = bias[o];
            for (int i = 0; i < IN; i++) {
                sum += (double)wgt[o * IN + i] * (double)x[i];
            }
            double ref = sum;
            if (relu && ref < 0.0) {
                ref = 0.0;
            }
            double err = fabs(ref - (double)a[o]);
            if (err > max_err) {
                max_err = err;
            }
            CHECK_NEAR(a[o], relu && z[o] < 0.0f ? 0.0f : z[o], 1e-6f);
        }
        CHECK(max_err < 1e-5);

        float dx[IN], dw[OUT * IN], db[OUT];
        memset(dw, 0, sizeof(dw));
        memset(db, 0, sizeof(db));
        dense_backward(x, IN, wgt, OUT, z, cot, dx, dw, db, relu);
        const float h = 2e-3f;
        float num[OUT * IN];
        for (int i = 0; i < OUT * IN; i++) {
            float orig = wgt[i];
            wgt[i] = orig + h;
            double lp = dense_loss(x, wgt, bias, cot, IN, OUT, relu);
            wgt[i] = orig - h;
            double lm = dense_loss(x, wgt, bias, cot, IN, OUT, relu);
            wgt[i] = orig;
            num[i] = (float)((lp - lm) / (2.0 * (double)h));
        }
        double rel = grad_rel_error(dw, num, OUT * IN);
        CHECK(rel < 5e-3);
        if (rel >= 5e-3) {
            fprintf(stderr, "    dense dw rel err %g (relu=%d)\n", rel, relu);
        }
        float numb[OUT];
        for (int i = 0; i < OUT; i++) {
            float orig = bias[i];
            bias[i] = orig + h;
            double lp = dense_loss(x, wgt, bias, cot, IN, OUT, relu);
            bias[i] = orig - h;
            double lm = dense_loss(x, wgt, bias, cot, IN, OUT, relu);
            bias[i] = orig;
            numb[i] = (float)((lp - lm) / (2.0 * (double)h));
        }
        rel = grad_rel_error(db, numb, OUT);
        CHECK(rel < 5e-3);
        float numx[IN];
        for (int i = 0; i < IN; i++) {
            float orig = x[i];
            x[i] = orig + h;
            double lp = dense_loss(x, wgt, bias, cot, IN, OUT, relu);
            x[i] = orig - h;
            double lm = dense_loss(x, wgt, bias, cot, IN, OUT, relu);
            x[i] = orig;
            numx[i] = (float)((lp - lm) / (2.0 * (double)h));
        }
        rel = grad_rel_error(dx, numx, IN);
        CHECK(rel < 5e-3);
    }
}

static void test_softmax(void)
{
    float logits[10] = {1.0f, 2.0f, 3.0f, 0.0f, -1.0f, 0.5f, 2.5f, -2.0f, 1.7f, 0.2f};
    float probs[10];
    float loss = softmax_cross_entropy(logits, 10, 3, probs);
    double sum = 0.0;
    for (int i = 0; i < 10; i++) {
        CHECK(probs[i] > 0.0f && probs[i] < 1.0f);
        sum += probs[i];
    }
    CHECK_NEAR(sum, 1.0, 1e-5);
    CHECK_NEAR(loss, -log((double)probs[3]), 1e-5);

    float dlogits[10];
    softmax_cross_entropy_backward(probs, 10, 3, dlogits);
    const float h = 1e-3f;
    float num[10];
    for (int i = 0; i < 10; i++) {
        float orig = logits[i];
        float p[10];
        logits[i] = orig + h;
        double lp = softmax_cross_entropy(logits, 10, 3, p);
        logits[i] = orig - h;
        double lm = softmax_cross_entropy(logits, 10, 3, p);
        logits[i] = orig;
        num[i] = (float)((lp - lm) / (2.0 * (double)h));
    }
    double rel = grad_rel_error(dlogits, num, 10);
    CHECK(rel < 2e-3);

    /* Stability with large logits. */
    float big[10];
    for (int i = 0; i < 10; i++) {
        big[i] = 1000.0f + (float)i;
    }
    float bprobs[10];
    float bloss = softmax_cross_entropy(big, 10, 9, bprobs);
    CHECK(isfinite(bloss));
    double bsum = 0.0;
    for (int i = 0; i < 10; i++) {
        CHECK(isfinite(bprobs[i]));
        bsum += bprobs[i];
    }
    CHECK_NEAR(bsum, 1.0, 1e-5);
    CHECK_NEAR(bloss, -log((double)bprobs[9]), 1e-4);
    CHECK(isfinite(bloss) && bloss >= 0.0f);
}

static void test_full_cnn_grad(void)
{
    char err[128];
    Cnn *m = cnn_create(3, 4, 5, 42, err, sizeof(err));
    CHECK(m != NULL);
    if (m == NULL) {
        return;
    }
    CnnWorkspace *ws = cnn_workspace_create(m);
    CHECK(ws != NULL);
    Rng rng;
    rng_seed(&rng, 123, 0);
    float x[CNN_IN];
    for (int i = 0; i < CNN_IN; i++) {
        x[i] = 0.1f + 0.9f * rng_float(&rng);
    }
    const int label = 7;
    size_t np = m->n_params;
    float *num = malloc(np * sizeof(float));
    const float h = 1e-3f;
    for (size_t i = 0; i < np; i++) {
        float orig = m->params[i];
        m->params[i] = orig + h;
        double lp = (double)cnn_loss_sample(m, x, label, ws);
        m->params[i] = orig - h;
        double lm = (double)cnn_loss_sample(m, x, label, ws);
        m->params[i] = orig;
        num[i] = (float)((lp - lm) / (2.0 * (double)h));
    }
    /* Analytic gradient at the unperturbed parameters (also refreshes ws). */
    cnn_zero_grad(m);
    float loss = cnn_loss_sample(m, x, label, ws);
    cnn_backward(m, x, label, ws, m->grad);
    CHECK(isfinite(loss));
    double rel = grad_rel_error(m->grad, num, np);
    CHECK(rel < 1e-2);
    if (rel >= 1e-2) {
        fprintf(stderr, "    full CNN grad rel err %g\n", rel);
    }
    CHECK((size_t)count_diff(m->grad, np) > np / 10);
    free(num);
    cnn_workspace_free(ws);
    cnn_free(m);
}

/* ------------------------------------------------------------------ */
/* Initialisation, Adam, model I/O                                    */
/* ------------------------------------------------------------------ */

static void test_init_determinism(void)
{
    char err[128];
    CHECK(cnn_param_count(8, 16, 64) == 52138);
    CHECK(cnn_param_count(3, 4, 5) == 1187);
    Cnn *a = cnn_create(8, 16, 64, 1234, err, sizeof(err));
    Cnn *b = cnn_create(8, 16, 64, 1234, err, sizeof(err));
    Cnn *c = cnn_create(8, 16, 64, 1235, err, sizeof(err));
    CHECK(a != NULL && b != NULL && c != NULL);
    if (a != NULL && b != NULL && c != NULL) {
        CHECK(memcmp(a->params, b->params, sizeof(float) * a->n_params) == 0);
        CHECK(memcmp(a->params, c->params, sizeof(float) * a->n_params) != 0);
        CHECK(a->off_w1 == 0);
        CHECK(a->off_b1 == 72);
        CHECK(a->off_w2 == 80);
        CHECK(a->off_b2 == 1232);
        CHECK(a->off_wd1 == 1248);
        CHECK(a->off_bd1 == 51424);
        CHECK(a->off_wd2 == 51488);
        CHECK(a->off_bd2 == 52128);
        CHECK(a->n_params == 52138);
        /* He init: biases are zero, weights have a sensible spread. */
        double sq = 0.0;
        for (size_t i = 0; i < (size_t)a->off_b1; i++) {
            sq += (double)a->params[i] * (double)a->params[i];
        }
        double rms = sqrt(sq / (double)a->off_b1);
        CHECK(rms > 0.3 && rms < 0.7); /* sqrt(2/9) ~= 0.471 */
        int biases_zero = 1;
        for (size_t i = 0; i < (size_t)a->c1; i++) {
            if (a->params[a->off_b1 + i] != 0.0f) {
                biases_zero = 0;
            }
        }
        CHECK(biases_zero);
    }
    Cnn *bad = cnn_create(0, 4, 5, 1, err, sizeof(err));
    CHECK(bad == NULL);
    bad = cnn_create(CNN_MAX_C1 + 1, 4, 5, 1, err, sizeof(err));
    CHECK(bad == NULL);
    bad = cnn_create(2, 2, CNN_MAX_HIDDEN + 1, 1, err, sizeof(err));
    CHECK(bad == NULL);
    cnn_free(a);
    cnn_free(b);
    cnn_free(c);
}

static void test_adam(void)
{
    char err[128];
    Cnn *m = cnn_create(1, 1, 1, 5, err, sizeof(err));
    CHECK(m != NULL);
    if (m == NULL) {
        return;
    }
    size_t np = m->n_params;
    for (size_t i = 0; i < np; i++) {
        m->params[i] = 1.0f;
        m->grad[i] = 2.0f;
    }
    cnn_adam_step(m, 0.1f, 1);
    CHECK_NEAR(m->params[0], 0.9f, 1e-4f);
    CHECK_NEAR(m->adam_m[0], 0.2f, 1e-6f);
    CHECK_NEAR(m->adam_v[0], 0.004f, 1e-7f);
    CHECK(m->adam_t == 1);
    cnn_adam_step(m, 0.1f, 1);
    CHECK_NEAR(m->params[0], 0.8f, 1e-4f);
    CHECK(m->adam_t == 2);

    /* Batch averaging divides the gradient by the batch size. */
    cnn_free(m);
    m = cnn_create(1, 1, 1, 5, err, sizeof(err));
    for (size_t i = 0; i < np; i++) {
        m->params[i] = 1.0f;
        m->grad[i] = 2.0f;
    }
    cnn_adam_step(m, 0.1f, 2);
    CHECK_NEAR(m->params[0], 0.9f, 1e-4f);

    /* With zero moments and zero gradient, parameters stay untouched. */
    memset(m->grad, 0, sizeof(float) * np);
    memset(m->adam_m, 0, sizeof(float) * np);
    memset(m->adam_v, 0, sizeof(float) * np);
    m->adam_t = 0;
    float before = m->params[0];
    cnn_adam_step(m, 0.1f, 4);
    CHECK_NEAR(m->params[0], before, 1e-7f);
    CHECK(m->adam_t == 1);
    long t_before = m->adam_t;
    cnn_adam_step(m, 0.1f, 0); /* invalid batch is ignored */
    CHECK(m->adam_t == t_before);
    cnn_free(m);
}

static void test_model_roundtrip(void)
{
    char err[256];
    Cnn *m = cnn_create(4, 6, 8, 77, err, sizeof(err));
    CHECK(m != NULL);
    if (m == NULL) {
        return;
    }
    for (size_t i = 0; i < m->n_params; i += 17) {
        m->params[i] = 0.125f * (float)((int)(i % 23) - 11);
    }
    m->trained_epochs = 3;
    m->batch_size = 32;
    m->seed = 999;
    m->lr = 0.002f;

    char tmpl[] = "/tmp/mnistc_model_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) {
        cnn_free(m);
        return;
    }
    close(fd);
    char path[128];
    snprintf(path, sizeof(path), "%s", tmpl);

    CHECK(cnn_save(m, path, err, sizeof(err)));
    size_t flen = 0;
    uint8_t *raw = read_file_all(path, &flen);
    CHECK(raw != NULL);
    CHECK(flen == 64 + 4 * m->n_params);
    if (raw != NULL) {
        CHECK(memcmp(raw, "MNCNNMDL", 8) == 0);
        free(raw);
    }
    Cnn *l = cnn_load(path, err, sizeof(err));
    CHECK(l != NULL);
    if (l != NULL) {
        CHECK(l->c1 == 4 && l->c2 == 6 && l->hidden == 8);
        CHECK(l->n_params == m->n_params);
        CHECK(l->trained_epochs == 3);
        CHECK(l->batch_size == 32);
        CHECK(l->seed == 999);
        CHECK(l->lr == 0.002f);
        CHECK(memcmp(l->params, m->params, sizeof(float) * m->n_params) == 0);
        CHECK(l->adam_t == 0);
        /* Predictions are identical. */
        Rng rng;
        rng_seed(&rng, 5, 0);
        float x[CNN_IN];
        for (int i = 0; i < CNN_IN; i++) {
            x[i] = rng_float(&rng);
        }
        float p1[CNN_CLASSES], p2[CNN_CLASSES];
        int d1 = cnn_predict(m, x, p1);
        int d2 = cnn_predict(l, x, p2);
        CHECK(d1 == d2);
        CHECK(memcmp(p1, p2, sizeof(p1)) == 0);
        cnn_free(l);
    }
    /* Saving to an unwritable path fails cleanly. */
    CHECK(!cnn_save(m, "/nonexistent-dir/model.bin", err, sizeof(err)));
    CHECK(err[0] != '\0');
    unlink(path);
    cnn_free(m);
}

static void test_model_corrupt(void)
{
    char err[256];
    Cnn *m = cnn_create(3, 4, 5, 1, err, sizeof(err));
    CHECK(m != NULL);
    if (m == NULL) {
        return;
    }
    char tmpl[] = "/tmp/mnistc_model_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) {
        cnn_free(m);
        return;
    }
    close(fd);
    char path[128];
    snprintf(path, sizeof(path), "%s", tmpl);
    CHECK(cnn_save(m, path, err, sizeof(err)));
    size_t len = 0;
    uint8_t *raw = read_file_all(path, &len);
    CHECK(raw != NULL);
    CHECK(len == 64 + 4 * m->n_params);
    Cnn *loaded = NULL;
    if (raw != NULL) {
        char *p;

        /* Bad magic. */
        uint8_t *b = malloc(len);
        memcpy(b, raw, len);
        b[0] = 'X';
        p = write_tmp_file(b, len);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Bad version. */
        memcpy(b, raw, len);
        put_le32(b + 8, 99);
        p = write_tmp_file(b, len);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Truncated header. */
        p = write_tmp_file(raw, 40);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Truncated payload. */
        p = write_tmp_file(raw, len - 1);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Trailing garbage. */
        memcpy(b, raw, len);
        b[len - 1] ^= 0xFFu;
        p = write_tmp_file(b, len);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Corrupted payload byte (CRC mismatch). */
        memcpy(b, raw, len);
        b[len / 2] ^= 0x01u;
        p = write_tmp_file(b, len);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Tampered parameter count. */
        memcpy(b, raw, len);
        put_le32(b + 56, 17);
        p = write_tmp_file(b, len);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Tampered architecture. */
        memcpy(b, raw, len);
        put_le32(b + 12, 0);
        p = write_tmp_file(b, len);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        /* Empty file. */
        p = write_tmp_file(NULL, 0);
        CHECK(p != NULL && cnn_load(p, err, sizeof(err)) == NULL);
        if (p != NULL) {
            unlink(p);
            free(p);
        }
        free(b);
        free(raw);
    }
    loaded = cnn_load("/nonexistent-dir/model.bin", err, sizeof(err));
    CHECK(loaded == NULL);
    CHECK(err[0] != '\0');
    unlink(path);
    cnn_free(m);
}

static void test_predict_determinism(void)
{
    char err[128];
    Cnn *m = cnn_create(4, 6, 8, 9, err, sizeof(err));
    CHECK(m != NULL);
    if (m == NULL) {
        return;
    }
    Rng rng;
    rng_seed(&rng, 10, 0);
    float x[CNN_IN];
    for (int i = 0; i < CNN_IN; i++) {
        x[i] = rng_float(&rng);
    }
    float p1[CNN_CLASSES], p2[CNN_CLASSES], p3[CNN_CLASSES];
    int d1 = cnn_predict(m, x, p1);
    int d2 = cnn_predict(m, x, p2);
    CnnWorkspace *ws = cnn_workspace_create(m);
    CHECK(ws != NULL);
    int d3 = cnn_predict_ws(m, x, ws, p3);
    CHECK(d1 == d2 && d2 == d3);
    CHECK(d1 >= 0 && d1 < CNN_CLASSES);
    CHECK(memcmp(p1, p2, sizeof(p1)) == 0);
    CHECK(memcmp(p1, p3, sizeof(p1)) == 0);
    double sum = 0.0;
    for (int i = 0; i < CNN_CLASSES; i++) {
        CHECK(p1[i] >= 0.0f && p1[i] <= 1.0f);
        sum += p1[i];
    }
    CHECK_NEAR(sum, 1.0, 1e-5);
    for (int i = 0; i < CNN_CLASSES; i++) {
        if (p1[i] > p1[d1]) {
            g_test_failed = 1;
        }
    }
    cnn_workspace_free(ws);
    cnn_free(m);
}

static void test_train_decreases_loss(void)
{
    char err[128];
    Cnn *m = cnn_create(4, 8, 16, 2024, err, sizeof(err));
    Cnn *m2 = cnn_create(4, 8, 16, 2024, err, sizeof(err));
    CHECK(m != NULL && m2 != NULL);
    if (m == NULL || m2 == NULL) {
        cnn_free(m);
        cnn_free(m2);
        return;
    }
    enum { N = 8 };
    float x[N * CNN_IN];
    uint8_t y[N] = {0, 1, 2, 3, 4, 5, 6, 7};
    Rng rng;
    rng_seed(&rng, 555, 0);
    for (int i = 0; i < N * CNN_IN; i++) {
        x[i] = rng_float(&rng);
    }
    CnnTrainer *t = cnn_trainer_create(m, 1);
    CnnTrainer *t2 = cnn_trainer_create(m2, 1);
    CHECK(t != NULL && t2 != NULL);
    if (t == NULL || t2 == NULL) {
        cnn_trainer_free(t);
        cnn_trainer_free(t2);
        cnn_free(m);
        cnn_free(m2);
        return;
    }
    double first_loss = 0.0, last_loss = 0.0;
    int last_correct = 0;
    for (int step = 0; step < 80; step++) {
        double loss = 0.0;
        int correct = 0;
        cnn_train_batch(t, m, x, y, N, 0.01f, &loss, &correct);
        double loss2 = 0.0;
        int correct2 = 0;
        cnn_train_batch(t2, m2, x, y, N, 0.01f, &loss2, &correct2);
        CHECK(loss == loss2);
        CHECK(correct == correct2);
        if (step == 0) {
            first_loss = loss;
        }
        last_loss = loss;
        last_correct = correct;
    }
    CHECK(last_loss < 0.25 * first_loss);
    CHECK(last_loss < 0.1);
    CHECK(last_correct == N);
    CHECK(memcmp(m->params, m2->params, sizeof(float) * m->n_params) == 0);
    cnn_trainer_free(t);
    cnn_trainer_free(t2);
    cnn_free(m2);
    cnn_free(m);
}

/* ------------------------------------------------------------------ */
/* Runner                                                             */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *name;
    void (*fn)(void);
} TestCase;

int main(void)
{
    static const TestCase tests[] = {
        {"rng_deterministic", test_rng},
        {"idx_valid", test_idx_valid},
        {"idx_malformed", test_idx_malformed},
        {"pgm_parse", test_pgm},
        {"preprocess_empty", test_preprocess_empty},
        {"preprocess_centering", test_preprocess_centering},
        {"preprocess_pose_invariance", test_preprocess_pose_invariance},
        {"conv_forward_shapes", test_conv_forward_shapes},
        {"conv_gradient", test_conv_grad},
        {"pool_forward_backward", test_pool},
        {"dense_gradient", test_dense_grad},
        {"softmax_cross_entropy", test_softmax},
        {"full_cnn_gradient", test_full_cnn_grad},
        {"init_determinism", test_init_determinism},
        {"adam_update", test_adam},
        {"model_save_load_roundtrip", test_model_roundtrip},
        {"model_corrupt_rejection", test_model_corrupt},
        {"predict_determinism", test_predict_determinism},
        {"train_loss_decreases", test_train_decreases_loss},
    };
    int failed_tests = 0;
    int total_tests = (int)(sizeof(tests) / sizeof(tests[0]));
    for (int i = 0; i < total_tests; i++) {
        g_test_failed = 0;
        tests[i].fn();
        if (g_test_failed) {
            failed_tests++;
            g_failed++;
            printf("[FAIL] %s\n", tests[i].name);
        } else {
            printf("[ OK ] %s\n", tests[i].name);
        }
    }
    printf("%d unit tests, %d failed; %d checks, %d failed\n", total_tests,
           failed_tests, g_checks, g_failed);
    return failed_tests == 0 ? 0 : 1;
}
