#include "preprocess.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static float clamp01(float v)
{
    if (v < 0.0f) {
        return 0.0f;
    }
    if (v > 1.0f) {
        return 1.0f;
    }
    return v;
}

/* Box-filter resample of src (sw x sh) into dst (dw x dh). Each destination
 * pixel is the area-weighted average of the source region it covers. Handles
 * both downscaling and upscaling; src and dst must not alias. */
static void area_resample(const float *src, int sw, int sh,
                          float *dst, int dw, int dh)
{
    const double sx = (double)sw / (double)dw;
    const double sy = (double)sh / (double)dh;
    for (int oy = 0; oy < dh; oy++) {
        double y0 = oy * sy;
        double y1 = (oy + 1) * sy;
        int iy0 = (int)floor(y0);
        int iy1 = (int)ceil(y1);
        if (iy0 < 0) {
            iy0 = 0;
        }
        if (iy1 > sh) {
            iy1 = sh;
        }
        for (int ox = 0; ox < dw; ox++) {
            double x0 = ox * sx;
            double x1 = (ox + 1) * sx;
            int ix0 = (int)floor(x0);
            int ix1 = (int)ceil(x1);
            if (ix0 < 0) {
                ix0 = 0;
            }
            if (ix1 > sw) {
                ix1 = sw;
            }
            double acc = 0.0;
            double wsum = 0.0;
            for (int iy = iy0; iy < iy1; iy++) {
                double wy = fmin(y1, (double)(iy + 1)) - fmax(y0, (double)iy);
                if (wy <= 0.0) {
                    continue;
                }
                const float *row = src + (size_t)iy * (size_t)sw;
                for (int ix = ix0; ix < ix1; ix++) {
                    double wx = fmin(x1, (double)(ix + 1)) - fmax(x0, (double)ix);
                    if (wx <= 0.0) {
                        continue;
                    }
                    double wgt = wx * wy;
                    acc += wgt * (double)row[ix];
                    wsum += wgt;
                }
            }
            dst[(size_t)oy * (size_t)dw + (size_t)ox] =
                wsum > 0.0 ? (float)(acc / wsum) : 0.0f;
        }
    }
}

void preprocess_upscale(const float *src28, float *canvas, int canvas_size)
{
    if (src28 == NULL || canvas == NULL || canvas_size <= 0) {
        return;
    }
    const float scale = (float)canvas_size / (float)PREP_SIDE;
    for (int y = 0; y < canvas_size; y++) {
        float fy = ((float)y + 0.5f) / scale - 0.5f;
        int y0 = (int)floorf(fy);
        float ty = fy - (float)y0;
        int y1 = y0 + 1;
        if (y0 < 0) {
            y0 = 0;
        }
        if (y1 < 0) {
            y1 = 0;
        }
        if (y0 > PREP_SIDE - 1) {
            y0 = PREP_SIDE - 1;
        }
        if (y1 > PREP_SIDE - 1) {
            y1 = PREP_SIDE - 1;
        }
        for (int x = 0; x < canvas_size; x++) {
            float fx = ((float)x + 0.5f) / scale - 0.5f;
            int x0 = (int)floorf(fx);
            float tx = fx - (float)x0;
            int x1 = x0 + 1;
            if (x0 < 0) {
                x0 = 0;
            }
            if (x1 < 0) {
                x1 = 0;
            }
            if (x0 > PREP_SIDE - 1) {
                x0 = PREP_SIDE - 1;
            }
            if (x1 > PREP_SIDE - 1) {
                x1 = PREP_SIDE - 1;
            }
            float v00 = src28[y0 * PREP_SIDE + x0];
            float v01 = src28[y0 * PREP_SIDE + x1];
            float v10 = src28[y1 * PREP_SIDE + x0];
            float v11 = src28[y1 * PREP_SIDE + x1];
            float top = v00 + (v01 - v00) * tx;
            float bot = v10 + (v11 - v10) * tx;
            float v = top + (bot - top) * ty;
            if (v < 0.0f) {
                v = 0.0f;
            }
            if (v > 1.0f) {
                v = 1.0f;
            }
            canvas[(size_t)y * (size_t)canvas_size + (size_t)x] = v;
        }
    }
}

int preprocess_image(const float *src, int w, int h, float *out)
{
    if (out == NULL) {
        return 0;
    }
    memset(out, 0, sizeof(float) * (size_t)PREP_PIXELS);
    if (src == NULL || w <= 0 || h <= 0 || w > 8192 || h > 8192) {
        return 0;
    }

    /* 1. Bounding box of ink. */
    int x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (int y = 0; y < h; y++) {
        const float *row = src + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            if (row[x] > PREP_INK_THRESHOLD) {
                if (x < x0) {
                    x0 = x;
                }
                if (x > x1) {
                    x1 = x;
                }
                if (y < y0) {
                    y0 = y;
                }
                if (y > y1) {
                    y1 = y;
                }
            }
        }
    }
    if (x1 < x0 || y1 < y0) {
        return 0; /* empty canvas */
    }
    int cw = x1 - x0 + 1;
    int ch = y1 - y0 + 1;
    int maxdim = cw > ch ? cw : ch;

    /* 2. Crop and scale so the longest side becomes PREP_BOX pixels. */
    int dw = (int)lround((double)cw * (double)PREP_BOX / (double)maxdim);
    int dh = (int)lround((double)ch * (double)PREP_BOX / (double)maxdim);
    if (dw < 1) {
        dw = 1;
    }
    if (dh < 1) {
        dh = 1;
    }
    if (dw > PREP_BOX) {
        dw = PREP_BOX;
    }
    if (dh > PREP_BOX) {
        dh = PREP_BOX;
    }

    float *crop = malloc(sizeof(float) * (size_t)cw * (size_t)ch);
    float *scaled = malloc(sizeof(float) * (size_t)dw * (size_t)dh);
    if (crop == NULL || scaled == NULL) {
        free(crop);
        free(scaled);
        return 0;
    }
    for (int y = 0; y < ch; y++) {
        memcpy(crop + (size_t)y * (size_t)cw,
               src + (size_t)(y + y0) * (size_t)w + (size_t)x0,
               sizeof(float) * (size_t)cw);
    }
    area_resample(crop, cw, ch, scaled, dw, dh);
    free(crop);

    /* 3. Center of mass of the scaled image, then paste centred. */
    double mass = 0.0, mx = 0.0, my = 0.0;
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            double v = (double)clamp01(scaled[(size_t)y * (size_t)dw + (size_t)x]);
            scaled[(size_t)y * (size_t)dw + (size_t)x] = (float)v;
            mass += v;
            mx += v * ((double)x + 0.5);
            my += v * ((double)y + 0.5);
        }
    }
    int ox = 0, oy = 0;
    if (mass > 0.0) {
        double comx = mx / mass;
        double comy = my / mass;
        ox = (int)lround((double)PREP_SIDE * 0.5 - comx);
        oy = (int)lround((double)PREP_SIDE * 0.5 - comy);
    }
    int max_ox = PREP_SIDE - dw;
    int max_oy = PREP_SIDE - dh;
    if (ox < 0) {
        ox = 0;
    }
    if (oy < 0) {
        oy = 0;
    }
    if (ox > max_ox) {
        ox = max_ox;
    }
    if (oy > max_oy) {
        oy = max_oy;
    }
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            float v = clamp01(scaled[(size_t)y * (size_t)dw + (size_t)x]);
            out[(size_t)(y + oy) * (size_t)PREP_SIDE + (size_t)(x + ox)] = v;
        }
    }
    free(scaled);
    return 1;
}
