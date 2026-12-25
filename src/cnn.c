#include "cnn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rng.h"

#ifdef _OPENMP
#include <omp.h>
#endif

/* ================================================================== */
/* Layer primitives                                                   */
/* ================================================================== */

static void pad_input(const float *x, int ic, int h, int w, float *pad)
{
    int ph = h + 2;
    int pw = w + 2;
    memset(pad, 0, sizeof(float) * (size_t)ic * (size_t)ph * (size_t)pw);
    for (int c = 0; c < ic; c++) {
        for (int y = 0; y < h; y++) {
            memcpy(pad + ((size_t)c * (size_t)ph + (size_t)(y + 1)) * (size_t)pw + 1,
                   x + ((size_t)c * (size_t)h + (size_t)y) * (size_t)w,
                   sizeof(float) * (size_t)w);
        }
    }
}

static void conv3x3_relu_forward_padded(const float *pad, int ic, int h, int w,
                                        const float *weight, const float *bias,
                                        int oc, float *z, float *a)
{
    int ph = h + 2;
    int pw = w + 2;
    for (int o = 0; o < oc; o++) {
        const float *wo = weight + (size_t)o * (size_t)ic * 9u;
        float b = bias[o];
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                float sum = b;
                for (int c = 0; c < ic; c++) {
                    const float *pc = pad + ((size_t)c * (size_t)ph + (size_t)y) *
                                                (size_t)pw + (size_t)x;
                    const float *wc = wo + (size_t)c * 9u;
                    sum += pc[0] * wc[0] + pc[1] * wc[1] + pc[2] * wc[2] +
                           pc[pw] * wc[3] + pc[pw + 1] * wc[4] +
                           pc[pw + 2] * wc[5] + pc[2 * pw] * wc[6] +
                           pc[2 * pw + 1] * wc[7] + pc[2 * pw + 2] * wc[8];
                }
                size_t idx = ((size_t)o * (size_t)h + (size_t)y) * (size_t)w +
                             (size_t)x;
                if (z != NULL) {
                    z[idx] = sum;
                }
                if (a != NULL) {
                    a[idx] = sum > 0.0f ? sum : 0.0f;
                }
            }
        }
    }
}

/* pad_dx must be non-NULL whenever dx is non-NULL; it is used as scratch of
 * size ic*(h+2)*(w+2). pad and pad_dx must not alias. */
static void conv3x3_relu_backward_padded(const float *pad, int ic, int h, int w,
                                         const float *weight, const float *z,
                                         const float *da, int oc,
                                         float *dx, float *dw, float *db,
                                         float *pad_dx)
{
    int ph = h + 2;
    int pw = w + 2;
    if (dx != NULL && pad_dx != NULL) {
        memset(pad_dx, 0,
               sizeof(float) * (size_t)ic * (size_t)ph * (size_t)pw);
    }
    int want_dx = (dx != NULL && pad_dx != NULL);
    for (int o = 0; o < oc; o++) {
        const float *wo = weight + (size_t)o * (size_t)ic * 9u;
        float *dwo = dw + (size_t)o * (size_t)ic * 9u;
        float db_acc = 0.0f;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                size_t idx = ((size_t)o * (size_t)h + (size_t)y) * (size_t)w +
                             (size_t)x;
                if (z != NULL && z[idx] <= 0.0f) {
                    continue;
                }
                float d = da[idx];
                if (d == 0.0f) {
                    continue;
                }
                db_acc += d;
                for (int c = 0; c < ic; c++) {
                    const float *pc = pad + ((size_t)c * (size_t)ph + (size_t)y) *
                                                (size_t)pw + (size_t)x;
                    float *wcp = dwo + (size_t)c * 9u;
                    wcp[0] += d * pc[0];
                    wcp[1] += d * pc[1];
                    wcp[2] += d * pc[2];
                    wcp[3] += d * pc[pw];
                    wcp[4] += d * pc[pw + 1];
                    wcp[5] += d * pc[pw + 2];
                    wcp[6] += d * pc[2 * pw];
                    wcp[7] += d * pc[2 * pw + 1];
                    wcp[8] += d * pc[2 * pw + 2];
                    if (want_dx) {
                        const float *wc = wo + (size_t)c * 9u;
                        float *dxc = pad_dx + ((size_t)c * (size_t)ph + (size_t)y) *
                                                   (size_t)pw + (size_t)x;
                        dxc[0] += d * wc[0];
                        dxc[1] += d * wc[1];
                        dxc[2] += d * wc[2];
                        dxc[pw] += d * wc[3];
                        dxc[pw + 1] += d * wc[4];
                        dxc[pw + 2] += d * wc[5];
                        dxc[2 * pw] += d * wc[6];
                        dxc[2 * pw + 1] += d * wc[7];
                        dxc[2 * pw + 2] += d * wc[8];
                    }
                }
            }
        }
        db[o] += db_acc;
    }
    if (want_dx) {
        for (int c = 0; c < ic; c++) {
            for (int y = 0; y < h; y++) {
                memcpy(dx + ((size_t)c * (size_t)h + (size_t)y) * (size_t)w,
                       pad_dx + ((size_t)c * (size_t)ph + (size_t)(y + 1)) *
                                    (size_t)pw + 1,
                       sizeof(float) * (size_t)w);
            }
        }
    }
}

void conv3x3_relu_forward(const float *x, int ic, int h, int w,
                          const float *weight, const float *bias, int oc,
                          float *z, float *a)
{
    size_t padlen = (size_t)ic * (size_t)(h + 2) * (size_t)(w + 2);
    float *pad = malloc(sizeof(float) * padlen);
    if (pad == NULL) {
        return;
    }
    pad_input(x, ic, h, w, pad);
    conv3x3_relu_forward_padded(pad, ic, h, w, weight, bias, oc, z, a);
    free(pad);
}

void conv3x3_relu_backward(const float *x, int ic, int h, int w,
                           const float *weight, const float *z,
                           const float *da, int oc,
                           float *dx, float *dw, float *db)
{
    size_t padlen = (size_t)ic * (size_t)(h + 2) * (size_t)(w + 2);
    float *pad = malloc(sizeof(float) * padlen);
    float *pad_dx = NULL;
    if (pad == NULL) {
        return;
    }
    if (dx != NULL) {
        pad_dx = malloc(sizeof(float) * padlen);
        if (pad_dx == NULL) {
            free(pad);
            return;
        }
    }
    pad_input(x, ic, h, w, pad);
    conv3x3_relu_backward_padded(pad, ic, h, w, weight, z, da, oc,
                                 dx, dw, db, pad_dx);
    free(pad_dx);
    free(pad);
}

void maxpool2x2_forward(const float *x, int c, int h, int w,
                        float *out, uint8_t *arg)
{
    int oh = h / 2;
    int ow = w / 2;
    for (int ch = 0; ch < c; ch++) {
        const float *in = x + (size_t)ch * (size_t)h * (size_t)w;
        float *o = out + (size_t)ch * (size_t)oh * (size_t)ow;
        uint8_t *a = arg + (size_t)ch * (size_t)oh * (size_t)ow;
        for (int y = 0; y < oh; y++) {
            for (int xx = 0; xx < ow; xx++) {
                const float *q = in + (size_t)(2 * y) * (size_t)w + (size_t)(2 * xx);
                float v0 = q[0];
                float v1 = q[1];
                float v2 = q[w];
                float v3 = q[w + 1];
                float best = v0;
                uint8_t bi = 0;
                if (v1 > best) {
                    best = v1;
                    bi = 1;
                }
                if (v2 > best) {
                    best = v2;
                    bi = 2;
                }
                if (v3 > best) {
                    best = v3;
                    bi = 3;
                }
                o[(size_t)y * (size_t)ow + (size_t)xx] = best;
                a[(size_t)y * (size_t)ow + (size_t)xx] = bi;
            }
        }
    }
}

void maxpool2x2_backward(const float *dout, int c, int h, int w,
                         const uint8_t *arg, float *dx)
{
    int oh = h / 2;
    int ow = w / 2;
    memset(dx, 0, sizeof(float) * (size_t)c * (size_t)h * (size_t)w);
    for (int ch = 0; ch < c; ch++) {
        const float *d = dout + (size_t)ch * (size_t)oh * (size_t)ow;
        const uint8_t *a = arg + (size_t)ch * (size_t)oh * (size_t)ow;
        float *out = dx + (size_t)ch * (size_t)h * (size_t)w;
        for (int y = 0; y < oh; y++) {
            for (int xx = 0; xx < ow; xx++) {
                uint8_t k = a[(size_t)y * (size_t)ow + (size_t)xx];
                size_t oy = (size_t)(2 * y) + (size_t)(k >> 1);
                size_t ox = (size_t)(2 * xx) + (size_t)(k & 1u);
                out[oy * (size_t)w + ox] += d[(size_t)y * (size_t)ow + (size_t)xx];
            }
        }
    }
}

void dense_forward(const float *x, int in, const float *weight,
                   const float *bias, int out, float *z, float *a, int relu)
{
    for (int o = 0; o < out; o++) {
        const float *wo = weight + (size_t)o * (size_t)in;
        float sum = bias[o];
        for (int i = 0; i < in; i++) {
            sum += wo[i] * x[i];
        }
        if (z != NULL) {
            z[o] = sum;
        }
        float av = relu && sum <= 0.0f ? 0.0f : sum;
        if (a != NULL) {
            a[o] = av;
        }
    }
}

void dense_backward(const float *x, int in, const float *weight, int out,
                    const float *z, const float *da, float *dx,
                    float *dw, float *db, int relu)
{
    if (out > CNN_MAX_HIDDEN) {
        return;
    }
    if (dx != NULL) {
        memset(dx, 0, sizeof(float) * (size_t)in);
    }
    for (int o = 0; o < out; o++) {
        float d = da[o];
        if (relu && z[o] <= 0.0f) {
            d = 0.0f;
        }
        db[o] += d;
        float *dwo = dw + (size_t)o * (size_t)in;
        const float *wo = weight + (size_t)o * (size_t)in;
        for (int i = 0; i < in; i++) {
            dwo[i] += d * x[i];
        }
        if (dx != NULL && d != 0.0f) {
            for (int i = 0; i < in; i++) {
                dx[i] += wo[i] * d;
            }
        }
    }
}

void softmax_forward(const float *logits, int n, float *probs)
{
    float mx = logits[0];
    for (int i = 1; i < n; i++) {
        if (logits[i] > mx) {
            mx = logits[i];
        }
    }
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = expf(logits[i] - mx);
        probs[i] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) {
        probs[i] *= inv;
    }
}

float softmax_cross_entropy(const float *logits, int n, int label,
                            float *probs)
{
    softmax_forward(logits, n, probs);
    if (label < 0 || label >= n) {
        return 0.0f;
    }
    float p = probs[label];
    if (p < 1e-30f) {
        p = 1e-30f;
    }
    return -logf(p);
}

void softmax_cross_entropy_backward(const float *probs, int n, int label,
                                    float *dlogits)
{
    for (int i = 0; i < n; i++) {
        dlogits[i] = probs[i] - (i == label ? 1.0f : 0.0f);
    }
}

/* ================================================================== */
/* Architecture, allocation, initialisation                           */
/* ================================================================== */

size_t cnn_param_count(int c1, int c2, int hidden)
{
    uint64_t n = (uint64_t)c1 * 9u + (uint64_t)c1;
    n += (uint64_t)c2 * (uint64_t)c1 * 9u + (uint64_t)c2;
    n += (uint64_t)hidden * (uint64_t)c2 * 49u + (uint64_t)hidden;
    n += (uint64_t)CNN_CLASSES * (uint64_t)hidden + (uint64_t)CNN_CLASSES;
    return (size_t)n;
}

static int arch_valid(int c1, int c2, int hidden)
{
    return c1 >= 1 && c1 <= CNN_MAX_C1 && c2 >= 1 && c2 <= CNN_MAX_C2 &&
           hidden >= 1 && hidden <= CNN_MAX_HIDDEN;
}

static void compute_offsets(Cnn *m)
{
    size_t off = 0;
    m->off_w1 = off;
    off += (size_t)m->c1 * 9u;
    m->off_b1 = off;
    off += (size_t)m->c1;
    m->off_w2 = off;
    off += (size_t)m->c2 * (size_t)m->c1 * 9u;
    m->off_b2 = off;
    off += (size_t)m->c2;
    m->off_wd1 = off;
    off += (size_t)m->hidden * (size_t)m->c2 * 49u;
    m->off_bd1 = off;
    off += (size_t)m->hidden;
    m->off_wd2 = off;
    off += (size_t)CNN_CLASSES * (size_t)m->hidden;
    m->off_bd2 = off;
    off += (size_t)CNN_CLASSES;
    m->n_params = off;
}

static Cnn *cnn_alloc(int c1, int c2, int hidden, char *err, size_t errsz)
{
    if (!arch_valid(c1, c2, hidden)) {
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "invalid architecture (%d,%d,%d)", c1, c2,
                     hidden);
        }
        return NULL;
    }
    Cnn *m = calloc(1, sizeof(*m));
    if (m == NULL) {
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "out of memory");
        }
        return NULL;
    }
    m->c1 = c1;
    m->c2 = c2;
    m->hidden = hidden;
    compute_offsets(m);
    if (m->n_params > CNN_MAX_PARAMS) {
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "model too large");
        }
        free(m);
        return NULL;
    }
    m->params = calloc(m->n_params, sizeof(float));
    m->grad = calloc(m->n_params, sizeof(float));
    m->adam_m = calloc(m->n_params, sizeof(float));
    m->adam_v = calloc(m->n_params, sizeof(float));
    if (m->params == NULL || m->grad == NULL || m->adam_m == NULL ||
        m->adam_v == NULL) {
        cnn_free(m);
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "out of memory");
        }
        return NULL;
    }
    return m;
}

static void he_init_layer(Rng *rng, float *w, size_t count, int fan_in)
{
    float std = sqrtf(2.0f / (float)fan_in);
    for (size_t i = 0; i < count; i++) {
        w[i] = rng_normal(rng) * std;
    }
}

Cnn *cnn_create(int c1, int c2, int hidden, uint64_t seed,
                char *err, size_t errsz)
{
    Cnn *m = cnn_alloc(c1, c2, hidden, err, errsz);
    if (m == NULL) {
        return NULL;
    }
    Rng rng;
    rng_seed(&rng, seed, 0x4D4E495354ULL);
    he_init_layer(&rng, m->params + m->off_w1, (size_t)c1 * 9u, 9);
    he_init_layer(&rng, m->params + m->off_w2, (size_t)c2 * (size_t)c1 * 9u,
                  c1 * 9);
    he_init_layer(&rng, m->params + m->off_wd1,
                  (size_t)hidden * (size_t)c2 * 49u, c2 * 49);
    he_init_layer(&rng, m->params + m->off_wd2,
                  (size_t)CNN_CLASSES * (size_t)hidden, hidden);
    /* Biases stay zero (calloc). */
    m->seed = (uint32_t)seed;
    m->batch_size = 64;
    m->lr = 0.001f;
    m->trained_epochs = 0;
    m->adam_t = 0;
    return m;
}

void cnn_free(Cnn *m)
{
    if (m == NULL) {
        return;
    }
    free(m->params);
    free(m->grad);
    free(m->adam_m);
    free(m->adam_v);
    free(m);
}

void cnn_zero_grad(Cnn *m)
{
    if (m != NULL) {
        memset(m->grad, 0, sizeof(float) * m->n_params);
    }
}

/* ================================================================== */
/* Workspace                                                          */
/* ================================================================== */

struct CnnWorkspace {
    float *z1, *a1, *p1;
    uint8_t *arg1;
    float *z2, *a2, *p2;
    uint8_t *arg2;
    float *zh, *ah;
    float *logits, *probs;
    float *da1, *dp1, *da2, *dp2, *dzh;
    float *buf_a, *buf_b;
};

CnnWorkspace *cnn_workspace_create(const Cnn *m)
{
    if (m == NULL) {
        return NULL;
    }
    CnnWorkspace *ws = calloc(1, sizeof(*ws));
    if (ws == NULL) {
        return NULL;
    }
    size_t c1 = (size_t)m->c1;
    size_t c2 = (size_t)m->c2;
    size_t hid = (size_t)m->hidden;
    size_t scratch = 30u * 30u;
    if (c1 * 16u * 16u > scratch) {
        scratch = c1 * 16u * 16u;
    }
#define WS_F(field, count)                                                     \
    do {                                                                       \
        ws->field = malloc(sizeof(float) * (size_t)(count));                  \
        if (ws->field == NULL) {                                               \
            cnn_workspace_free(ws);                                            \
            return NULL;                                                       \
        }                                                                      \
    } while (0)
#define WS_U8(field, count)                                                    \
    do {                                                                       \
        ws->field = malloc((size_t)(count));                                   \
        if (ws->field == NULL) {                                               \
            cnn_workspace_free(ws);                                            \
            return NULL;                                                       \
        }                                                                      \
    } while (0)
    WS_F(z1, c1 * CNN_IN);
    WS_F(a1, c1 * CNN_IN);
    WS_F(p1, c1 * 14u * 14u);
    WS_U8(arg1, c1 * 14u * 14u);
    WS_F(z2, c2 * 14u * 14u);
    WS_F(a2, c2 * 14u * 14u);
    WS_F(p2, c2 * 7u * 7u);
    WS_U8(arg2, c2 * 7u * 7u);
    WS_F(zh, hid);
    WS_F(ah, hid);
    WS_F(logits, CNN_CLASSES);
    WS_F(probs, CNN_CLASSES);
    WS_F(da1, c1 * CNN_IN);
    WS_F(dp1, c1 * 14u * 14u);
    WS_F(da2, c2 * 14u * 14u);
    WS_F(dp2, c2 * 7u * 7u);
    WS_F(dzh, hid);
    WS_F(buf_a, scratch);
    WS_F(buf_b, scratch);
#undef WS_F
#undef WS_U8
    return ws;
}

void cnn_workspace_free(CnnWorkspace *ws)
{
    if (ws == NULL) {
        return;
    }
    free(ws->z1);
    free(ws->a1);
    free(ws->p1);
    free(ws->arg1);
    free(ws->z2);
    free(ws->a2);
    free(ws->p2);
    free(ws->arg2);
    free(ws->zh);
    free(ws->ah);
    free(ws->logits);
    free(ws->probs);
    free(ws->da1);
    free(ws->dp1);
    free(ws->da2);
    free(ws->dp2);
    free(ws->dzh);
    free(ws->buf_a);
    free(ws->buf_b);
    free(ws);
}

/* ================================================================== */
/* Forward / backward                                                 */
/* ================================================================== */

void cnn_forward(const Cnn *m, const float *x, CnnWorkspace *ws)
{
    const float *w1 = m->params + m->off_w1;
    const float *b1 = m->params + m->off_b1;
    const float *w2 = m->params + m->off_w2;
    const float *b2 = m->params + m->off_b2;
    const float *wd1 = m->params + m->off_wd1;
    const float *bd1 = m->params + m->off_bd1;
    const float *wd2 = m->params + m->off_wd2;
    const float *bd2 = m->params + m->off_bd2;

    pad_input(x, 1, CNN_SIDE, CNN_SIDE, ws->buf_a);
    conv3x3_relu_forward_padded(ws->buf_a, 1, CNN_SIDE, CNN_SIDE, w1, b1,
                                m->c1, ws->z1, ws->a1);
    maxpool2x2_forward(ws->a1, m->c1, 28, 28, ws->p1, ws->arg1);
    pad_input(ws->p1, m->c1, 14, 14, ws->buf_b);
    conv3x3_relu_forward_padded(ws->buf_b, m->c1, 14, 14, w2, b2, m->c2,
                                ws->z2, ws->a2);
    maxpool2x2_forward(ws->a2, m->c2, 14, 14, ws->p2, ws->arg2);
    dense_forward(ws->p2, m->c2 * 49, wd1, bd1, m->hidden, ws->zh, ws->ah, 1);
    /* relu == 0: a (ws->probs) temporarily holds the raw logits. */
    dense_forward(ws->ah, m->hidden, wd2, bd2, CNN_CLASSES, ws->logits,
                  ws->probs, 0);
}

float cnn_loss_sample(const Cnn *m, const float *x, int label,
                      CnnWorkspace *ws)
{
    cnn_forward(m, x, ws);
    return softmax_cross_entropy(ws->logits, CNN_CLASSES, label, ws->probs);
}

void cnn_backward(const Cnn *m, const float *x, int label,
                  CnnWorkspace *ws, float *grad)
{
    if (x == NULL || ws == NULL || grad == NULL || label < 0 ||
        label >= CNN_CLASSES) {
        return;
    }
    const float *w1 = m->params + m->off_w1;
    const float *w2 = m->params + m->off_w2;
    const float *wd1 = m->params + m->off_wd1;
    const float *wd2 = m->params + m->off_wd2;

    float dlogits[CNN_CLASSES];
    softmax_cross_entropy_backward(ws->probs, CNN_CLASSES, label, dlogits);

    /* Dense 2 (no ReLU). */
    dense_backward(ws->ah, m->hidden, wd2, CNN_CLASSES, ws->logits, dlogits,
                   ws->dzh, grad + m->off_wd2, grad + m->off_bd2, 0);
    /* Dense 1 (ReLU). */
    dense_backward(ws->p2, m->c2 * 49, wd1, m->hidden, ws->zh, ws->dzh,
                   ws->dp2, grad + m->off_wd1, grad + m->off_bd1, 1);
    /* Pool 2 -> conv 2 (into p1). */
    maxpool2x2_backward(ws->dp2, m->c2, 14, 14, ws->arg2, ws->da2);
    pad_input(ws->p1, m->c1, 14, 14, ws->buf_b);
    conv3x3_relu_backward_padded(ws->buf_b, m->c1, 14, 14, w2, ws->z2,
                                 ws->da2, m->c2, ws->dp1, grad + m->off_w2,
                                 grad + m->off_b2, ws->buf_a);
    /* Pool 1 -> conv 1 (input gradient is not needed). */
    maxpool2x2_backward(ws->dp1, m->c1, 28, 28, ws->arg1, ws->da1);
    pad_input(x, 1, CNN_SIDE, CNN_SIDE, ws->buf_a);
    conv3x3_relu_backward_padded(ws->buf_a, 1, CNN_SIDE, CNN_SIDE, w1, ws->z1,
                                 ws->da1, m->c1, NULL, grad + m->off_w1,
                                 grad + m->off_b1, NULL);
}

int cnn_predict_ws(const Cnn *m, const float *x, CnnWorkspace *ws,
                   float probs[CNN_CLASSES])
{
    cnn_forward(m, x, ws);
    softmax_forward(ws->logits, CNN_CLASSES, probs);
    int best = 0;
    for (int i = 1; i < CNN_CLASSES; i++) {
        if (probs[i] > probs[best]) {
            best = i;
        }
    }
    return best;
}

int cnn_predict(const Cnn *m, const float *x, float probs[CNN_CLASSES])
{
    CnnWorkspace *ws = cnn_workspace_create(m);
    if (ws == NULL) {
        return -1;
    }
    int r = cnn_predict_ws(m, x, ws, probs);
    cnn_workspace_free(ws);
    return r;
}

/* ================================================================== */
/* Adam and training                                                  */
/* ================================================================== */

void cnn_adam_step(Cnn *m, float lr, int batch_size)
{
    if (m == NULL || batch_size <= 0) {
        return;
    }
    const float beta1 = 0.9f;
    const float beta2 = 0.999f;
    const float eps = 1e-8f;
    m->adam_t++;
    float bc1 = 1.0f - powf(beta1, (float)m->adam_t);
    float bc2 = 1.0f - powf(beta2, (float)m->adam_t);
    float inv_n = 1.0f / (float)batch_size;
    size_t n = m->n_params;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < n; i++) {
        float g = m->grad[i] * inv_n;
        float mi = beta1 * m->adam_m[i] + (1.0f - beta1) * g;
        float vi = beta2 * m->adam_v[i] + (1.0f - beta2) * g * g;
        m->adam_m[i] = mi;
        m->adam_v[i] = vi;
        float mhat = mi / bc1;
        float vhat = vi / bc2;
        m->params[i] -= lr * mhat / (sqrtf(vhat) + eps);
    }
}

int cnn_num_threads(void)
{
#ifdef _OPENMP
    int n = omp_get_max_threads();
    return n > 0 ? n : 1;
#else
    return 1;
#endif
}

struct CnnTrainer {
    int nthreads;
    size_t n_params;
    CnnWorkspace **ws;
    float *grad_pool;
    double *losses;
    int *corrects;
};

CnnTrainer *cnn_trainer_create(const Cnn *m, int num_threads)
{
    if (m == NULL) {
        return NULL;
    }
    int nt = num_threads < 1 ? 1 : num_threads;
#ifndef _OPENMP
    nt = 1; /* the loop falls back to serial execution */
#else
    if (nt > 256) {
        nt = 256;
    }
#endif
    CnnTrainer *t = calloc(1, sizeof(*t));
    if (t == NULL) {
        return NULL;
    }
    t->nthreads = nt;
    t->n_params = m->n_params;
    t->ws = calloc((size_t)nt, sizeof(*t->ws));
    t->grad_pool = malloc(sizeof(float) * (size_t)nt * m->n_params);
    t->losses = calloc((size_t)nt, sizeof(*t->losses));
    t->corrects = calloc((size_t)nt, sizeof(*t->corrects));
    if (t->ws == NULL || t->grad_pool == NULL || t->losses == NULL ||
        t->corrects == NULL) {
        cnn_trainer_free(t);
        return NULL;
    }
    for (int k = 0; k < nt; k++) {
        t->ws[k] = cnn_workspace_create(m);
        if (t->ws[k] == NULL) {
            cnn_trainer_free(t);
            return NULL;
        }
    }
    return t;
}

void cnn_trainer_free(CnnTrainer *t)
{
    if (t == NULL) {
        return;
    }
    if (t->ws != NULL) {
        for (int k = 0; k < t->nthreads; k++) {
            cnn_workspace_free(t->ws[k]);
        }
    }
    free(t->ws);
    free(t->grad_pool);
    free(t->losses);
    free(t->corrects);
    free(t);
}

void cnn_train_batch(CnnTrainer *t, Cnn *m, const float *x,
                     const uint8_t *labels, int n, float lr,
                     double *loss_out, int *correct_out)
{
    if (t == NULL || m == NULL || x == NULL || labels == NULL || n <= 0 ||
        m->n_params != t->n_params) {
        if (loss_out != NULL) {
            *loss_out = 0.0;
        }
        if (correct_out != NULL) {
            *correct_out = 0;
        }
        return;
    }
    int nt = t->nthreads;
    size_t np = m->n_params;
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        float *g = t->grad_pool + (size_t)tid * np;
        memset(g, 0, sizeof(float) * np);
        CnnWorkspace *ws = t->ws[tid];
        double loss = 0.0;
        int correct = 0;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; i++) {
            const float *xi = x + (size_t)i * (size_t)CNN_IN;
            int lab = (int)labels[i];
            cnn_forward(m, xi, ws);
            loss += (double)softmax_cross_entropy(ws->logits, CNN_CLASSES, lab,
                                                  ws->probs);
            int pred = 0;
            for (int k = 1; k < CNN_CLASSES; k++) {
                if (ws->probs[k] > ws->probs[pred]) {
                    pred = k;
                }
            }
            if (pred == lab) {
                correct++;
            }
            cnn_backward(m, xi, lab, ws, g);
        }
        t->losses[tid] = loss;
        t->corrects[tid] = correct;
#ifdef _OPENMP
#pragma omp barrier
#pragma omp for schedule(static)
#endif
        for (size_t p = 0; p < np; p++) {
            float s = 0.0f;
            for (int k = 0; k < nt; k++) {
                s += t->grad_pool[(size_t)k * np + p];
            }
            m->grad[p] = s;
        }
    }
    double loss_sum = 0.0;
    int correct_sum = 0;
    for (int k = 0; k < nt; k++) {
        loss_sum += t->losses[k];
        correct_sum += t->corrects[k];
    }
    if (loss_out != NULL) {
        *loss_out = loss_sum / (double)n;
    }
    if (correct_out != NULL) {
        *correct_out = correct_sum;
    }
    cnn_adam_step(m, lr, n);
}

/* ================================================================== */
/* Evaluation                                                         */
/* ================================================================== */

typedef struct {
    double loss;
    int confusion[CNN_CLASSES][CNN_CLASSES];
} EvalLocal;

void cnn_evaluate(const Cnn *m, const float *images, int n_images,
                  const uint8_t *labels, int limit, int num_threads,
                  CnnEvalStats *stats)
{
    memset(stats, 0, sizeof(*stats));
    if (m == NULL || images == NULL || labels == NULL || n_images <= 0) {
        return;
    }
    int n = n_images;
    if (limit > 0 && limit < n) {
        n = limit;
    }
    int nt = num_threads < 1 ? 1 : num_threads;
#ifndef _OPENMP
    nt = 1;
#endif
    if (nt > n) {
        nt = n;
    }
    CnnWorkspace **ws = calloc((size_t)nt, sizeof(*ws));
    EvalLocal *loc = calloc((size_t)nt, sizeof(*loc));
    if (ws == NULL || loc == NULL) {
        free(ws);
        free(loc);
        return;
    }
    for (int k = 0; k < nt; k++) {
        ws[k] = cnn_workspace_create(m);
        if (ws[k] == NULL) {
            for (int j = 0; j < k; j++) {
                cnn_workspace_free(ws[j]);
            }
            free(ws);
            free(loc);
            return;
        }
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        CnnWorkspace *w = ws[tid];
        double loss = 0.0;
        int conf[CNN_CLASSES][CNN_CLASSES];
        memset(conf, 0, sizeof(conf));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; i++) {
            const float *xi = images + (size_t)i * (size_t)CNN_IN;
            int lab = (int)labels[i];
            cnn_forward(m, xi, w);
            if (lab < 0 || lab >= CNN_CLASSES) {
                continue;
            }
            loss += (double)softmax_cross_entropy(w->logits, CNN_CLASSES, lab,
                                                  w->probs);
            int pred = 0;
            for (int k = 1; k < CNN_CLASSES; k++) {
                if (w->probs[k] > w->probs[pred]) {
                    pred = k;
                }
            }
            conf[lab][pred]++;
        }
        loc[tid].loss = loss;
        memcpy(loc[tid].confusion, conf, sizeof(conf));
    }
    double total_loss = 0.0;
    for (int k = 0; k < nt; k++) {
        total_loss += loc[k].loss;
        for (int i = 0; i < CNN_CLASSES; i++) {
            for (int j = 0; j < CNN_CLASSES; j++) {
                stats->confusion[i][j] += loc[k].confusion[i][j];
            }
        }
    }
    for (int i = 0; i < CNN_CLASSES; i++) {
        for (int j = 0; j < CNN_CLASSES; j++) {
            stats->per_digit_total[i] += stats->confusion[i][j];
            if (i == j) {
                stats->per_digit_correct[i] += stats->confusion[i][j];
                stats->correct += stats->confusion[i][j];
            }
            stats->count += stats->confusion[i][j];
        }
    }
    stats->loss = stats->count > 0 ? total_loss / (double)stats->count : 0.0;
    for (int k = 0; k < nt; k++) {
        cnn_workspace_free(ws[k]);
    }
    free(ws);
    free(loc);
}

/* ================================================================== */
/* Serialisation                                                      */
/* ================================================================== */

#define MODEL_MAGIC "MNCNNMDL"
#define MODEL_VERSION 1u
#define MODEL_HEADER_SIZE 64u

static void put_u32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void put_u64(uint8_t *p, uint64_t v)
{
    put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32(p + 4, (uint32_t)(v >> 32));
}

static uint64_t get_u64(const uint8_t *p)
{
    return (uint64_t)get_u32(p) | ((uint64_t)get_u32(p + 4) << 32);
}

static void put_f32(uint8_t *p, float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    put_u32(p, bits);
}

static float get_f32(const uint8_t *p)
{
    uint32_t bits = get_u32(p);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint32_t crc32_bytes(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

static void set_err(char *err, size_t errsz, const char *msg)
{
    if (err != NULL && errsz > 0) {
        snprintf(err, errsz, "%s", msg);
    }
}

int cnn_save(const Cnn *m, const char *path, char *err, size_t errsz)
{
    if (m == NULL || path == NULL || path[0] == '\0') {
        set_err(err, errsz, "invalid save arguments");
        return 0;
    }
    if (m->n_params > CNN_MAX_PARAMS || m->params == NULL) {
        set_err(err, errsz, "invalid model");
        return 0;
    }
    size_t payload_len = m->n_params * 4u;
    uint8_t *buf = malloc(MODEL_HEADER_SIZE + payload_len);
    if (buf == NULL) {
        set_err(err, errsz, "out of memory");
        return 0;
    }
    uint8_t *payload = buf + MODEL_HEADER_SIZE;
    for (size_t i = 0; i < m->n_params; i++) {
        put_f32(payload + i * 4u, m->params[i]);
    }
    memset(buf, 0, MODEL_HEADER_SIZE);
    memcpy(buf, MODEL_MAGIC, 8);
    put_u32(buf + 8, MODEL_VERSION);
    put_u32(buf + 12, (uint32_t)m->c1);
    put_u32(buf + 16, (uint32_t)m->c2);
    put_u32(buf + 20, (uint32_t)m->hidden);
    put_u32(buf + 24, (uint32_t)CNN_SIDE);
    put_u32(buf + 28, (uint32_t)CNN_SIDE);
    put_u32(buf + 32, (uint32_t)CNN_CLASSES);
    put_u32(buf + 36, m->trained_epochs);
    put_u32(buf + 40, m->batch_size);
    put_u32(buf + 44, m->seed);
    put_f32(buf + 48, m->lr);
    put_u32(buf + 52, crc32_bytes(payload, payload_len));
    put_u64(buf + 56, (uint64_t)m->n_params);

    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "cannot open '%s' for writing", path);
        }
        free(buf);
        return 0;
    }
    size_t total = MODEL_HEADER_SIZE + payload_len;
    size_t wrote = fwrite(buf, 1, total, f);
    int close_ok = (fclose(f) == 0);
    free(buf);
    if (wrote != total || !close_ok) {
        remove(path);
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "failed writing '%s'", path);
        }
        return 0;
    }
    return 1;
}

Cnn *cnn_load(const char *path, char *err, size_t errsz)
{
    if (path == NULL || path[0] == '\0') {
        set_err(err, errsz, "empty model path");
        return NULL;
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        if (err != NULL && errsz > 0) {
            snprintf(err, errsz, "cannot open model '%s'", path);
        }
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        set_err(err, errsz, "cannot seek model file");
        fclose(f);
        return NULL;
    }
    long end = ftell(f);
    if (end < 0) {
        set_err(err, errsz, "cannot size model file");
        fclose(f);
        return NULL;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        set_err(err, errsz, "cannot seek model file");
        fclose(f);
        return NULL;
    }
    size_t len = (size_t)end;
    if (len < MODEL_HEADER_SIZE) {
        set_err(err, errsz, "truncated model file (missing header)");
        fclose(f);
        return NULL;
    }
    uint8_t *buf = malloc(len);
    if (buf == NULL) {
        set_err(err, errsz, "out of memory");
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, len, f) != len) {
        set_err(err, errsz, "short read on model file");
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);

    Cnn *m = NULL;
    char local_err[128];
    local_err[0] = '\0';
    if (memcmp(buf, MODEL_MAGIC, 8) != 0) {
        set_err(local_err, sizeof(local_err), "bad model magic");
        goto fail;
    }
    uint32_t version = get_u32(buf + 8);
    if (version != MODEL_VERSION) {
        snprintf(local_err, sizeof(local_err),
                 "unsupported model version %u", (unsigned)version);
        goto fail;
    }
    uint32_t c1 = get_u32(buf + 12);
    uint32_t c2 = get_u32(buf + 16);
    uint32_t hidden = get_u32(buf + 20);
    uint32_t in_h = get_u32(buf + 24);
    uint32_t in_w = get_u32(buf + 28);
    uint32_t classes = get_u32(buf + 32);
    uint32_t epochs = get_u32(buf + 36);
    uint32_t batch = get_u32(buf + 40);
    uint32_t seed = get_u32(buf + 44);
    float lr = get_f32(buf + 48);
    uint32_t crc = get_u32(buf + 52);
    uint64_t n_params = get_u64(buf + 56);

    if (!arch_valid((int)c1, (int)c2, (int)hidden)) {
        set_err(local_err, sizeof(local_err), "invalid architecture in model");
        goto fail;
    }
    if (in_h != (uint32_t)CNN_SIDE || in_w != (uint32_t)CNN_SIDE ||
        classes != (uint32_t)CNN_CLASSES) {
        set_err(local_err, sizeof(local_err),
                "model input/class shape mismatch");
        goto fail;
    }
    uint64_t expected = (uint64_t)cnn_param_count((int)c1, (int)c2, (int)hidden);
    if (n_params != expected || n_params > CNN_MAX_PARAMS) {
        set_err(local_err, sizeof(local_err), "model parameter count mismatch");
        goto fail;
    }
    uint64_t payload_len = n_params * 4u;
    if (payload_len > (uint64_t)(SIZE_MAX - MODEL_HEADER_SIZE) ||
        (uint64_t)len != (uint64_t)MODEL_HEADER_SIZE + payload_len) {
        set_err(local_err, sizeof(local_err),
                "model file size does not match parameter count");
        goto fail;
    }
    if (crc32_bytes(buf + MODEL_HEADER_SIZE, (size_t)payload_len) != crc) {
        set_err(local_err, sizeof(local_err), "model checksum mismatch");
        goto fail;
    }
    m = cnn_alloc((int)c1, (int)c2, (int)hidden, local_err,
                  sizeof(local_err));
    if (m == NULL) {
        goto fail;
    }
    for (size_t i = 0; i < m->n_params; i++) {
        float v = get_f32(buf + MODEL_HEADER_SIZE + i * 4u);
        if (!isfinite(v)) {
            set_err(local_err, sizeof(local_err),
                    "non-finite weight in model");
            goto fail;
        }
        m->params[i] = v;
    }
    m->trained_epochs = epochs;
    m->batch_size = batch;
    m->seed = seed;
    m->lr = lr;
    m->adam_t = 0;
    free(buf);
    return m;

fail:
    free(buf);
    cnn_free(m);
    if (err != NULL && errsz > 0) {
        snprintf(err, errsz, "%s: %s", path, local_err);
    }
    return NULL;
}
