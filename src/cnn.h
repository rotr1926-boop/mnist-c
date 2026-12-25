/*
 * Tiny LeNet-style CNN implemented from scratch in C11.
 *
 * Architecture (fixed spatial layout, configurable widths):
 *   input 1x28x28  (normalised to [0,1])
 *   conv1: c1 filters 3x3, same padding, ReLU   -> c1 x 28 x 28
 *   maxpool 2x2 (stride 2)                      -> c1 x 14 x 14
 *   conv2: c2 filters 3x3, same padding, ReLU   -> c2 x 14 x 14
 *   maxpool 2x2 (stride 2)                      -> c2 x 7 x 7
 *   dense1: hidden units, ReLU                  -> hidden
 *   dense2: 10 logits + softmax cross-entropy
 */
#ifndef MNISTC_CNN_H
#define MNISTC_CNN_H

#include <stddef.h>
#include <stdint.h>

#define CNN_SIDE 28
#define CNN_IN (CNN_SIDE * CNN_SIDE)
#define CNN_CLASSES 10

#define CNN_MAX_C1 32
#define CNN_MAX_C2 64
#define CNN_MAX_HIDDEN 512
#define CNN_MAX_PARAMS 10000000u

typedef struct {
    int c1, c2, hidden;
    size_t off_w1, off_b1;
    size_t off_w2, off_b2;
    size_t off_wd1, off_bd1;
    size_t off_wd2, off_bd2;
    size_t n_params;

    /* All weights live in one contiguous buffer; gradients and Adam moments
     * mirror it. */
    float *params;
    float *grad;
    float *adam_m;
    float *adam_v;
    long adam_t;

    /* Metadata stored in the model file. */
    uint32_t trained_epochs;
    uint32_t batch_size;
    uint32_t seed;
    float lr;
} Cnn;

typedef struct CnnWorkspace CnnWorkspace;
typedef struct CnnTrainer CnnTrainer;

typedef struct {
    double loss;
    int count;
    int correct;
    int per_digit_total[CNN_CLASSES];
    int per_digit_correct[CNN_CLASSES];
    int confusion[CNN_CLASSES][CNN_CLASSES]; /* [true][predicted] */
} CnnEvalStats;

/* ------------------------------------------------------------------ */
/* Layer primitives (exposed for unit tests and reuse)                */
/* ------------------------------------------------------------------ */

/* 3x3 convolution with stride 1, zero padding 1 ("same"), then ReLU.
 * x: [ic][h][w], weight: [oc][ic][3][3], bias: [oc].
 * z: [oc][h][w] pre-activation (may be NULL), a: [oc][h][w] post-ReLU. */
void conv3x3_relu_forward(const float *x, int ic, int h, int w,
                          const float *weight, const float *bias, int oc,
                          float *z, float *a);
/* Backward for the same layer. z is the pre-activation saved by forward,
 * da is the gradient wrt the post-ReLU output. dx is overwritten (may be
 * NULL); dw and db are accumulated into (caller zeroes them). */
void conv3x3_relu_backward(const float *x, int ic, int h, int w,
                           const float *weight, const float *z,
                           const float *da, int oc,
                           float *dx, float *dw, float *db);

/* Non-overlapping 2x2 max pooling. h and w must be even. arg stores the
 * winning offset (0..3) per output element for backward routing. */
void maxpool2x2_forward(const float *x, int c, int h, int w,
                        float *out, uint8_t *arg);
/* dx is zeroed and filled; dout: [c][h/2][w/2]. */
void maxpool2x2_backward(const float *dout, int c, int h, int w,
                         const uint8_t *arg, float *dx);

/* Fully connected layer. weight: [out][in], bias: [out].
 * relu != 0 applies ReLU; a is always written (a == z when relu == 0). */
void dense_forward(const float *x, int in, const float *weight,
                   const float *bias, int out, float *z, float *a, int relu);
/* dx is overwritten (may be NULL); dw and db are accumulated into.
 * z is the pre-activation saved by forward. */
void dense_backward(const float *x, int in, const float *weight, int out,
                    const float *z, const float *da, float *dx,
                    float *dw, float *db, int relu);

void softmax_forward(const float *logits, int n, float *probs);
/* probs must hold n floats; returns -log(probs[label]). */
float softmax_cross_entropy(const float *logits, int n, int label,
                            float *probs);
/* dlogits = probs - one_hot(label). */
void softmax_cross_entropy_backward(const float *probs, int n, int label,
                                    float *dlogits);

/* ------------------------------------------------------------------ */
/* Model lifecycle                                                    */
/* ------------------------------------------------------------------ */

/* Create a model with He-initialised weights and zeroed Adam state. */
Cnn *cnn_create(int c1, int c2, int hidden, uint64_t seed,
                char *err, size_t errsz);
void cnn_free(Cnn *m);
size_t cnn_param_count(int c1, int c2, int hidden);
void cnn_zero_grad(Cnn *m);

CnnWorkspace *cnn_workspace_create(const Cnn *m);
void cnn_workspace_free(CnnWorkspace *ws);

/* Forward pass; fills ws->logits and intermediate activations. */
void cnn_forward(const Cnn *m, const float *x, CnnWorkspace *ws);
/* Forward + softmax cross-entropy; fills ws->probs. */
float cnn_loss_sample(const Cnn *m, const float *x, int label,
                      CnnWorkspace *ws);
/* Backpropagate one sample. Requires ws to hold the forward pass for the
 * same x, with ws->probs set (cnn_forward + softmax, or cnn_loss_sample).
 * Adds the gradient into grad (caller zeroes it for a fresh gradient). */
void cnn_backward(const Cnn *m, const float *x, int label,
                  CnnWorkspace *ws, float *grad);

/* Softmax probabilities for a single input. Returns argmax digit. */
int cnn_predict(const Cnn *m, const float *x, float probs[CNN_CLASSES]);
int cnn_predict_ws(const Cnn *m, const float *x, CnnWorkspace *ws,
                   float probs[CNN_CLASSES]);

/* Adam update using m->grad; gradients are averaged by batch_size. */
void cnn_adam_step(Cnn *m, float lr, int batch_size);

/* Training context (per-thread workspaces and gradient buffers). */
int cnn_num_threads(void);
CnnTrainer *cnn_trainer_create(const Cnn *m, int num_threads);
void cnn_trainer_free(CnnTrainer *t);
/* Process one batch (x: [n][784] normalised, labels: n bytes), run Adam,
 * and report the mean loss and number of correct predictions. */
void cnn_train_batch(CnnTrainer *t, Cnn *m, const float *x,
                     const uint8_t *labels, int n, float lr,
                     double *loss_out, int *correct_out);

/* Evaluate up to limit images (limit <= 0 means all). labels must be 0..9. */
void cnn_evaluate(const Cnn *m, const float *images, int n_images,
                  const uint8_t *labels, int limit, int num_threads,
                  CnnEvalStats *stats);

/* ------------------------------------------------------------------ */
/* Model serialisation (binary, versioned, CRC32 protected)           */
/* ------------------------------------------------------------------ */
int cnn_save(const Cnn *m, const char *path, char *err, size_t errsz);
Cnn *cnn_load(const char *path, char *err, size_t errsz);

#endif
