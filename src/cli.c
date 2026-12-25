/*
 * mnist-c command line interface: train, eval, predict.
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cnn.h"
#include "idx.h"
#include "pgm.h"
#include "rng.h"
#include "version.h"

#define TRAIN_IMAGES "train-images-idx3-ubyte"
#define TRAIN_LABELS "train-labels-idx1-ubyte"
#define TEST_IMAGES "t10k-images-idx3-ubyte"
#define TEST_LABELS "t10k-labels-idx1-ubyte"

static const char *PROGRAM_USAGE =
    "mnist-c " MNISTC_VERSION
    " - handwritten digit recognition from scratch in C\n"
    "\n"
    "Usage:\n"
    "  mnist-c train   [options]   Train a CNN on IDX data\n"
    "  mnist-c eval    [options]   Evaluate a saved model\n"
    "  mnist-c predict [options]   Classify one image\n"
    "  mnist-c --help | --version\n"
    "\n"
    "Run 'mnist-c <command> --help' for command-specific options.\n";

static const char *TRAIN_USAGE =
    "Usage: mnist-c train [options]\n"
    "\n"
    "Train the CNN with Adam and cross-entropy loss on MNIST IDX files.\n"
    "\n"
    "Options:\n"
    "  --data-dir DIR    Directory with the four raw IDX files (default: data/mnist)\n"
    "  --epochs N        Number of training epochs (default: 8)\n"
    "  --batch-size B    Mini-batch size (default: 64)\n"
    "  --lr X            Adam learning rate (default: 0.001)\n"
    "  --seed S          RNG seed, 0..4294967295 (default: 1234)\n"
    "  --save FILE       Output model path (default: models/mnist-cnn.model)\n"
    "  --train-limit N   Use only the first N training images (0 = all)\n"
    "  --test-limit N    Evaluate on only the first N test images (0 = all)\n"
    "  --quiet           Suppress per-epoch progress output\n"
    "  --help            Show this help\n"
    "\n"
    "Expected files in --data-dir (raw, gunzipped MNIST IDX):\n"
    "  " TRAIN_IMAGES "\n"
    "  " TRAIN_LABELS "\n"
    "  " TEST_IMAGES "\n"
    "  " TEST_LABELS "\n"
    "Test evaluation is skipped if the test files are absent.\n";

static const char *EVAL_USAGE =
    "Usage: mnist-c eval [options]\n"
    "\n"
    "Options:\n"
    "  --model FILE      Model file (default: models/mnist-cnn.model)\n"
    "  --data-dir DIR    Directory with the raw IDX files (default: data/mnist)\n"
    "  --split test|train  Dataset split to evaluate (default: test)\n"
    "  --limit N         Evaluate only the first N images (0 = all)\n"
    "  --confusion       Print the 10x10 confusion matrix\n"
    "  --threads T       Worker threads for evaluation (default: auto)\n"
    "  --help            Show this help\n";

static const char *PREDICT_USAGE =
    "Usage: mnist-c predict [options]\n"
    "\n"
    "Options:\n"
    "  --model FILE      Model file (default: models/mnist-cnn.model)\n"
    "  --image FILE      Input 28x28 PGM image (P5 or P2, maxval 255)\n"
    "  --idx FILE        Input IDX image file (with --index N)\n"
    "  --index N         Zero-based image index inside --idx\n"
    "  --ascii           Render the 28x28 input in the terminal\n"
    "  --help            Show this help\n";

/* ------------------------------------------------------------------ */
/* Small parsing helpers                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    int argc;
    char **argv;
    int i;
} ArgCursor;

/* Returns 1 if the option matched, 0 if not, -1 if it matched but the
 * value is missing. Supports "--name value" and "--name=value". */
static int take_opt(ArgCursor *c, const char *name, const char **val)
{
    const char *arg = c->argv[c->i];
    size_t n = strlen(name);
    if (strncmp(arg, name, n) != 0) {
        return 0;
    }
    if (arg[n] == '=') {
        *val = arg + n + 1;
        return 1;
    }
    if (arg[n] != '\0') {
        return 0;
    }
    if (c->i + 1 >= c->argc) {
        return -1;
    }
    c->i++;
    *val = c->argv[c->i];
    return 1;
}

static int parse_long_range(const char *s, long minv, long maxv, long *out)
{
    if (s == NULL || s[0] == '\0') {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < minv || v > maxv) {
        return 0;
    }
    *out = v;
    return 1;
}

static int parse_uint32(const char *s, uint32_t *out)
{
    if (s == NULL || s[0] == '\0' || s[0] == '-') {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > 0xFFFFFFFFULL) {
        return 0;
    }
    *out = (uint32_t)v;
    return 1;
}

static int parse_lr(const char *s, float *out)
{
    if (s == NULL || s[0] == '\0') {
        return 0;
    }
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !isfinite(v) || v <= 0.0 ||
        v > 1.0) {
        return 0;
    }
    *out = (float)v;
    return 1;
}

static int usage_error(const char *msg, const char *hint)
{
    fprintf(stderr, "mnist-c: error: %s\n", msg);
    if (hint != NULL) {
        fprintf(stderr, "Try '%s' for usage.\n", hint);
    }
    return 2;
}

static double now_seconds(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int file_exists(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return 0;
    }
    fclose(f);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Dataset loading                                                    */
/* ------------------------------------------------------------------ */

typedef struct {
    int n;
    float *x;   /* n * CNN_IN, normalised to [0,1] */
    uint8_t *y; /* n labels in 0..9 */
} Dataset;

static void dataset_free(Dataset *d)
{
    free(d->x);
    free(d->y);
    memset(d, 0, sizeof(*d));
}

static int build_data_path(const char *dir, const char *name, char *out,
                           size_t outsz, char *err, size_t errsz)
{
    int n = snprintf(out, outsz, "%s/%s", dir, name);
    if (n < 0 || (size_t)n >= outsz) {
        snprintf(err, errsz, "data path too long");
        return 0;
    }
    return 1;
}

static int dataset_load(const char *dir, const char *split, Dataset *out,
                        char *err, size_t errsz)
{
    memset(out, 0, sizeof(*out));
    const char *img_name = NULL;
    const char *lab_name = NULL;
    if (strcmp(split, "train") == 0) {
        img_name = TRAIN_IMAGES;
        lab_name = TRAIN_LABELS;
    } else if (strcmp(split, "test") == 0) {
        img_name = TEST_IMAGES;
        lab_name = TEST_LABELS;
    } else {
        snprintf(err, errsz, "unknown split '%s'", split);
        return 0;
    }
    char img_path[1024];
    char lab_path[1024];
    if (!build_data_path(dir, img_name, img_path, sizeof(img_path), err,
                         errsz) ||
        !build_data_path(dir, lab_name, lab_path, sizeof(lab_path), err,
                         errsz)) {
        return 0;
    }
    IdxImages imgs;
    IdxLabels labs;
    if (!idx_load_images(img_path, &imgs, err, errsz)) {
        return 0;
    }
    if (!idx_load_labels(lab_path, &labs, err, errsz)) {
        idx_free_images(&imgs);
        return 0;
    }
    if (imgs.rows != CNN_SIDE || imgs.cols != CNN_SIDE) {
        snprintf(err, errsz, "%.400s: expected 28x28 images, got %ux%u",
                 img_path, (unsigned)imgs.rows, (unsigned)imgs.cols);
        idx_free_images(&imgs);
        idx_free_labels(&labs);
        return 0;
    }
    if (imgs.count != labs.count) {
        snprintf(err, errsz,
                 "image/label count mismatch (%u images, %u labels)",
                 (unsigned)imgs.count, (unsigned)labs.count);
        idx_free_images(&imgs);
        idx_free_labels(&labs);
        return 0;
    }
    if (imgs.count > (uint32_t)(INT_MAX / CNN_IN)) {
        snprintf(err, errsz, "dataset too large");
        idx_free_images(&imgs);
        idx_free_labels(&labs);
        return 0;
    }
    for (uint32_t i = 0; i < labs.count; i++) {
        if (labs.data[i] >= CNN_CLASSES) {
            snprintf(err, errsz, "%.400s: label %u out of range at index %u",
                     lab_path, (unsigned)labs.data[i], (unsigned)i);
            idx_free_images(&imgs);
            idx_free_labels(&labs);
            return 0;
        }
    }
    int n = (int)imgs.count;
    size_t npx = (size_t)n * (size_t)CNN_IN;
    float *x = malloc(sizeof(float) * npx);
    uint8_t *y = malloc((size_t)n);
    if (x == NULL || y == NULL) {
        free(x);
        free(y);
        snprintf(err, errsz, "out of memory loading dataset");
        idx_free_images(&imgs);
        idx_free_labels(&labs);
        return 0;
    }
    for (size_t i = 0; i < npx; i++) {
        x[i] = (float)imgs.data[i] * (1.0f / 255.0f);
    }
    memcpy(y, labs.data, (size_t)n);
    idx_free_images(&imgs);
    idx_free_labels(&labs);
    out->n = n;
    out->x = x;
    out->y = y;
    return 1;
}

/* ------------------------------------------------------------------ */
/* train                                                              */
/* ------------------------------------------------------------------ */

static int cmd_train(int argc, char **argv)
{
    const char *data_dir = "data/mnist";
    const char *save_path = "models/mnist-cnn.model";
    long epochs = 8;
    long batch_size = 64;
    long train_limit = 0;
    long test_limit = 0;
    uint32_t seed = 1234;
    float lr = 0.001f;
    int quiet = 0;

    ArgCursor c = {argc, argv, 2};
    while (c.i < argc) {
        const char *val = NULL;
        int r;
        const char *arg = argv[c.i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            fputs(TRAIN_USAGE, stdout);
            return 0;
        }
        if (strcmp(arg, "--quiet") == 0) {
            quiet = 1;
            c.i++;
            continue;
        }
        if ((r = take_opt(&c, "--data-dir", &val)) != 0) {
            if (r < 0) {
                return usage_error("--data-dir requires a value", "mnist-c train --help");
            }
            data_dir = val;
        } else if ((r = take_opt(&c, "--save", &val)) != 0) {
            if (r < 0) {
                return usage_error("--save requires a value", "mnist-c train --help");
            }
            save_path = val;
        } else if ((r = take_opt(&c, "--epochs", &val)) != 0) {
            if (r < 0 || !parse_long_range(val, 1, 1000, &epochs)) {
                return usage_error("--epochs must be an integer in 1..1000",
                                   "mnist-c train --help");
            }
        } else if ((r = take_opt(&c, "--batch-size", &val)) != 0) {
            if (r < 0 || !parse_long_range(val, 1, 100000, &batch_size)) {
                return usage_error("--batch-size must be an integer in 1..100000",
                                   "mnist-c train --help");
            }
        } else if ((r = take_opt(&c, "--lr", &val)) != 0) {
            if (r < 0 || !parse_lr(val, &lr)) {
                return usage_error("--lr must be a number in (0, 1]",
                                   "mnist-c train --help");
            }
        } else if ((r = take_opt(&c, "--seed", &val)) != 0) {
            if (r < 0 || !parse_uint32(val, &seed)) {
                return usage_error("--seed must be an integer in 0..4294967295",
                                   "mnist-c train --help");
            }
        } else if ((r = take_opt(&c, "--train-limit", &val)) != 0) {
            if (r < 0 || !parse_long_range(val, 0, INT_MAX, &train_limit)) {
                return usage_error("--train-limit must be a non-negative integer",
                                   "mnist-c train --help");
            }
        } else if ((r = take_opt(&c, "--test-limit", &val)) != 0) {
            if (r < 0 || !parse_long_range(val, 0, INT_MAX, &test_limit)) {
                return usage_error("--test-limit must be a non-negative integer",
                                   "mnist-c train --help");
            }
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unknown argument '%s'", arg);
            return usage_error(msg, "mnist-c train --help");
        }
        c.i++;
    }

    char err[512];
    err[0] = '\0';
    Dataset train;
    if (!dataset_load(data_dir, "train", &train, err, sizeof(err))) {
        fprintf(stderr, "mnist-c: error: %s\n", err);
        return 1;
    }
    if (train_limit > 0 && (size_t)train_limit < (size_t)train.n) {
        train.n = (int)train_limit;
    }

    Dataset test;
    memset(&test, 0, sizeof(test));
    int have_test = 0;
    char test_img[1024];
    char test_lab[1024];
    if (build_data_path(data_dir, TEST_IMAGES, test_img, sizeof(test_img), err,
                        sizeof(err)) &&
        build_data_path(data_dir, TEST_LABELS, test_lab, sizeof(test_lab), err,
                        sizeof(err)) &&
        file_exists(test_img) && file_exists(test_lab)) {
        if (!dataset_load(data_dir, "test", &test, err, sizeof(err))) {
            fprintf(stderr, "mnist-c: error: %s\n", err);
            dataset_free(&train);
            return 1;
        }
        have_test = 1;
    } else if (!quiet) {
        printf("Test files not found in %s; skipping per-epoch test evaluation.\n",
               data_dir);
    }

    char cerr[256];
    Cnn *model = cnn_create(8, 16, 64, seed, cerr, sizeof(cerr));
    if (model == NULL) {
        fprintf(stderr, "mnist-c: error: %s\n", cerr);
        dataset_free(&train);
        dataset_free(&test);
        return 1;
    }
    int nthreads = cnn_num_threads();
    CnnTrainer *trainer = cnn_trainer_create(model, nthreads);
    if (trainer == NULL) {
        fprintf(stderr, "mnist-c: error: out of memory creating trainer\n");
        cnn_free(model);
        dataset_free(&train);
        dataset_free(&test);
        return 1;
    }

    int *order = malloc(sizeof(int) * (size_t)train.n);
    float *batch_x = malloc(sizeof(float) * (size_t)batch_size * (size_t)CNN_IN);
    uint8_t *batch_y = malloc((size_t)batch_size);
    if (order == NULL || batch_x == NULL || batch_y == NULL) {
        fprintf(stderr, "mnist-c: error: out of memory\n");
        free(order);
        free(batch_x);
        free(batch_y);
        cnn_trainer_free(trainer);
        cnn_free(model);
        dataset_free(&train);
        dataset_free(&test);
        return 1;
    }
    for (int i = 0; i < train.n; i++) {
        order[i] = i;
    }
    Rng rng;
    rng_seed(&rng, (uint64_t)seed, 0x545241494EULL);

    if (!quiet) {
        printf("Training %d-%d-%d CNN (%zu parameters) on %d images, %ld epochs, "
               "batch %ld, lr %g, seed %u, %d thread%s\n",
               8, 16, 64, cnn_param_count(8, 16, 64), train.n, epochs,
               batch_size, (double)lr, (unsigned)seed, nthreads,
               nthreads == 1 ? "" : "s");
        fflush(stdout);
    }

    double t_start = now_seconds();
    CnnEvalStats final_stats;
    memset(&final_stats, 0, sizeof(final_stats));
    int have_final = 0;
    for (long ep = 1; ep <= epochs; ep++) {
        double t_ep = now_seconds();
        /* Fisher-Yates shuffle with the seeded RNG. */
        for (int i = train.n - 1; i > 0; i--) {
            int j = (int)rng_bounded(&rng, (uint32_t)(i + 1));
            int tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
        double loss_sum = 0.0;
        long correct = 0;
        for (int start = 0; start < train.n; start += (int)batch_size) {
            int n = train.n - start;
            if (n > (int)batch_size) {
                n = (int)batch_size;
            }
            for (int k = 0; k < n; k++) {
                int idx = order[start + k];
                memcpy(batch_x + (size_t)k * CNN_IN,
                       train.x + (size_t)idx * CNN_IN,
                       sizeof(float) * CNN_IN);
                batch_y[k] = train.y[idx];
            }
            double blossom = 0.0;
            int bcorrect = 0;
            cnn_train_batch(trainer, model, batch_x, batch_y, n, lr, &blossom,
                            &bcorrect);
            loss_sum += blossom * (double)n;
            correct += bcorrect;
        }
        double train_loss = loss_sum / (double)train.n;
        double train_acc = 100.0 * (double)correct / (double)train.n;
        double train_time = now_seconds() - t_ep;

        CnnEvalStats st;
        memset(&st, 0, sizeof(st));
        if (have_test) {
            cnn_evaluate(model, test.x, test.n, test.y, (int)test_limit,
                         nthreads, &st);
            final_stats = st;
            have_final = 1;
        }
        if (!quiet) {
            printf("Epoch %ld/%ld  train_loss %.4f  train_acc %.2f%%",
                   ep, epochs, train_loss, train_acc);
            if (have_test) {
                printf("  test_loss %.4f  test_acc %.2f%%", st.loss,
                       100.0 * (double)st.correct / (double)st.count);
            }
            printf("  time %.1fs\n", train_time);
            fflush(stdout);
        }
    }
    double total_time = now_seconds() - t_start;

    model->trained_epochs = (uint32_t)epochs;
    model->batch_size = (uint32_t)batch_size;
    model->seed = seed;
    model->lr = lr;
    if (!cnn_save(model, save_path, cerr, sizeof(cerr))) {
        fprintf(stderr, "mnist-c: error: %s\n", cerr);
        free(order);
        free(batch_x);
        free(batch_y);
        cnn_trainer_free(trainer);
        cnn_free(model);
        dataset_free(&train);
        dataset_free(&test);
        return 1;
    }
    if (quiet) {
        printf("saved %s", save_path);
        if (have_final) {
            printf(" test_acc %.2f%%",
                   100.0 * (double)final_stats.correct /
                       (double)final_stats.count);
        }
        printf(" time %.1fs\n", total_time);
    } else {
        printf("Training complete in %.1fs; model saved to %s\n", total_time,
               save_path);
        if (have_final) {
            printf("Final test accuracy: %.2f%% (%d/%d), loss %.4f\n",
                   100.0 * (double)final_stats.correct /
                       (double)final_stats.count,
                   final_stats.correct, final_stats.count, final_stats.loss);
        }
    }
    free(order);
    free(batch_x);
    free(batch_y);
    cnn_trainer_free(trainer);
    cnn_free(model);
    dataset_free(&train);
    dataset_free(&test);
    return 0;
}

/* ------------------------------------------------------------------ */
/* eval                                                               */
/* ------------------------------------------------------------------ */

static int cmd_eval(int argc, char **argv)
{
    const char *model_path = "models/mnist-cnn.model";
    const char *data_dir = "data/mnist";
    const char *split = "test";
    long limit = 0;
    long threads = 0;
    int confusion = 0;

    ArgCursor c = {argc, argv, 2};
    while (c.i < argc) {
        const char *val = NULL;
        int r;
        const char *arg = argv[c.i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            fputs(EVAL_USAGE, stdout);
            return 0;
        }
        if (strcmp(arg, "--confusion") == 0) {
            confusion = 1;
            c.i++;
            continue;
        }
        if ((r = take_opt(&c, "--model", &val)) != 0) {
            if (r < 0) {
                return usage_error("--model requires a value", "mnist-c eval --help");
            }
            model_path = val;
        } else if ((r = take_opt(&c, "--data-dir", &val)) != 0) {
            if (r < 0) {
                return usage_error("--data-dir requires a value", "mnist-c eval --help");
            }
            data_dir = val;
        } else if ((r = take_opt(&c, "--split", &val)) != 0) {
            if (r < 0) {
                return usage_error("--split requires 'test' or 'train'",
                                   "mnist-c eval --help");
            }
            split = val;
        } else if ((r = take_opt(&c, "--limit", &val)) != 0) {
            if (r < 0 || !parse_long_range(val, 0, INT_MAX, &limit)) {
                return usage_error("--limit must be a non-negative integer",
                                   "mnist-c eval --help");
            }
        } else if ((r = take_opt(&c, "--threads", &val)) != 0) {
            if (r < 0 || !parse_long_range(val, 1, 256, &threads)) {
                return usage_error("--threads must be an integer in 1..256",
                                   "mnist-c eval --help");
            }
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unknown argument '%s'", arg);
            return usage_error(msg, "mnist-c eval --help");
        }
        c.i++;
    }
    if (strcmp(split, "test") != 0 && strcmp(split, "train") != 0) {
        return usage_error("--split must be 'test' or 'train'",
                           "mnist-c eval --help");
    }

    char err[512];
    Cnn *model = cnn_load(model_path, err, sizeof(err));
    if (model == NULL) {
        fprintf(stderr, "mnist-c: error: %s\n", err);
        return 1;
    }
    Dataset ds;
    if (!dataset_load(data_dir, split, &ds, err, sizeof(err))) {
        fprintf(stderr, "mnist-c: error: %s\n", err);
        cnn_free(model);
        return 1;
    }
    int nt = threads > 0 ? (int)threads : cnn_num_threads();
    CnnEvalStats st;
    cnn_evaluate(model, ds.x, ds.n, ds.y, (int)limit, nt, &st);
    if (st.count == 0) {
        fprintf(stderr, "mnist-c: error: no images evaluated\n");
        dataset_free(&ds);
        cnn_free(model);
        return 1;
    }
    printf("Model: %s (architecture %d-%d-%d, %zu parameters, trained %u epochs)\n",
           model_path, model->c1, model->c2, model->hidden, model->n_params,
           (unsigned)model->trained_epochs);
    printf("Split: %s  images: %d\n", split, st.count);
    printf("Loss: %.4f\n", st.loss);
    printf("Accuracy: %.2f%% (%d/%d)\n", 100.0 * (double)st.correct / (double)st.count,
           st.correct, st.count);
    printf("\nPer-digit accuracy:\n");
    printf("  digit   correct/total   accuracy\n");
    for (int d = 0; d < CNN_CLASSES; d++) {
        if (st.per_digit_total[d] > 0) {
            printf("  %5d   %6d/%-6d   %6.2f%%\n", d,
                   st.per_digit_correct[d], st.per_digit_total[d],
                   100.0 * (double)st.per_digit_correct[d] /
                       (double)st.per_digit_total[d]);
        } else {
            printf("  %5d   %6d/%-6d   n/a\n", d, st.per_digit_correct[d],
                   st.per_digit_total[d]);
        }
    }
    if (confusion) {
        printf("\nConfusion matrix (rows = true digit, columns = predicted digit):\n");
        printf("true\\pred");
        for (int p = 0; p < CNN_CLASSES; p++) {
            printf(" %5d", p);
        }
        printf("\n");
        for (int t = 0; t < CNN_CLASSES; t++) {
            printf("%9d", t);
            for (int p = 0; p < CNN_CLASSES; p++) {
                printf(" %5d", st.confusion[t][p]);
            }
            printf("\n");
        }
    }
    dataset_free(&ds);
    cnn_free(model);
    return 0;
}

/* ------------------------------------------------------------------ */
/* predict                                                            */
/* ------------------------------------------------------------------ */

static void print_ascii(const float *img)
{
    static const char ramp[] = " .:-=+*#%@";
    printf("+----------------------------+\n");
    for (int y = 0; y < CNN_SIDE; y++) {
        printf("|");
        for (int x = 0; x < CNN_SIDE; x++) {
            float v = img[y * CNN_SIDE + x];
            int k = (int)(v * 10.0f);
            if (k < 0) {
                k = 0;
            }
            if (k > 10) {
                k = 10;
            }
            putchar(ramp[k]);
        }
        printf("|\n");
    }
    printf("+----------------------------+\n");
}

static int cmd_predict(int argc, char **argv)
{
    const char *model_path = "models/mnist-cnn.model";
    const char *image_path = NULL;
    const char *idx_path = NULL;
    long index = -1;
    int have_index = 0;
    int ascii = 0;

    ArgCursor c = {argc, argv, 2};
    while (c.i < argc) {
        const char *val = NULL;
        int r;
        const char *arg = argv[c.i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            fputs(PREDICT_USAGE, stdout);
            return 0;
        }
        if (strcmp(arg, "--ascii") == 0) {
            ascii = 1;
            c.i++;
            continue;
        }
        if ((r = take_opt(&c, "--model", &val)) != 0) {
            if (r < 0) {
                return usage_error("--model requires a value",
                                   "mnist-c predict --help");
            }
            model_path = val;
        } else if ((r = take_opt(&c, "--image", &val)) != 0) {
            if (r < 0) {
                return usage_error("--image requires a value",
                                   "mnist-c predict --help");
            }
            image_path = val;
        } else if ((r = take_opt(&c, "--idx", &val)) != 0) {
            if (r < 0) {
                return usage_error("--idx requires a value",
                                   "mnist-c predict --help");
            }
            idx_path = val;
        } else if ((r = take_opt(&c, "--index", &val)) != 0) {
            if (r < 0 || !parse_long_range(val, 0, INT_MAX, &index)) {
                return usage_error("--index must be a non-negative integer",
                                   "mnist-c predict --help");
            }
            have_index = 1;
        } else {
            char msg[256];
            snprintf(msg, sizeof(msg), "unknown argument '%s'", arg);
            return usage_error(msg, "mnist-c predict --help");
        }
        c.i++;
    }
    if (image_path == NULL && idx_path == NULL) {
        return usage_error("predict needs --image FILE or --idx FILE --index N",
                           "mnist-c predict --help");
    }
    if (image_path != NULL && idx_path != NULL) {
        return usage_error("--image and --idx are mutually exclusive",
                           "mnist-c predict --help");
    }
    if (idx_path != NULL && !have_index) {
        return usage_error("--idx requires --index N", "mnist-c predict --help");
    }
    if (image_path != NULL && have_index) {
        return usage_error("--index is only valid with --idx",
                           "mnist-c predict --help");
    }

    char err[512];
    Cnn *model = cnn_load(model_path, err, sizeof(err));
    if (model == NULL) {
        fprintf(stderr, "mnist-c: error: %s\n", err);
        return 1;
    }
    float img[CNN_IN];
    char source[1200];
    source[0] = '\0';
    if (image_path != NULL) {
        PgmImage pgm;
        if (!pgm_load(image_path, &pgm, err, sizeof(err))) {
            fprintf(stderr, "mnist-c: error: %s\n", err);
            cnn_free(model);
            return 1;
        }
        for (int i = 0; i < CNN_IN; i++) {
            img[i] = (float)pgm.pixels[i] * (1.0f / 255.0f);
        }
        snprintf(source, sizeof(source), "%s", image_path);
    } else {
        IdxImages imgs;
        if (!idx_load_images(idx_path, &imgs, err, sizeof(err))) {
            fprintf(stderr, "mnist-c: error: %s\n", err);
            cnn_free(model);
            return 1;
        }
        if (imgs.rows != CNN_SIDE || imgs.cols != CNN_SIDE) {
            fprintf(stderr,
                    "mnist-c: error: %s: expected 28x28 images, got %ux%u\n",
                    idx_path, (unsigned)imgs.rows, (unsigned)imgs.cols);
            idx_free_images(&imgs);
            cnn_free(model);
            return 1;
        }
        if ((uint64_t)index >= (uint64_t)imgs.count) {
            fprintf(stderr,
                    "mnist-c: error: index %ld out of range (file has %u images)\n",
                    index, (unsigned)imgs.count);
            idx_free_images(&imgs);
            cnn_free(model);
            return 1;
        }
        const uint8_t *p = imgs.data + (size_t)index * (size_t)CNN_IN;
        for (int i = 0; i < CNN_IN; i++) {
            img[i] = (float)p[i] * (1.0f / 255.0f);
        }
        snprintf(source, sizeof(source), "%s[%ld]", idx_path, index);
        idx_free_images(&imgs);
    }

    float probs[CNN_CLASSES];
    int pred = cnn_predict(model, img, probs);
    if (pred < 0) {
        fprintf(stderr, "mnist-c: error: out of memory during prediction\n");
        cnn_free(model);
        return 1;
    }
    if (ascii) {
        print_ascii(img);
        printf("\n");
    }
    printf("Image: %s\n", source);
    printf("Predicted digit: %d\n", pred);
    printf("Confidence: %.2f%%\n", (double)probs[pred] * 100.0);
    int rank[CNN_CLASSES];
    for (int i = 0; i < CNN_CLASSES; i++) {
        rank[i] = i;
    }
    for (int i = 1; i < CNN_CLASSES; i++) {
        int key = rank[i];
        int j = i - 1;
        while (j >= 0 && probs[rank[j]] < probs[key]) {
            rank[j + 1] = rank[j];
            j--;
        }
        rank[j + 1] = key;
    }
    printf("\nProbabilities (sorted):\n");
    for (int k = 0; k < CNN_CLASSES; k++) {
        int d = rank[k];
        printf("  %d: %6.2f%%\n", d, (double)probs[d] * 100.0);
    }
    cnn_free(model);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fputs(PROGRAM_USAGE, stderr);
        return 2;
    }
    const char *cmd = argv[1];
    if (strcmp(cmd, "--help") == 0 || strcmp(cmd, "-h") == 0 ||
        strcmp(cmd, "help") == 0) {
        fputs(PROGRAM_USAGE, stdout);
        return 0;
    }
    if (strcmp(cmd, "--version") == 0) {
        printf("mnist-c %s\n", MNISTC_VERSION);
        return 0;
    }
    if (strcmp(cmd, "train") == 0) {
        return cmd_train(argc, argv);
    }
    if (strcmp(cmd, "eval") == 0) {
        return cmd_eval(argc, argv);
    }
    if (strcmp(cmd, "predict") == 0) {
        return cmd_predict(argc, argv);
    }
    {
        char msg[256];
        snprintf(msg, sizeof(msg), "unknown command '%s'", cmd);
        return usage_error(msg, "mnist-c --help");
    }
}
