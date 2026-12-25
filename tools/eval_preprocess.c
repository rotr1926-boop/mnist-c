/*
 * Evaluate MNIST digits after passing them through the same preprocessing
 * pipeline used by the drawing GUI:
 *   28x28 MNIST -> bilinear upscale to a 280x280 "drawn" canvas ->
 *   preprocess_image() (crop, scale longest side to 20 px, centre by mass) ->
 *   28x28 -> CNN.
 *
 * With --direct the canvas upscale step is skipped, so the raw 28x28 image is
 * cropped/centred directly.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cnn.h"
#include "idx.h"
#include "preprocess.h"

static int parse_long(const char *s, long *out)
{
    if (s == NULL || s[0] == '\0') {
        return 0;
    }
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 0) {
        return 0;
    }
    *out = v;
    return 1;
}

static void usage(FILE *out)
{
    fprintf(out,
            "Usage: eval-preprocess --model FILE --data-dir DIR [options]\n"
            "\n"
            "Options:\n"
            "  --model FILE      Model file (default: models/mnist-cnn.model)\n"
            "  --data-dir DIR    Directory with raw MNIST IDX files (default: data/mnist)\n"
            "  --split test|train  Split to evaluate (default: test)\n"
            "  --limit N         Number of images to evaluate (default: 200)\n"
            "  --offset N        Start index into the split (default: 0)\n"
            "  --direct          Skip the 280x280 canvas upscale (use raw 28x28)\n"
            "  --help            Show this help\n");
}

int main(int argc, char **argv)
{
    const char *model_path = "models/mnist-cnn.model";
    const char *data_dir = "data/mnist";
    const char *split = "test";
    long limit = 200;
    long offset = 0;
    int direct = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(stdout);
            return 0;
        }
        if (strcmp(arg, "--direct") == 0) {
            direct = 1;
            continue;
        }
        if (i + 1 >= argc) {
            fprintf(stderr, "eval-preprocess: error: unknown or incomplete argument '%s'\n",
                    arg);
            return 2;
        }
        const char *val = argv[++i];
        if (strcmp(arg, "--model") == 0) {
            model_path = val;
        } else if (strcmp(arg, "--data-dir") == 0) {
            data_dir = val;
        } else if (strcmp(arg, "--split") == 0) {
            split = val;
        } else if (strcmp(arg, "--limit") == 0) {
            if (!parse_long(val, &limit) || limit <= 0) {
                fprintf(stderr, "eval-preprocess: error: invalid --limit\n");
                return 2;
            }
        } else if (strcmp(arg, "--offset") == 0) {
            if (!parse_long(val, &offset)) {
                fprintf(stderr, "eval-preprocess: error: invalid --offset\n");
                return 2;
            }
        } else {
            fprintf(stderr, "eval-preprocess: error: unknown argument '%s'\n", arg);
            return 2;
        }
    }
    if (strcmp(split, "test") != 0 && strcmp(split, "train") != 0) {
        fprintf(stderr, "eval-preprocess: error: --split must be test or train\n");
        return 2;
    }

    char err[512];
    Cnn *model = cnn_load(model_path, err, sizeof(err));
    if (model == NULL) {
        fprintf(stderr, "eval-preprocess: error: %s\n", err);
        return 1;
    }
    char img_path[1024];
    char lab_path[1024];
    const char *img_name = strcmp(split, "train") == 0
                               ? "train-images-idx3-ubyte"
                               : "t10k-images-idx3-ubyte";
    const char *lab_name = strcmp(split, "train") == 0
                               ? "train-labels-idx1-ubyte"
                               : "t10k-labels-idx1-ubyte";
    snprintf(img_path, sizeof(img_path), "%s/%s", data_dir, img_name);
    snprintf(lab_path, sizeof(lab_path), "%s/%s", data_dir, lab_name);
    IdxImages imgs;
    IdxLabels labs;
    if (!idx_load_images(img_path, &imgs, err, sizeof(err))) {
        fprintf(stderr, "eval-preprocess: error: %s\n", err);
        cnn_free(model);
        return 1;
    }
    if (!idx_load_labels(lab_path, &labs, err, sizeof(err))) {
        fprintf(stderr, "eval-preprocess: error: %s\n", err);
        idx_free_images(&imgs);
        cnn_free(model);
        return 1;
    }
    if (imgs.rows != 28 || imgs.cols != 28 || imgs.count != labs.count) {
        fprintf(stderr, "eval-preprocess: error: unexpected IDX dimensions\n");
        idx_free_images(&imgs);
        idx_free_labels(&labs);
        cnn_free(model);
        return 1;
    }
    if ((unsigned long)offset >= (unsigned long)imgs.count) {
        fprintf(stderr, "eval-preprocess: error: offset out of range\n");
        idx_free_images(&imgs);
        idx_free_labels(&labs);
        cnn_free(model);
        return 1;
    }
    long n = limit;
    if ((unsigned long)n > (unsigned long)imgs.count - (unsigned long)offset) {
        n = (long)((unsigned long)imgs.count - (unsigned long)offset);
    }
    CnnWorkspace *ws = cnn_workspace_create(model);
    float *canvas = malloc(sizeof(float) * 280u * 280u);
    if (ws == NULL || canvas == NULL) {
        fprintf(stderr, "eval-preprocess: error: out of memory\n");
        free(canvas);
        cnn_workspace_free(ws);
        idx_free_images(&imgs);
        idx_free_labels(&labs);
        cnn_free(model);
        return 1;
    }

    int correct = 0;
    int shown_misses = 0;
    printf("Pipeline: %s\n",
           direct ? "28x28 image -> preprocess_image() directly"
                  : "28x28 image -> bilinear upscale to 280x280 canvas -> preprocess_image()");
    printf("Images: %ld (offset %ld, split %s)\n", n, offset, split);
    for (long k = 0; k < n; k++) {
        size_t idx = (size_t)(offset + k);
        const uint8_t *px = imgs.data + idx * (size_t)CNN_IN;
        int label = (int)labs.data[idx];
        float src28[PREP_PIXELS];
        float prep[PREP_PIXELS];
        for (int i = 0; i < PREP_PIXELS; i++) {
            src28[i] = (float)px[i] * (1.0f / 255.0f);
        }
        int has_ink;
        if (direct) {
            has_ink = preprocess_image(src28, PREP_SIDE, PREP_SIDE, prep);
        } else {
            preprocess_upscale(src28, canvas, 280);
            has_ink = preprocess_image(canvas, 280, 280, prep);
        }
        float probs[CNN_CLASSES];
        int pred = cnn_predict_ws(model, prep, ws, probs);
        if (label < 0 || label >= CNN_CLASSES) {
            continue;
        }
        if (has_ink && pred == label) {
            correct++;
        } else if (shown_misses < 12) {
            printf("  miss idx %zu: label %d predicted %d\n", idx, label, pred);
            shown_misses++;
        }
    }
    printf("Accuracy: %.2f%% (%d/%ld)\n", 100.0 * (double)correct / (double)n,
           correct, n);

    free(canvas);
    cnn_workspace_free(ws);
    idx_free_images(&imgs);
    idx_free_labels(&labs);
    cnn_free(model);
    return 0;
}
