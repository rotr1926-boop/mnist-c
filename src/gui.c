/*
 * mnist-c-gui: SDL2 drawing window for the from-scratch CNN.
 *
 * Left: 280x280 logical ink canvas (displayed at 336x336) drawn with a
 * smoothed, anti-aliased round brush. Right: predicted digit, confidence and
 * probability bars. Prediction runs automatically ~300 ms after the last
 * stroke, and on P / Enter. The canvas is preprocessed with the shared
 * preprocess_image() pipeline before classification.
 *
 * Options:
 *   --model FILE          model path (default models/mnist-cnn.model)
 *   --data-dir DIR        MNIST IDX directory (default data/mnist)
 *   --demo-index N        load test image N into the canvas
 *   --demo-image FILE     load a 28x28 PGM into the canvas
 *   --screenshot FILE.ppm render one frame, save a P6 PPM, exit
 *   --help / --version
 */
#define _POSIX_C_SOURCE 200809L

#include <SDL2/SDL.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cnn.h"
#include "idx.h"
#include "pgm.h"
#include "preprocess.h"
#include "version.h"

#define FB_W 840
#define FB_H 460

#define CANVAS_SIDE 280
#define CANVAS_X 24
#define CANVAS_Y 84
#define CANVAS_DISP 336

#define BRUSH_RADIUS 10.0f
#define AUTO_PREDICT_MS 300u

#define COL_BG 0x0E1117u
#define COL_PANEL 0x161B24u
#define COL_PANEL_HI 0x1D2430u
#define COL_BORDER 0x2C3442u
#define COL_TEXT 0xE6E9EFu
#define COL_MUTED 0x8B94A7u
#define COL_ACCENT 0x3B82F6u
#define COL_GOOD 0x3FB950u
#define COL_TRACK 0x222834u
#define COL_BLACK 0x000000u

/* ------------------------------------------------------------------ */
/* 5x7 bitmap font (ASCII 32..95), each row is 5 characters             */
/* ------------------------------------------------------------------ */
#define R7(a, b, c, d, e, f, g) a "/" b "/" c "/" d "/" e "/" f "/" g

static const char *const FONT[64] = {
    /* 32 ' ' */ R7(".....", ".....", ".....", ".....", ".....", ".....", "....."),
    /* 33 '!' */ R7("..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."),
    /* 34 '"' */ R7(".#.#.", ".#.#.", ".....", ".....", ".....", ".....", "....."),
    /* 35 '#' */ R7(".#.#.", "#####", ".#.#.", ".#.#.", "#####", ".#.#.", "....."),
    /* 36 '$' */ R7("..#..", ".####", "#.#..", ".###.", "..#.#", "####.", "..#.."),
    /* 37 '%' */ R7("##..#", "##.#.", "..#..", ".#...", "#....", ".#.##", "#..##"),
    /* 38 '&' */ R7(".##..", "#..#.", "#.#..", ".#...", "#.#.#", "#..#.", ".##.#"),
    /* 39 '\''*/ R7("..#..", "..#..", ".#...", ".....", ".....", ".....", "....."),
    /* 40 '(' */ R7("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    /* 41 ')' */ R7(".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
    /* 42 '*' */ R7(".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."),
    /* 43 '+' */ R7(".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    /* 44 ',' */ R7(".....", ".....", ".....", ".....", ".##..", ".##..", ".#..."),
    /* 45 '-' */ R7(".....", ".....", ".....", "#####", ".....", ".....", "....."),
    /* 46 '.' */ R7(".....", ".....", ".....", ".....", ".....", ".##..", ".##.."),
    /* 47 '/' */ R7("....#", "....#", "...#.", "..#..", ".#...", "#....", "#...."),
    /* 48 '0' */ R7(".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    /* 49 '1' */ R7("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    /* 50 '2' */ R7(".###.", "#...#", "....#", "...#.", "..#..", ".#...", "#####"),
    /* 51 '3' */ R7("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    /* 52 '4' */ R7("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    /* 53 '5' */ R7("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    /* 54 '6' */ R7(".###.", "#....", "#....", "####.", "#...#", "#...#", ".###."),
    /* 55 '7' */ R7("#####", "....#", "...#.", "..#..", "..#..", "..#..", "..#.."),
    /* 56 '8' */ R7(".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    /* 57 '9' */ R7(".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    /* 58 ':' */ R7(".....", ".##..", ".##..", ".....", ".##..", ".##..", "....."),
    /* 59 ';' */ R7(".....", ".##..", ".##..", ".....", ".##..", ".##..", ".#..."),
    /* 60 '<' */ R7("....#", "...#.", "..#..", ".#...", "..#..", "...#.", "....#"),
    /* 61 '=' */ R7(".....", ".....", "#####", ".....", "#####", ".....", "....."),
    /* 62 '>' */ R7("#....", ".#...", "..#..", "...#.", "..#..", ".#...", "#...."),
    /* 63 '?' */ R7(".###.", "#...#", "....#", "...#.", "..#..", ".....", "..#.."),
    /* 64 '@' */ R7(".###.", "#...#", "#.###", "#.#.#", "#.###", "#....", ".###."),
    /* 65 'A' */ R7(".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    /* 66 'B' */ R7("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    /* 67 'C' */ R7(".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    /* 68 'D' */ R7("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    /* 69 'E' */ R7("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    /* 70 'F' */ R7("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    /* 71 'G' */ R7(".###.", "#...#", "#....", "#.###", "#...#", "#...#", ".###."),
    /* 72 'H' */ R7("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    /* 73 'I' */ R7(".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    /* 74 'J' */ R7("..###", "...#.", "...#.", "...#.", "...#.", "#..#.", ".##.."),
    /* 75 'K' */ R7("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    /* 76 'L' */ R7("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    /* 77 'M' */ R7("#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"),
    /* 78 'N' */ R7("#...#", "##..#", "#.#.#", "#.#.#", "#..##", "#...#", "#...#"),
    /* 79 'O' */ R7(".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    /* 80 'P' */ R7("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    /* 81 'Q' */ R7(".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    /* 82 'R' */ R7("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    /* 83 'S' */ R7(".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    /* 84 'T' */ R7("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    /* 85 'U' */ R7("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    /* 86 'V' */ R7("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    /* 87 'W' */ R7("#...#", "#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    /* 88 'X' */ R7("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    /* 89 'Y' */ R7("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    /* 90 'Z' */ R7("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    /* 91 '[' */ R7(".###.", ".#...", ".#...", ".#...", ".#...", ".#...", ".###."),
    /* 92 '\\'*/ R7("#....", "#....", ".#...", "..#..", "...#.", "....#", "....#"),
    /* 93 ']' */ R7(".###.", "...#.", "...#.", "...#.", "...#.", "...#.", ".###."),
    /* 94 '^' */ R7("..#..", ".#.#.", "#...#", ".....", ".....", ".....", "....."),
    /* 95 '_' */ R7(".....", ".....", ".....", ".....", ".....", ".....", "#####"),
};
#undef R7

/* ------------------------------------------------------------------ */
/* Software framebuffer helpers                                       */
/* ------------------------------------------------------------------ */

static void fb_fill(uint32_t *fb, int x, int y, int w, int h, uint32_t color)
{
    if (x < 0) {
        w += x;
        x = 0;
    }
    if (y < 0) {
        h += y;
        y = 0;
    }
    if (x + w > FB_W) {
        w = FB_W - x;
    }
    if (y + h > FB_H) {
        h = FB_H - y;
    }
    for (int yy = y; yy < y + h; yy++) {
        for (int xx = x; xx < x + w; xx++) {
            fb[(size_t)yy * FB_W + (size_t)xx] = color;
        }
    }
}

static void fb_border(uint32_t *fb, int x, int y, int w, int h, int t,
                      uint32_t color)
{
    fb_fill(fb, x, y, w, t, color);
    fb_fill(fb, x, y + h - t, w, t, color);
    fb_fill(fb, x, y, t, h, color);
    fb_fill(fb, x + w - t, y, t, h, color);
}

static void fb_pixel(uint32_t *fb, int x, int y, uint32_t color)
{
    if (x >= 0 && x < FB_W && y >= 0 && y < FB_H) {
        fb[(size_t)y * FB_W + (size_t)x] = color;
    }
}

static const char *glyph_for(char c)
{
    if (c >= 'a' && c <= 'z') {
        c = (char)(c - 'a' + 'A');
    }
    unsigned char uc = (unsigned char)c;
    if (uc < 32 || uc > 95) {
        return FONT[0];
    }
    return FONT[uc - 32];
}

static int text_width(const char *s, int scale)
{
    int n = (int)strlen(s);
    return n > 0 ? n * 6 * scale - scale : 0;
}

static void draw_text(uint32_t *fb, int x, int y, int scale, const char *s,
                      uint32_t color)
{
    for (size_t i = 0; s[i] != '\0'; i++) {
        const char *g = glyph_for(s[i]);
        for (int row = 0; row < 7; row++) {
            for (int col = 0; col < 5; col++) {
                if (g[row * 6 + col] == '#') {
                    fb_fill(fb, x + (int)i * 6 * scale + col * scale,
                            y + row * scale, scale, scale, color);
                }
            }
        }
    }
}

static void draw_text_centered(uint32_t *fb, int cx, int y, int scale,
                               const char *s, uint32_t color)
{
    draw_text(fb, cx - text_width(s, scale) / 2, y, scale, s, color);
}

/* ------------------------------------------------------------------ */
/* Canvas and drawing                                                 */
/* ------------------------------------------------------------------ */

static void stamp_brush(float *canvas, float cx, float cy, float radius)
{
    int x0 = (int)floorf(cx - radius - 1.0f);
    int x1 = (int)ceilf(cx + radius + 1.0f);
    int y0 = (int)floorf(cy - radius - 1.0f);
    int y1 = (int)ceilf(cy + radius + 1.0f);
    if (x0 < 0) {
        x0 = 0;
    }
    if (y0 < 0) {
        y0 = 0;
    }
    if (x1 > CANVAS_SIDE - 1) {
        x1 = CANVAS_SIDE - 1;
    }
    if (y1 > CANVAS_SIDE - 1) {
        y1 = CANVAS_SIDE - 1;
    }
    for (int y = y0; y <= y1; y++) {
        for (int x = x0; x <= x1; x++) {
            float dx = ((float)x + 0.5f) - cx;
            float dy = ((float)y + 0.5f) - cy;
            float dist = sqrtf(dx * dx + dy * dy);
            float cov = radius - dist + 0.5f;
            if (cov <= 0.0f) {
                continue;
            }
            if (cov > 1.0f) {
                cov = 1.0f;
            }
            size_t idx = (size_t)y * CANVAS_SIDE + (size_t)x;
            if (cov > canvas[idx]) {
                canvas[idx] = cov;
            }
        }
    }
}

static void draw_segment(float *canvas, float x0, float y0, float x1, float y1)
{
    float dx = x1 - x0;
    float dy = y1 - y0;
    float dist = sqrtf(dx * dx + dy * dy);
    int steps = (int)ceilf(dist);
    if (steps < 1) {
        steps = 1;
    }
    for (int i = 0; i <= steps; i++) {
        float t = (float)i / (float)steps;
        stamp_brush(canvas, x0 + dx * t, y0 + dy * t, BRUSH_RADIUS);
    }
}

/* ------------------------------------------------------------------ */
/* Rendering                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    int predicted;            /* -1 when no prediction is available */
    int have_probs;
    float probs[CNN_CLASSES];
} UiState;

static void render_canvas(uint32_t *fb, const float *canvas)
{
    const float step = (float)CANVAS_SIDE / (float)CANVAS_DISP;
    fb_fill(fb, CANVAS_X - 2, CANVAS_Y - 2, CANVAS_DISP + 4, CANVAS_DISP + 4,
            COL_BORDER);
    for (int py = 0; py < CANVAS_DISP; py++) {
        float fy = ((float)py + 0.5f) * step - 0.5f;
        if (fy < 0.0f) {
            fy = 0.0f;
        }
        if (fy > (float)(CANVAS_SIDE - 1)) {
            fy = (float)(CANVAS_SIDE - 1);
        }
        int y0 = (int)floorf(fy);
        int y1 = y0 + 1 > CANVAS_SIDE - 1 ? CANVAS_SIDE - 1 : y0 + 1;
        float ty = fy - (float)y0;
        for (int px = 0; px < CANVAS_DISP; px++) {
            float fx = ((float)px + 0.5f) * step - 0.5f;
            if (fx < 0.0f) {
                fx = 0.0f;
            }
            if (fx > (float)(CANVAS_SIDE - 1)) {
                fx = (float)(CANVAS_SIDE - 1);
            }
            int x0 = (int)floorf(fx);
            int x1 = x0 + 1 > CANVAS_SIDE - 1 ? CANVAS_SIDE - 1 : x0 + 1;
            float tx = fx - (float)x0;
            float v00 = canvas[y0 * CANVAS_SIDE + x0];
            float v01 = canvas[y0 * CANVAS_SIDE + x1];
            float v10 = canvas[y1 * CANVAS_SIDE + x0];
            float v11 = canvas[y1 * CANVAS_SIDE + x1];
            float top = v00 + (v01 - v00) * tx;
            float bot = v10 + (v11 - v10) * tx;
            float v = top + (bot - top) * ty;
            int c = (int)(v * 255.0f + 0.5f);
            if (c < 0) {
                c = 0;
            }
            if (c > 255) {
                c = 255;
            }
            uint32_t col = ((uint32_t)c << 16) | ((uint32_t)c << 8) |
                           (uint32_t)c;
            fb_pixel(fb, CANVAS_X + px, CANVAS_Y + py, col);
        }
    }
}

static void render_ui(uint32_t *fb, const float *canvas, const UiState *ui)
{
    fb_fill(fb, 0, 0, FB_W, FB_H, COL_BG);

    /* Header. */
    draw_text(fb, 24, 14, 3, "MNIST-C", COL_TEXT);
    draw_text(fb, 164, 22, 2, "HANDWRITTEN DIGIT RECOGNITION IN C", COL_MUTED);
    fb_fill(fb, 24, 64, FB_W - 48, 1, COL_BORDER);

    /* Canvas and caption. */
    render_canvas(fb, canvas);
    draw_text(fb, CANVAS_X, 432, 2, "LEFT-DRAG TO DRAW", COL_MUTED);

    /* Prediction card. */
    const int card_x = 396;
    const int card_y = 76;
    const int card_w = 150;
    const int card_h = 150;
    fb_fill(fb, card_x, card_y, card_w, card_h, COL_PANEL);
    fb_border(fb, card_x, card_y, card_w, card_h, 2, COL_BORDER);
    if (ui->predicted >= 0) {
        char digit[2];
        digit[0] = (char)('0' + ui->predicted);
        digit[1] = '\0';
        int scale = 14;
        int dw = text_width(digit, scale);
        int dh = 7 * scale;
        draw_text(fb, card_x + (card_w - dw) / 2,
                  card_y + (card_h - dh) / 2, scale, digit, COL_TEXT);
    } else {
        draw_text_centered(fb, card_x + card_w / 2, card_y + 43, 10, "?",
                           COL_MUTED);
    }

    /* Confidence block. */
    const int info_x = 564;
    draw_text(fb, info_x, 82, 2, "PREDICTION", COL_MUTED);
    char conf[16];
    if (ui->predicted >= 0) {
        double pct = (double)ui->probs[ui->predicted] * 100.0;
        if (pct >= 99.95) {
            snprintf(conf, sizeof(conf), "100%%");
        } else {
            snprintf(conf, sizeof(conf), "%.1f%%", pct);
        }
    } else {
        snprintf(conf, sizeof(conf), "-");
    }
    draw_text(fb, info_x, 108, 4, conf, COL_TEXT);
    draw_text(fb, info_x, 142, 2, "CONFIDENCE", COL_MUTED);
    if (ui->predicted >= 0) {
        char line[24];
        snprintf(line, sizeof(line), "DIGIT %d", ui->predicted);
        draw_text(fb, info_x, 178, 2, line, COL_GOOD);
    } else {
        draw_text(fb, info_x, 178, 2, "NO INPUT", COL_MUTED);
    }
    draw_text(fb, info_x, 200, 1, "AUTO-PREDICTS AFTER 0.3 S", COL_MUTED);

    /* Probability bars. */
    const int rows_y = 238;
    const int row_h = 19;
    const int track_x = 422;
    const int track_w = 320;
    const int pct_x = 752;
    for (int d = 0; d < CNN_CLASSES; d++) {
        int y = rows_y + d * row_h;
        char label[2];
        label[0] = (char)('0' + d);
        label[1] = '\0';
        float p = ui->have_probs ? ui->probs[d] : 0.0f;
        if (p < 0.0f) {
            p = 0.0f;
        }
        if (p > 1.0f) {
            p = 1.0f;
        }
        uint32_t fill_col = (ui->predicted == d) ? COL_GOOD : COL_ACCENT;
        draw_text(fb, 396, y + 3, 2, label,
                  ui->predicted == d ? COL_GOOD : COL_TEXT);
        fb_fill(fb, track_x, y + 2, track_w, 13, COL_TRACK);
        int fill_w = (int)((float)track_w * p + 0.5f);
        if (fill_w > 0) {
            fb_fill(fb, track_x, y + 2, fill_w, 13, fill_col);
        }
        char pct[16];
        if (ui->have_probs) {
            double pv = p * 100.0;
            if (pv > 0.0 && pv < 0.05) {
                snprintf(pct, sizeof(pct), "<0.1%%");
            } else {
                snprintf(pct, sizeof(pct), "%.1f%%", pv);
            }
        } else {
            snprintf(pct, sizeof(pct), "-");
        }
        draw_text(fb, pct_x, y + 3, 2, pct, COL_MUTED);
    }

    /* Controls. */
    draw_text(fb, 396, 436, 2, "C CLEAR   P PREDICT   Q QUIT", COL_MUTED);
}

/* ------------------------------------------------------------------ */
/* PPM screenshot                                                     */
/* ------------------------------------------------------------------ */

static int write_ppm(const char *path, const uint32_t *pixels)
{
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return 0;
    }
    int ok = fprintf(f, "P6\n%d %d\n255\n", FB_W, FB_H) > 0;
    unsigned char row[FB_W * 3];
    for (int y = 0; ok && y < FB_H; y++) {
        for (int x = 0; x < FB_W; x++) {
            uint32_t c = pixels[(size_t)y * FB_W + (size_t)x];
            row[x * 3 + 0] = (unsigned char)((c >> 16) & 0xFFu);
            row[x * 3 + 1] = (unsigned char)((c >> 8) & 0xFFu);
            row[x * 3 + 2] = (unsigned char)(c & 0xFFu);
        }
        if (fwrite(row, 1, sizeof(row), f) != sizeof(row)) {
            ok = 0;
        }
    }
    if (fclose(f) != 0) {
        ok = 0;
    }
    if (!ok) {
        remove(path);
    }
    return ok;
}

static void print_help(void)
{
    puts("Usage: mnist-c-gui [options]\n"
         "\n"
         "Draw a digit with the left mouse button; the CNN predicts it after a\n"
         "short pause. Keys: C clear, P or Enter predict, Q or Esc quit.\n"
         "\n"
         "Options:\n"
         "  --model FILE        Model file (default: models/mnist-cnn.model)\n"
         "  --data-dir DIR      MNIST IDX directory for --demo-index (default: data/mnist)\n"
         "  --demo-index N      Load test image N into the canvas\n"
         "  --demo-image FILE   Load a 28x28 PGM image into the canvas\n"
         "  --screenshot FILE   Render one frame to a P6 PPM file and exit\n"
         "  --help              Show this help\n"
         "  --version           Show version\n");
}

/* ------------------------------------------------------------------ */
/* Prediction helper                                                  */
/* ------------------------------------------------------------------ */

typedef struct {
    Cnn *model;
    CnnWorkspace *ws;
} Predictor;

static void predictor_clear(UiState *ui)
{
    memset(ui->probs, 0, sizeof(ui->probs));
    ui->predicted = -1;
    ui->have_probs = 0;
}

static void run_prediction(Predictor *p, const float *canvas, UiState *ui)
{
    float img[PREP_PIXELS];
    if (!preprocess_image(canvas, CANVAS_SIDE, CANVAS_SIDE, img)) {
        predictor_clear(ui);
        return;
    }
    int pred = cnn_predict_ws(p->model, img, p->ws, ui->probs);
    if (pred < 0) {
        predictor_clear(ui);
        return;
    }
    ui->predicted = pred;
    ui->have_probs = 1;
}

/* ------------------------------------------------------------------ */
/* Main                                                               */
/* ------------------------------------------------------------------ */

typedef struct {
    int argc;
    char **argv;
    int i;
} ArgCursor;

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

int main(int argc, char **argv)
{
    const char *model_path = "models/mnist-cnn.model";
    const char *data_dir = "data/mnist";
    const char *demo_image = NULL;
    const char *screenshot = NULL;
    long demo_index = -1;

    ArgCursor c = {argc, argv, 1};
    while (c.i < argc) {
        const char *val = NULL;
        int r;
        const char *arg = argv[c.i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_help();
            return 0;
        }
        if (strcmp(arg, "--version") == 0) {
            printf("mnist-c-gui %s\n", MNISTC_VERSION);
            return 0;
        }
        if ((r = take_opt(&c, "--model", &val)) != 0) {
            if (r < 0 || val[0] == '\0') {
                fprintf(stderr, "mnist-c-gui: error: --model requires a value\n");
                return 2;
            }
            model_path = val;
        } else if ((r = take_opt(&c, "--data-dir", &val)) != 0) {
            if (r < 0 || val[0] == '\0') {
                fprintf(stderr, "mnist-c-gui: error: --data-dir requires a value\n");
                return 2;
            }
            data_dir = val;
        } else if ((r = take_opt(&c, "--screenshot", &val)) != 0) {
            if (r < 0 || val[0] == '\0') {
                fprintf(stderr, "mnist-c-gui: error: --screenshot requires a value\n");
                return 2;
            }
            screenshot = val;
        } else if ((r = take_opt(&c, "--demo-image", &val)) != 0) {
            if (r < 0 || val[0] == '\0') {
                fprintf(stderr, "mnist-c-gui: error: --demo-image requires a value\n");
                return 2;
            }
            demo_image = val;
        } else if ((r = take_opt(&c, "--demo-index", &val)) != 0) {
            if (r < 0) {
                fprintf(stderr, "mnist-c-gui: error: --demo-index requires a value\n");
                return 2;
            }
            char *end = NULL;
            long v = strtol(val, &end, 10);
            if (end == val || *end != '\0' || v < 0 || v > 100000000L) {
                fprintf(stderr, "mnist-c-gui: error: invalid --demo-index '%s'\n",
                        val);
                return 2;
            }
            demo_index = v;
        } else {
            fprintf(stderr, "mnist-c-gui: error: unknown argument '%s'\n", arg);
            fprintf(stderr, "Try 'mnist-c-gui --help' for usage.\n");
            return 2;
        }
        c.i++;
    }
    if (demo_image != NULL && demo_index >= 0) {
        fprintf(stderr,
                "mnist-c-gui: error: --demo-image and --demo-index are mutually exclusive\n");
        return 2;
    }

    char err[512];
    Cnn *model = cnn_load(model_path, err, sizeof(err));
    if (model == NULL) {
        fprintf(stderr, "mnist-c-gui: error: %s\n", err);
        fprintf(stderr, "Train a model first (mnist-c train) or pass --model FILE.\n");
        return 1;
    }
    Predictor pred;
    pred.model = model;
    pred.ws = cnn_workspace_create(model);
    if (pred.ws == NULL) {
        fprintf(stderr, "mnist-c-gui: error: out of memory\n");
        cnn_free(model);
        return 1;
    }

    float *canvas = calloc((size_t)CANVAS_SIDE * CANVAS_SIDE, sizeof(float));
    uint32_t *fb = malloc(sizeof(uint32_t) * FB_W * FB_H);
    uint32_t *readback = malloc(sizeof(uint32_t) * FB_W * FB_H);
    if (canvas == NULL || fb == NULL || readback == NULL) {
        fprintf(stderr, "mnist-c-gui: error: out of memory\n");
        free(canvas);
        free(fb);
        free(readback);
        cnn_workspace_free(pred.ws);
        cnn_free(model);
        return 1;
    }

    /* Load an optional demo digit into the canvas before opening the window. */
    int demo_true_label = -1;
    int exit_code = 0;
    if (demo_image != NULL || demo_index >= 0) {
        float src28[PREP_PIXELS];
        if (demo_image != NULL) {
            PgmImage pgm;
            if (!pgm_load(demo_image, &pgm, err, sizeof(err))) {
                fprintf(stderr, "mnist-c-gui: error: %s\n", err);
                exit_code = 1;
                goto cleanup;
            }
            for (int i = 0; i < PREP_PIXELS; i++) {
                src28[i] = (float)pgm.pixels[i] * (1.0f / 255.0f);
            }
        } else {
            char img_path[1024];
            char lab_path[1024];
            snprintf(img_path, sizeof(img_path), "%s/t10k-images-idx3-ubyte",
                     data_dir);
            snprintf(lab_path, sizeof(lab_path), "%s/t10k-labels-idx1-ubyte",
                     data_dir);
            IdxImages imgs;
            IdxLabels labs;
            if (!idx_load_images(img_path, &imgs, err, sizeof(err))) {
                fprintf(stderr, "mnist-c-gui: error: %s\n", err);
                exit_code = 1;
                goto cleanup;
            }
            if (!idx_load_labels(lab_path, &labs, err, sizeof(err))) {
                fprintf(stderr, "mnist-c-gui: error: %s\n", err);
                idx_free_images(&imgs);
                exit_code = 1;
                goto cleanup;
            }
            if (imgs.rows != 28 || imgs.cols != 28 || imgs.count != labs.count) {
                fprintf(stderr, "mnist-c-gui: error: unexpected IDX dimensions\n");
                idx_free_images(&imgs);
                idx_free_labels(&labs);
                exit_code = 1;
                goto cleanup;
            }
            if ((uint64_t)demo_index >= (uint64_t)imgs.count) {
                fprintf(stderr,
                        "mnist-c-gui: error: --demo-index %ld out of range (0..%u)\n",
                        demo_index, (unsigned)(imgs.count - 1));
                idx_free_images(&imgs);
                idx_free_labels(&labs);
                exit_code = 1;
                goto cleanup;
            }
            const uint8_t *p = imgs.data + (size_t)demo_index * PREP_PIXELS;
            for (int i = 0; i < PREP_PIXELS; i++) {
                src28[i] = (float)p[i] * (1.0f / 255.0f);
            }
            demo_true_label = (int)labs.data[demo_index];
            idx_free_images(&imgs);
            idx_free_labels(&labs);
        }
        preprocess_upscale(src28, canvas, CANVAS_SIDE);
    }

    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "mnist-c-gui: error: SDL_Init failed: %s\n",
                SDL_GetError());
        exit_code = 1;
        goto cleanup;
    }
    SDL_Window *win = SDL_CreateWindow("mnist-c-gui", SDL_WINDOWPOS_CENTERED,
                                       SDL_WINDOWPOS_CENTERED, FB_W, FB_H, 0);
    if (win == NULL) {
        fprintf(stderr, "mnist-c-gui: error: SDL_CreateWindow failed: %s\n",
                SDL_GetError());
        SDL_Quit();
        exit_code = 1;
        goto cleanup;
    }
    SDL_Renderer *ren = SDL_CreateRenderer(win, -1, SDL_RENDERER_SOFTWARE);
    if (ren == NULL) {
        ren = SDL_CreateRenderer(win, -1, 0);
    }
    if (ren == NULL) {
        fprintf(stderr, "mnist-c-gui: error: SDL_CreateRenderer failed: %s\n",
                SDL_GetError());
        SDL_DestroyWindow(win);
        SDL_Quit();
        exit_code = 1;
        goto cleanup;
    }
    SDL_Texture *tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_ARGB8888,
                                         SDL_TEXTUREACCESS_STREAMING, FB_W,
                                         FB_H);
    if (tex == NULL) {
        fprintf(stderr, "mnist-c-gui: error: SDL_CreateTexture failed: %s\n",
                SDL_GetError());
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_Quit();
        exit_code = 1;
        goto cleanup;
    }

    UiState ui;
    predictor_clear(&ui);
    int have_demo = (demo_image != NULL || demo_index >= 0);
    if (have_demo) {
        run_prediction(&pred, canvas, &ui);
    }

    if (screenshot != NULL) {
        render_ui(fb, canvas, &ui);
        SDL_UpdateTexture(tex, NULL, fb, FB_W * 4);
        SDL_RenderClear(ren);
        SDL_RenderCopy(ren, tex, NULL, NULL);
        SDL_RenderPresent(ren);
        /* Read the rendered frame back from SDL (real screenshot); fall back
         * to the software framebuffer if the driver cannot read pixels. */
        const uint32_t *pixels = fb;
        if (SDL_RenderReadPixels(ren, NULL, SDL_PIXELFORMAT_ARGB8888, readback,
                                 FB_W * 4) == 0) {
            pixels = readback;
        }
        if (!write_ppm(screenshot, pixels)) {
            fprintf(stderr, "mnist-c-gui: error: cannot write '%s'\n",
                    screenshot);
            exit_code = 1;
        } else if (have_demo) {
            printf("mnist-c-gui: wrote %s (demo digit, predicted %d", screenshot,
                   ui.predicted);
            if (demo_true_label >= 0) {
                printf(", label %d", demo_true_label);
            }
            printf(")\n");
        } else {
            printf("mnist-c-gui: wrote %s\n", screenshot);
        }
        SDL_DestroyTexture(tex);
        SDL_DestroyRenderer(ren);
        SDL_DestroyWindow(win);
        SDL_Quit();
        goto cleanup;
    }

    /* Interactive loop. */
    int drawing = 0;
    int dirty = 0;
    int need_render = 1;
    float last_x = 0.0f, last_y = 0.0f;
    Uint64 last_stroke_ms = 0;
    int running = 1;
    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_QUIT) {
                running = 0;
            } else if (ev.type == SDL_KEYDOWN) {
                SDL_Keycode key = ev.key.keysym.sym;
                if (key == SDLK_ESCAPE || key == SDLK_q) {
                    running = 0;
                } else if (key == SDLK_c) {
                    memset(canvas, 0,
                           sizeof(float) * CANVAS_SIDE * CANVAS_SIDE);
                    predictor_clear(&ui);
                    drawing = 0;
                    dirty = 0;
                    need_render = 1;
                } else if (key == SDLK_p || key == SDLK_RETURN ||
                           key == SDLK_KP_ENTER) {
                    run_prediction(&pred, canvas, &ui);
                    dirty = 0;
                    need_render = 1;
                }
            } else if (ev.type == SDL_MOUSEBUTTONDOWN &&
                       ev.button.button == SDL_BUTTON_LEFT) {
                int mx = ev.button.x;
                int my = ev.button.y;
                if (mx >= CANVAS_X && mx < CANVAS_X + CANVAS_DISP &&
                    my >= CANVAS_Y && my < CANVAS_Y + CANVAS_DISP) {
                    float lx = ((float)(mx - CANVAS_X) + 0.5f) *
                               (float)CANVAS_SIDE / (float)CANVAS_DISP;
                    float ly = ((float)(my - CANVAS_Y) + 0.5f) *
                               (float)CANVAS_SIDE / (float)CANVAS_DISP;
                    drawing = 1;
                    last_x = lx;
                    last_y = ly;
                    stamp_brush(canvas, lx, ly, BRUSH_RADIUS);
                    dirty = 1;
                    need_render = 1;
                }
            } else if (ev.type == SDL_MOUSEMOTION && drawing) {
                if ((ev.motion.state & SDL_BUTTON_LMASK) != 0) {
                    float lx = ((float)(ev.motion.x - CANVAS_X) + 0.5f) *
                               (float)CANVAS_SIDE / (float)CANVAS_DISP;
                    float ly = ((float)(ev.motion.y - CANVAS_Y) + 0.5f) *
                               (float)CANVAS_SIDE / (float)CANVAS_DISP;
                    if (lx < 0.0f) {
                        lx = 0.0f;
                    }
                    if (ly < 0.0f) {
                        ly = 0.0f;
                    }
                    if (lx > (float)CANVAS_SIDE - 0.01f) {
                        lx = (float)CANVAS_SIDE - 0.01f;
                    }
                    if (ly > (float)CANVAS_SIDE - 0.01f) {
                        ly = (float)CANVAS_SIDE - 0.01f;
                    }
                    draw_segment(canvas, last_x, last_y, lx, ly);
                    last_x = lx;
                    last_y = ly;
                    dirty = 1;
                    need_render = 1;
                } else {
                    drawing = 0;
                }
            } else if (ev.type == SDL_MOUSEBUTTONUP &&
                       ev.button.button == SDL_BUTTON_LEFT) {
                if (drawing) {
                    drawing = 0;
                    last_stroke_ms = SDL_GetTicks64();
                }
            }
        }
        if (dirty && !drawing &&
            SDL_GetTicks64() - last_stroke_ms >= AUTO_PREDICT_MS) {
            run_prediction(&pred, canvas, &ui);
            dirty = 0;
            need_render = 1;
        }
        if (need_render) {
            render_ui(fb, canvas, &ui);
            SDL_UpdateTexture(tex, NULL, fb, FB_W * 4);
            SDL_RenderClear(ren);
            SDL_RenderCopy(ren, tex, NULL, NULL);
            SDL_RenderPresent(ren);
            need_render = 0;
        }
        SDL_Delay(5);
    }

    SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_Quit();

cleanup:
    free(canvas);
    free(fb);
    free(readback);
    cnn_workspace_free(pred.ws);
    cnn_free(model);
    return exit_code;
}
