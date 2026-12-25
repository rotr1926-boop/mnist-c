/* Digit preprocessing shared by the CLI and the SDL2 GUI (no SDL dependency). */
#ifndef MNISTC_PREPROCESS_H
#define MNISTC_PREPROCESS_H

#define PREP_SIDE 28
#define PREP_PIXELS (PREP_SIDE * PREP_SIDE)
#define PREP_BOX 20
#define PREP_INK_THRESHOLD 0.05f

/*
 * Convert a grayscale ink map (values in [0,1], row-major, w*h) into a
 * 28x28 MNIST-style image:
 *   1. find the bounding box of ink (value > PREP_INK_THRESHOLD),
 *   2. crop to it and scale the longest side to PREP_BOX (20) pixels while
 *      preserving aspect ratio (area/box resampling),
 *   3. paste into a 28x28 black canvas so the center of mass sits at the
 *      canvas centre, clamped so the scaled digit stays fully inside,
 *   4. clamp values to [0,1].
 * If the canvas has no ink, out is filled with zeros.
 * Returns 1 if ink was found, 0 if the canvas was empty (or arguments were
 * invalid, in which case out is zeroed).
 */
int preprocess_image(const float *src, int w, int h, float *out);

/*
 * Bilinearly upscale a 28x28 normalised digit into a square canvas of
 * canvas_size x canvas_size pixels (row-major floats). Used by the GUI demo
 * to simulate what a drawn digit looks like on the 280x280 drawing canvas,
 * and by the preprocessing benchmark tool.
 */
void preprocess_upscale(const float *src28, float *canvas, int canvas_size);

#endif
