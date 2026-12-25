# mnist-c

Handwritten digit recognition **from scratch in C11**: a small LeNet-style
convolutional neural network with exact backpropagation, an Adam trainer, a
versioned binary model format, a command line tool for training / evaluation /
prediction, and an SDL2 drawing window where you write a digit with the mouse
and watch the network classify it. No Python at runtime, no ML or math
libraries: only libc, libm, optional OpenMP and SDL2 (GUI only).

![mnist-c-gui showing a drawn 7 with 100% confidence](docs/screenshots/gui.png)

*A headless screenshot of the SDL2 GUI (`mnist-c-gui --demo-index 0 --screenshot`),
rendered under Xvfb. A second example is in
[`docs/screenshots/gui-9.png`](docs/screenshots/gui-9.png).*

## Features

- **CNN implemented from scratch** (`src/cnn.c`): conv 3x3 same-padding + ReLU,
  max-pool 2x2 with argmax routing, dense + ReLU, softmax cross-entropy; full
  forward and backward passes for every layer.
- **Adam optimizer** with bias correction, He normal initialisation, PCG32
  seeded RNG; training with the same seed, thread count and data is
  reproducible.
- **Optional OpenMP** (auto-detected by the Makefile, serial fallback with
  `make OPENMP=0`).
- **Compact trained model** committed at `models/mnist-cnn.model` (208 616
  bytes, 52 138 parameters), reaching **98.92% accuracy on the 10 000 MNIST
  test images**.
- **Robust model file format**: magic + version + architecture + metadata +
  CRC32 + parameter count; truncated, corrupted, wrong-magic and
  count-mismatched files are rejected with a clear error.
- **CLI** `mnist-c`: `train`, `eval` (per-digit accuracy and optional 10x10
  confusion matrix), `predict` (28x28 PGM or IDX image, ASCII preview).
- **Drawing GUI** `mnist-c-gui` (SDL2): 280x280 logical ink canvas with an
  anti-aliased round brush and interpolated strokes, auto-prediction 300 ms
  after the last stroke, big predicted digit, confidence and probability bars.
- **MNIST-style preprocessing** module shared by the GUI and benchmark:
  bounding-box crop, aspect-preserving scale of the longest side to 20 px with
  area resampling, centre-of-mass placement in a 28x28 canvas.
- **MNIST IDX loader** with strict header/size validation and a download script
  with MD5 + SHA-256 checks, plus a small committed stratified subset so tests
  and CI never need the full dataset.
- **Tests**: 19 C unit tests (including finite-difference gradient checks for
  every layer and for the whole network), 8 integration tests, and a sanitizer
  test target (ASan + UBSan + LSan).

## Repository layout

```
src/        C library modules and entry points
  rng.[ch]          PCG32 RNG, uniform + Box-Muller normal
  idx.[ch]          MNIST IDX parser (images and labels)
  pgm.[ch]          strict 28x28 P5/P2 PGM loader
  preprocess.[ch]   bounding box, area resampling, centre-of-mass framing
  cnn.[ch]          layers, forward/backward, Adam, training, eval, serialisation
  cli.c             mnist-c entry point (train / eval / predict)
  gui.c             mnist-c-gui SDL2 application
tests/      test_core.c (C unit tests), integration.py (stdlib Python tests)
tools/      eval_preprocess.c (GUI preprocessing benchmark)
scripts/    download-mnist.sh, make-mini-subset.py, make-screenshots.sh
data/       committed mini subset + data/README.md (full MNIST stays gitignored)
models/     mnist-cnn.model (trained, committed)
docs/       screenshots
```

## Quick start

Requirements: a C11 compiler, `make`, `libm`; SDL2 (`libsdl2-dev`) and
`pkg-config` for the GUI; `curl`, `gzip`, `md5sum`, `sha256sum` for the data
script; Python 3 (stdlib only) for the integration tests; `xvfb-run` and
ImageMagick are optional (headless GUI screenshot / PNG conversion).

```bash
# 1. Build the CLI and the GUI
make            # build/mnist-c
make gui        # build/mnist-c-gui  (needs SDL2 via pkg-config)

# 2. Get the full MNIST data into data/mnist/ (checksum-verified)
./scripts/download-mnist.sh

# 3. Train (8 epochs on all 60 000 training images; saves models/mnist-cnn.model)
./build/mnist-c train --data-dir data/mnist --epochs 8 --batch-size 64 \
    --lr 0.001 --seed 1234 --save models/mnist-cnn.model

# 4. Evaluate on all 10 000 test images with the confusion matrix
./build/mnist-c eval --model models/mnist-cnn.model --data-dir data/mnist \
    --split test --confusion

# 5. Classify one digit
./build/mnist-c predict --model models/mnist-cnn.model \
    --idx data/mnist/t10k-images-idx3-ubyte --index 0 --ascii

# 6. Draw a digit in the GUI (the committed model is used by default)
./build/mnist-c-gui
```

The committed model can be used immediately; training is only needed if you
want to reproduce or change it. The GUI looks for `models/mnist-cnn.model` by
default and accepts `--model FILE`.

### GUI controls

- **Left mouse drag**: draw on the canvas (white anti-aliased round brush on
  black, straight segments interpolated between mouse positions).
- **C**: clear the canvas and prediction.
- **P** or **Enter**: predict immediately.
- **Q** or **Esc**, or close the window: quit.
- Prediction also runs automatically about 300 ms after drawing stops.

Other GUI options: `--model FILE`, `--data-dir DIR`, `--demo-index N` (load
MNIST test image N into the canvas), `--demo-image FILE.pgm`, `--screenshot
FILE.ppm` (render one frame and exit), `--help`, `--version`. The committed
screenshots were produced with:

```bash
make gui
bash scripts/make-screenshots.sh docs/screenshots/gui.png 0
bash scripts/make-screenshots.sh docs/screenshots/gui-9.png 7
```

`scripts/make-screenshots.sh` runs the GUI under `xvfb-run` (never on the
desktop display), reads the frame back from SDL and converts the PPM to PNG.

## CLI reference

Expected data directory layout (raw IDX files, exactly these names):

```
data/mnist/train-images-idx3-ubyte   (60 000 x 28 x 28, magic 0x00000803)
data/mnist/train-labels-idx1-ubyte   (60 000, magic 0x00000801)
data/mnist/t10k-images-idx3-ubyte    (10 000 x 28 x 28)
data/mnist/t10k-labels-idx1-ubyte    (10 000)
```

`scripts/download-mnist.sh` produces exactly this layout. Image values are
normalised to `[0,1]` by dividing by 255; labels outside 0..9 are rejected.

### `mnist-c train`

```
mnist-c train [--data-dir DIR] [--epochs N] [--batch-size B] [--lr X]
              [--seed S] [--save FILE] [--train-limit N] [--test-limit N]
              [--quiet]
```

Defaults: `--data-dir data/mnist`, `--epochs 8`, `--batch-size 64`,
`--lr 0.001`, `--seed 1234`, `--save models/mnist-cnn.model`,
`--train-limit 0` (all), `--test-limit 0` (all). `--quiet` suppresses
per-epoch progress and prints only a final one-line summary. If the test files
are absent, training still works and per-epoch test evaluation is skipped.
After every epoch the mean training loss, training accuracy over the epoch,
test loss/accuracy (if test data is present) and elapsed time are printed.

### `mnist-c eval`

```
mnist-c eval [--model FILE] [--data-dir DIR] [--split test|train]
             [--limit N] [--confusion] [--threads T]
```

Defaults: `--model models/mnist-cnn.model`, `--data-dir data/mnist`,
`--split test`, `--limit 0` (all), `--threads 0` (auto). Prints model metadata,
mean cross-entropy loss, overall accuracy, per-digit accuracy for all ten
digits, and with `--confusion` the 10x10 confusion matrix (rows = true digit,
columns = predicted digit).

### `mnist-c predict`

```
mnist-c predict [--model FILE] --image FILE.pgm [--ascii]
mnist-c predict [--model FILE] --idx FILE --index N [--ascii]
```

`--image` accepts a 28x28 PGM in P5 (binary) or P2 (ASCII) form with maxval
255. `--idx` selects image N (zero-based) from an IDX image file (must be
28x28). Output: predicted digit, confidence and all ten probabilities sorted
from highest to lowest; `--ascii` also renders the 28x28 input in the terminal.

Exit codes: 0 on success, 1 on data/model/runtime errors, 2 on usage errors.
`mnist-c --help`, `mnist-c --version`, `mnist-c <command> --help` are available.

### Extra tool: `eval-preprocess`

Built by `make tools` (and as part of `make test`). It measures classification
accuracy when MNIST digits are passed through the GUI's preprocessing path:

```
build/eval-preprocess --model models/mnist-cnn.model --data-dir data/mnist \
    --limit 1000            # upscale to 280x280 canvas -> preprocess_image()
build/eval-preprocess ... --direct   # raw 28x28 -> preprocess_image()
```

## Architecture and math

Input is a single 28x28 grayscale image normalised to `[0,1]`. The network is a
compact LeNet-like CNN; the width configuration of the committed model is
`c1=8`, `c2=16`, `hidden=64`:

| Stage | Operation | Output shape | Parameters |
|---|---|---|---:|
| Input | - | 1 x 28 x 28 | - |
| Conv1 | 8 filters 3x3, same padding, ReLU | 8 x 28 x 28 | 8*9 + 8 = 80 |
| Pool1 | max 2x2, stride 2 | 8 x 14 x 14 | 0 |
| Conv2 | 16 filters 3x3, same padding, ReLU | 16 x 14 x 14 | 16*8*9 + 16 = 1168 |
| Pool2 | max 2x2, stride 2 | 16 x 7 x 7 | 0 |
| Flatten | - | 784 | 0 |
| Dense1 | 64 units, ReLU | 64 | 784*64 + 64 = 50240 |
| Dense2 | 10 logits | 10 | 64*10 + 10 = 650 |
| Softmax | cross-entropy loss | 10 | 0 |

Total: **52 138 parameters** (208 552 bytes of float32 weights).

**Forward pass.** Conv layers use zero padding of 1, stride 1, so spatial size
is preserved. For output channel `o` at `(y,x)`:
`z[o,y,x] = b[o] + sum_{c,ky,kx} x_pad[c, y+ky, x+kx] * w[o,c,ky,kx]`, followed
by `a = max(0, z)`. Max-pool takes the maximum of each non-overlapping 2x2
block and stores the winning offset (0..3) per output element. Dense layers
compute `z = W x + b` (ReLU on the hidden layer). Softmax subtracts the maximum
logit for numerical stability; loss is `-log p[label]`.

**Backpropagation.** Gradients are exact and checked numerically in
`tests/test_core.c`:

- Softmax + cross-entropy: `dL/dz = p - one_hot(label)`.
- Dense: `dW[o,i] += dz[o] * x[i]`, `db[o] += dz[o]`,
  `dx[i] = sum_o W[o,i] * dz[o]` (with `dz = da` for ReLU units with `z > 0`,
  else 0).
- Max-pool: each `dout` is routed to the stored argmax position; all other
  positions get zero.
- Conv: `dz = da` where the saved pre-activation `z > 0`; then
  `dW[o,c,ky,kx] += dz[o,y,x] * x_pad[c,y+ky,x+kx]`,
  `db[o] += sum_{y,x} dz[o,y,x]`, and
  `dx_pad[c,y+ky,x+kx] += dz[o,y,x] * W[o,c,ky,kx]`.

**Optimiser.** Adam with `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, bias
correction `m_hat = m / (1 - beta1^t)`, `v_hat = v / (1 - beta2^t)` and update
`w -= lr * m_hat / (sqrt(v_hat) + eps)`. Gradients accumulated over a
mini-batch are divided by the batch size. Default learning rate is 0.001,
constant for all epochs (no decay or schedule).

**Initialisation and determinism.** Weights use He normal initialisation,
`N(0, sqrt(2 / fan_in))`, biases zero. The RNG is PCG32 seeded from a 64-bit
seed via SplitMix64; it also drives per-epoch Fisher-Yates shuffling and
Box-Muller normal samples. With OpenMP, samples of a mini-batch are processed
in parallel into per-thread gradient buffers and reduced in fixed thread order;
Adam and evaluation use deterministic per-element/fixed-order reductions. On a
given machine and thread count, training with the same seed and data produces
a byte-identical model file (tested in `tests/integration.py`). Different
thread counts can change floating-point rounding slightly.

**OpenMP.** The Makefile probes the compiler for `-fopenmp`; if supported it
enables OpenMP for mini-batch forward/backward, Adam updates and evaluation.
If unavailable (or with `make OPENMP=0`) everything falls back to serial
execution; the code compiles and runs identically without OpenMP.

## Model file format

`models/mnist-cnn.model` is a fixed little-endian binary file:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | magic `MNCNNMDL` |
| 8 | 4 | format version (`1`) |
| 12 | 4 | `c1` (conv1 channels) |
| 16 | 4 | `c2` (conv2 channels) |
| 20 | 4 | `hidden` (dense1 units) |
| 24 | 4 | input height (must be 28) |
| 28 | 4 | input width (must be 28) |
| 32 | 4 | number of classes (must be 10) |
| 36 | 4 | training epochs (metadata) |
| 40 | 4 | batch size (metadata) |
| 44 | 4 | training seed (metadata) |
| 48 | 4 | learning rate as IEEE-754 float32 (metadata) |
| 52 | 4 | CRC32 (IEEE) of the weight payload bytes |
| 56 | 8 | `n_params` (uint64) |
| 64 | 4 * `n_params` | float32 weights in order: conv1 W, conv1 b, conv2 W, conv2 b, dense1 W, dense1 b, dense2 W, dense2 b |

The committed model is `64 + 4 * 52138 = 208 616` bytes. On load the program
validates the magic, version, architecture bounds, fixed 28x28/10 shape,
parameter count against the architecture, exact file size, CRC32 and that every
weight is finite. Any mismatch is rejected with an error message and non-zero
exit code; no partial model is returned.

## Drawing and preprocessing

In the GUI, the mouse draws on a **280x280 float ink canvas** (logical; shown
at 336x336 in the 840x460 window). Each mouse move draws a line segment to the
previous position with interpolated anti-aliased round brush stamps (radius
10 px; maximum coverage per pixel, so overlapping strokes do not saturate past
1.0). The canvas is converted to a network input by `preprocess_image()`
(`src/preprocess.c`, no SDL dependency):

1. Find the bounding box of pixels with value `> 0.05`; if none, the canvas is
   empty and the GUI shows "no input".
2. Crop to that box and scale the **longest side to 20 px**, preserving aspect
   ratio (rounded dimensions clamped to 1..20). Resampling is an area/box
   filter: each destination pixel is the area-weighted average of the source
   region it covers (works for downscaling and upscaling).
3. Compute the intensity-weighted centre of mass of the scaled crop and paste
   it into a 28x28 zero canvas so its centre of mass lands on (14, 14);
   the paste offset is clamped so the 20 px box always fits inside 28x28.
4. Clamp values to `[0,1]`; the resulting 784 floats are the network input.

This mirrors the standard MNIST framing (20 px glyph box centred by centre of
mass) and is what the GUI applies to every drawn digit. `preprocess_upscale()`
in the same module bilinearly enlarges a 28x28 MNIST digit to a 280x280 canvas;
`--demo-index`, `--demo-image` and `eval-preprocess` use it to exercise the
same path as freehand drawing. Unit tests cover empty canvases, aspect ratio,
translation and scale invariance, bounding-box size and centre-of-mass
placement.

## Results (measured)

All numbers below were measured on this Linux x86-64 machine with 16 logical
CPUs, gcc 16.2.1, `-O3` and OpenMP enabled. Wall-clock times depend on machine
load.

### Full MNIST training

Reproduce the committed model with (fixed seed 1234, 8 epochs; the recorded run
saved to a temporary path, and the resulting file was copied to
`models/mnist-cnn.model`):

```bash
./build/mnist-c train --data-dir data/mnist --epochs 8 --batch-size 64 \
    --lr 0.001 --seed 1234 --save models/mnist-cnn.model
```

Measured output:

```
Training 8-16-64 CNN (52138 parameters) on 60000 images, 8 epochs, batch 64, lr 0.001, seed 1234, 16 threads
Epoch 1/8  train_loss 0.2236  train_acc 93.32%  test_loss 0.0718  test_acc 97.81%  time 20.3s
Epoch 2/8  train_loss 0.0693  train_acc 97.91%  test_loss 0.0541  test_acc 98.23%  time 20.6s
Epoch 3/8  train_loss 0.0521  train_acc 98.39%  test_loss 0.0421  test_acc 98.64%  time 23.3s
Epoch 4/8  train_loss 0.0391  train_acc 98.81%  test_loss 0.0460  test_acc 98.47%  time 24.8s
Epoch 5/8  train_loss 0.0317  train_acc 98.96%  test_loss 0.0399  test_acc 98.74%  time 23.9s
Epoch 6/8  train_loss 0.0269  train_acc 99.11%  test_loss 0.0379  test_acc 98.75%  time 23.9s
Epoch 7/8  train_loss 0.0211  train_acc 99.31%  test_loss 0.0364  test_acc 98.71%  time 24.7s
Epoch 8/8  train_loss 0.0185  train_acc 99.38%  test_loss 0.0388  test_acc 98.92%  time 22.5s
Training complete in 185.6s; model saved to models/mnist-cnn.model
Final test accuracy: 98.92% (9892/10000), loss 0.0388
```

- **Training wall-clock time:** 185.6 s for 8 epochs on 60 000 images
  (about 23.2 s per epoch on average).
- **Final test accuracy:** **98.92%** (9892 / 10 000), mean test loss 0.0388.

Re-running `eval` on the committed model gives the same numbers:

```
$ ./build/mnist-c eval --model models/mnist-cnn.model --data-dir data/mnist --split test --confusion
Model: models/mnist-cnn.model (architecture 8-16-64, 52138 parameters, trained 8 epochs)
Split: test  images: 10000
Loss: 0.0388
Accuracy: 98.92% (9892/10000)

Per-digit accuracy:
  digit   correct/total   accuracy
      0      976/980       99.59%
      1     1133/1135      99.82%
      2     1026/1032      99.42%
      3      991/1010      98.12%
      4      974/982       99.19%
      5      880/892       98.65%
      6      937/958       97.81%
      7     1018/1028      99.03%
      8      963/974       98.87%
      9      994/1009      98.51%

Confusion matrix (rows = true digit, columns = predicted digit):
true\pred     0     1     2     3     4     5     6     7     8     9
        0   976     1     1     0     0     0     0     0     1     1
        1     0  1133     1     0     0     0     0     1     0     0
        2     0     1  1026     0     1     0     0     3     1     0
        3     0     0    10   991     0     2     0     2     2     3
        4     0     0     2     0   974     0     1     0     0     5
        5     2     0     0     6     0   880     1     0     2     1
        6     8     4     1     1     3     1   937     0     3     0
        7     0     3     4     0     0     0     0  1018     1     2
        8     3     0     4     0     0     0     0     1   963     3
        9     0     1     0     1     6     2     0     2     3   994
```

On the committed 500-image stratified mini test subset, the same model gets
**99.00%** (495/500, loss 0.0403).

### GUI preprocessing benchmark

`eval-preprocess` pushes test digits through the drawing-canvas pipeline
(bilinear 28x28 -> 280x280 upscale, then `preprocess_image()` back to 28x28)
before classification:

| Sample | Pipeline | Accuracy |
|---|---|---:|
| first 200 test images | 280x280 canvas -> `preprocess_image()` | 98.00% (196/200) |
| first 1000 test images | 280x280 canvas -> `preprocess_image()` | 97.70% (977/1000) |
| first 200 test images | raw 28x28 -> `preprocess_image()` (`--direct`) | 98.00% (196/200) |
| first 1000 test images | raw 28x28 -> `preprocess_image()` (`--direct`) | 97.90% (979/1000) |

The demo pipeline is a conservative synthetic test: it upscales and then
resamples each digit, softening strokes slightly. The un-preprocessed test
accuracy of the same model is 98.92%; the ~1.2 point difference on 1000 digits
reflects that resampling, not a different network. Real mouse strokes have
sharper edges than the bilinearly upscaled demo digits.

## Testing

```bash
make test       # builds what is available, runs unit + integration tests
make test-san   # same tests, built with ASan + UBSan + LSan in build/san/
make demo       # headless GUI screenshot -> docs/screenshots/gui.png
make clean
```

- **Unit tests** (`tests/test_core.c`, 19 tests / 16 192 checks): RNG
  determinism and distribution sanity; IDX valid/malformed/truncated/bad-magic/
  oversized cases; PGM P5/P2 parsing and rejection cases; preprocessing
  (empty canvas, centring, aspect ratio, translation and scale invariance);
  forward shapes and manual reference outputs; finite-difference gradient
  checks for conv+ReLU, max-pool, dense (with and without ReLU), softmax
  cross-entropy and the full CNN; He initialisation and deterministic seeding;
  Adam update arithmetic; model save/load round-trip; rejection of corrupted,
  truncated, wrong-version, wrong-magic, wrong-count and empty model files;
  prediction determinism; loss decrease and exact reproducibility on a tiny
  overfit batch.
- **Integration tests** (`tests/integration.py`, Python standard library only,
  8 tests): CLI help/version/usage errors; exit codes and clean rejection of
  malformed models, IDX files, PGM files and out-of-range indices; evaluation
  of the committed model on the bundled mini test subset (asserts accuracy
  >= 95%, confusion matrix consistency); `predict --idx` and `predict --image`
  with P5/P2 PGMs and `--ascii`; tiny training run from scratch with save ->
  eval -> predict and byte-identical determinism for a fixed seed; the
  preprocessing benchmark; and a headless GUI `--screenshot` smoke test
  (skipped cleanly when neither `xvfb-run` nor the SDL dummy driver works).
- **Sanitizers:** `make test-san` rebuilds everything into `build/san/` with
  `-fsanitize=address,undefined` and leak detection enabled; it runs the same
  unit, integration and GUI screenshot tests. The interactive GUI was also
  checked separately under Xvfb with ASan/LSan using synthetic mouse events
  (no leaks reported).
- CI (`.github/workflows/ci.yml`) runs on `ubuntu-latest`, installs
  `libsdl2-dev`, `xvfb`, `imagemagick` and `pkg-config`, builds CLI + GUI and
  runs `make test` and `make test-san`. It never downloads the full MNIST
  dataset.

## Limitations and roadmap

- CPU-only, straightforward direct convolution loops; no im2col/GEMM, BLAS or
  GPU backend. Training all 8 epochs takes about three minutes on 16 logical
  CPUs; single-threaded training is much slower.
- Fixed architecture family (two 3x3 conv/pool stages, one hidden dense layer)
  and fixed 28x28 single-digit input; no batch normalisation, dropout, weight
  decay or data augmentation, and no learning-rate schedule. Accuracy is
  therefore below state-of-the-art MNIST results.
- Training is deterministic for a fixed seed and thread count, but floating
  point reduction order means different thread counts can yield slightly
  different weights. There is no checkpoint/resume; the final epoch is saved.
- The preprocessing pipeline drops digits touching the canvas edge only by
  clamping the paste offset; extreme aspect ratios and very thin or tiny
  strokes are handled by the fixed 20 px box and fixed brush radius.
- The committed model was tuned on the official train/test split only; there
  is no separate validation set, and the 8-epoch configuration was chosen
  after a few training runs.
- The GUI was smoke-tested headlessly (Xvfb) and with synthetic mouse events;
  it has not been tested on high-DPI or touch/pen tablets. The 5x7 bitmap font
  is built in (no SDL_ttf dependency).
- Model files use CRC32 for corruption detection (not authentication) and
  assume IEEE-754 float32 and 8-bit bytes.
- No Python is used by the binaries; Python appears only in the test harness
  and the mini-subset script.

Possible next steps: im2col + blocking for faster convolutions, a larger
convolutional stack or dropout if more accuracy is needed, an optional
validation split and best-model checkpointing, and pen-pressure-aware brush
width in the GUI.

## License

MIT License, copyright (c) 2026 rotr1926-boop. See [`LICENSE`](LICENSE).
The MNIST dataset is distributed by its original authors; see
[`data/README.md`](data/README.md) for provenance and checksums.
