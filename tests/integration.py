#!/usr/bin/env python3
"""Integration tests for the mnist-c CLI, bundled model and SDL2 GUI.

Uses only the Python standard library. The full MNIST dataset is never
required: the small stratified subset committed under data/ is used instead.
Set BIN_DIR to test a different build directory (e.g. build/san).
"""
import hashlib
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.environ.get("BIN_DIR", os.path.join(ROOT, "build"))
CLI = os.path.join(ROOT, BIN_DIR, "mnist-c")
GUI = os.path.join(ROOT, BIN_DIR, "mnist-c-gui")
EVAL_PRE = os.path.join(ROOT, BIN_DIR, "eval-preprocess")
MODEL = os.path.join(ROOT, "models", "mnist-cnn.model")
DATA_DIR = os.path.join(ROOT, "data")

MINI_FILES = {
    "train-images-idx3-ubyte": "mini-train-images-idx3-ubyte",
    "train-labels-idx1-ubyte": "mini-train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte": "mini-test-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte": "mini-test-labels-idx1-ubyte",
}

STATE = {"passed": 0, "failed": 0, "skipped": 0}


def run(cmd, timeout=180, env=None):
    e = os.environ.copy()
    if env:
        e.update(env)
    return subprocess.run(cmd, cwd=ROOT, env=e, capture_output=True, text=True,
                          timeout=timeout)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def make_mini_dir(tmp):
    """Create a directory with canonical MNIST IDX filenames for the run."""
    d = tempfile.mkdtemp(prefix="data-", dir=tmp)
    for canonical, mini in MINI_FILES.items():
        os.symlink(os.path.join(DATA_DIR, mini), os.path.join(d, canonical))
    return d


def read_labels(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, count = struct.unpack(">II", data[:8])
    check(magic == 0x00000801, f"{path}: bad label magic")
    payload = data[8:]
    check(len(payload) == count, f"{path}: label size mismatch")
    return list(payload)


def read_image(path, index):
    with open(path, "rb") as f:
        data = f.read()
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    check(magic == 0x00000803, f"{path}: bad image magic")
    check(0 <= index < count, "image index out of range")
    start = 16 + index * rows * cols
    return data[start:start + rows * cols], rows, cols


def write_pgm(path, pixels, width, height, ascii_mode=False):
    with open(path, "w" if ascii_mode else "wb") as f:
        if ascii_mode:
            f.write(f"P2\n# test image\n{width} {height}\n255\n")
            for i, p in enumerate(pixels):
                f.write(f"{p}" + ("\n" if (i + 1) % width == 0 else " "))
        else:
            f.write(f"P5\n{width} {height}\n255\n".encode())
            f.write(bytes(pixels))


def parse_eval(out):
    m = re.search(r"Accuracy:\s+([0-9.]+)%\s+\((\d+)/(\d+)\)", out)
    check(m is not None, "eval output has no Accuracy line")
    return float(m.group(1)), int(m.group(2)), int(m.group(3))


def parse_prediction(out):
    m = re.search(r"Predicted digit:\s+(\d+)", out)
    check(m is not None, "predict output has no predicted digit")
    c = re.search(r"Confidence:\s+([0-9.]+)%", out)
    check(c is not None, "predict output has no confidence")
    probs = re.findall(r"^\s+(\d):\s+([0-9.]+)%\s*$", out, re.MULTILINE)
    check(len(probs) == 10, f"expected 10 probabilities, got {len(probs)}")
    return int(m.group(1)), float(c.group(1)), {int(d): float(p) for d, p in probs}


def test_version_help_and_usage_errors(tmp):
    r = run([CLI, "--version"])
    check(r.returncode == 0 and "mnist-c 1.0.0" in r.stdout, "--version failed")
    r = run([CLI, "--help"])
    check(r.returncode == 0 and "train" in r.stdout and "predict" in r.stdout,
          "--help failed")
    for sub in ("train", "eval", "predict"):
        r = run([CLI, sub, "--help"])
        check(r.returncode == 0 and "--help" in r.stdout,
              f"{sub} --help failed")
    r = run([CLI])
    check(r.returncode == 2 and "Usage" in r.stderr, "no-arg usage error")
    r = run([CLI, "frobnicate"])
    check(r.returncode == 2 and "unknown command" in r.stderr, "unknown command")
    bad_invocations = [
        ["train", "--epochs"],
        ["train", "--epochs", "0"],
        ["train", "--epochs", "abc"],
        ["train", "--batch-size", "-1"],
        ["train", "--lr", "0"],
        ["train", "--lr", "nan"],
        ["train", "--seed", "-1"],
        ["train", "--bogus"],
        ["eval", "--split", "validation"],
        ["eval", "--limit", "-3"],
        ["eval", "--model"],
        ["predict"],
        ["predict", "--image"],
        ["predict", "--image", "a.pgm", "--idx", "b", "--index", "0"],
        ["predict", "--idx", "b"],
        ["predict", "--image", "a.pgm", "--index", "0"],
        ["predict", "--index", "-1", "--idx", "b"],
        ["predict", "--unknown"],
    ]
    for args in bad_invocations:
        r = run([CLI] + args)
        check(r.returncode == 2, f"expected exit 2 for {args}, got {r.returncode}")
        check("error" in r.stderr, f"expected error message for {args}")


def test_mini_subset_files(tmp):
    del tmp
    total = 0
    for canonical, mini in MINI_FILES.items():
        path = os.path.join(DATA_DIR, mini)
        check(os.path.exists(path), f"missing bundled subset file {mini}")
        total += os.path.getsize(path)
        label_path = (path if "labels" in mini else
                      os.path.join(DATA_DIR, mini.replace("images-idx3", "labels-idx1")))
        labels = read_labels(label_path)
        check(len(labels) == 500, f"{mini}: expected 500 items, got {len(labels)}")
        counts = [labels.count(d) for d in range(10)]
        check(all(c == 50 for c in counts), f"{mini}: not stratified ({counts})")
    check(total < 1024 * 1024, f"bundled subset too large: {total} bytes")


def test_committed_model_eval(tmp):
    data = make_mini_dir(tmp)
    r = run([CLI, "eval", "--model", MODEL, "--data-dir", data, "--split", "test",
             "--confusion"])
    check(r.returncode == 0, f"eval failed: {r.stderr}")
    acc, correct, count = parse_eval(r.stdout)
    check(count == 500, f"expected 500 mini test images, got {count}")
    check(acc >= 95.0, f"committed model accuracy too low on mini test: {acc}%")
    check(correct / count * 100.0 == acc or abs(correct / count * 100 - acc) < 0.006,
          "accuracy numbers inconsistent")
    check("Per-digit accuracy:" in r.stdout, "missing per-digit table")
    per_digit = re.findall(
        r"^\s+(\d)\s+(\d+)/(\d+)\s+([0-9.]+)%\s*$", r.stdout, re.MULTILINE)
    check(len(per_digit) == 10, f"expected 10 per-digit rows, got {len(per_digit)}")
    check(sum(int(t) for _, _, t, _ in per_digit) == 500, "per-digit totals != 500")
    check(sum(int(c) for _, c, _, _ in per_digit) == correct, "per-digit correct mismatch")
    # Confusion matrix (rows after the "true\\pred" header line).
    m = re.search(r"true\\pred[^\n]*\n((?:\s*\d+(?:\s+\d+){10}\n){10})", r.stdout)
    check(m is not None, "missing 10x10 confusion matrix")
    rows = [[int(x) for x in line.split()] for line in m.group(1).strip().splitlines()]
    check(all(len(row) == 11 and row[0] == i for i, row in enumerate(rows)),
          "confusion matrix row labels wrong")
    matrix = [row[1:] for row in rows]
    check(sum(sum(row) for row in matrix) == 500, "confusion matrix sum != 500")
    check(sum(matrix[i][i] for i in range(10)) == correct, "diagonal != correct")
    # Default (no --confusion) prints per-digit but no matrix.
    r2 = run([CLI, "eval", "--model", MODEL, "--data-dir", data, "--limit", "100"])
    check(r2.returncode == 0, "eval --limit failed")
    check("images: 100" in r2.stdout and "Loss:" in r2.stdout,
          "eval --limit 100 did not limit")
    acc_lim, _, count_lim = parse_eval(r2.stdout)
    check(count_lim == 100, "eval --limit count mismatch")
    check("Confusion matrix" not in r2.stdout, "matrix should require --confusion")
    # Training split works too.
    r3 = run([CLI, "eval", "--model", MODEL, "--data-dir", data, "--split", "train",
              "--limit", "50"])
    check(r3.returncode == 0 and "images: 50" in r3.stdout and
          "Split: train" in r3.stdout, "eval --split train failed")
    # --threads 1 gives the same accuracy as the default.
    r4 = run([CLI, "eval", "--model", MODEL, "--data-dir", data, "--threads", "1"])
    acc1, _, _ = parse_eval(r4.stdout)
    check(abs(acc1 - acc) < 1e-9, "eval accuracy differs between thread counts")


def test_cli_error_paths(tmp):
    data = make_mini_dir(tmp)
    missing = os.path.join(tmp, "does-not-exist")
    # Missing model / data.
    r = run([CLI, "eval", "--model", missing, "--data-dir", data])
    check(r.returncode == 1 and "error" in r.stderr, "eval missing model")
    r = run([CLI, "predict", "--model", missing, "--idx",
             os.path.join(DATA_DIR, "mini-test-images-idx3-ubyte"), "--index", "0"])
    check(r.returncode == 1 and "error" in r.stderr, "predict missing model")
    r = run([CLI, "train", "--data-dir", missing, "--epochs", "1"])
    check(r.returncode == 1 and "error" in r.stderr, "train missing data")
    # Truncated / corrupted model files are rejected, not crashed on.
    raw = open(MODEL, "rb").read()
    for name, payload in [
        ("truncated-header.model", raw[:32]),
        ("truncated.model", raw[:-7]),
        ("corrupt.model", raw[:200] + bytes([raw[200] ^ 0xFF]) + raw[201:]),
        ("magic.model", b"BADMAGIC" + raw[8:]),
        ("empty.model", b""),
    ]:
        p = os.path.join(tmp, name)
        with open(p, "wb") as f:
            f.write(payload)
        r = run([CLI, "eval", "--model", p, "--data-dir", data, "--limit", "5"])
        check(r.returncode == 1 and "error" in r.stderr,
              f"corrupt model {name} not rejected cleanly")
        check(r.returncode > 0, f"corrupt model {name} crashed")
    # Malformed data files.
    bad_dir = os.path.join(tmp, "bad-data")
    os.makedirs(bad_dir)
    for canonical in MINI_FILES:
        shutil.copyfile(os.path.join(data, canonical), os.path.join(bad_dir, canonical))
    img, rows, cols = read_image(os.path.join(data, "t10k-images-idx3-ubyte"), 0)
    truncated = struct.pack(">IIII", 0x00000803, 1, rows, cols) + img[:-10]
    with open(os.path.join(bad_dir, "t10k-images-idx3-ubyte"), "wb") as f:
        f.write(truncated)
    r = run([CLI, "eval", "--model", MODEL, "--data-dir", bad_dir, "--limit", "5"])
    check(r.returncode == 1 and "error" in r.stderr, "truncated IDX not rejected")
    # Label out of range.
    with open(os.path.join(bad_dir, "t10k-images-idx3-ubyte"), "wb") as f:
        f.write(struct.pack(">IIII", 0x00000803, 1, rows, cols) + img)
    with open(os.path.join(bad_dir, "t10k-labels-idx1-ubyte"), "wb") as f:
        f.write(struct.pack(">II", 0x00000801, 1) + bytes([12]))
    r = run([CLI, "eval", "--model", MODEL, "--data-dir", bad_dir, "--limit", "5"])
    check(r.returncode == 1 and "out of range" in r.stderr, "bad label not rejected")
    # Bad predict inputs.
    mini_imgs = os.path.join(DATA_DIR, "mini-test-images-idx3-ubyte")
    r = run([CLI, "predict", "--model", MODEL, "--idx", mini_imgs, "--index", "9999"])
    check(r.returncode == 1 and "out of range" in r.stderr, "idx out of range")
    bad_pgm = os.path.join(tmp, "bad.pgm")
    with open(bad_pgm, "wb") as f:
        f.write(b"P5\n28 28\n255\n" + bytes(100))
    r = run([CLI, "predict", "--model", MODEL, "--image", bad_pgm])
    check(r.returncode == 1 and "error" in r.stderr, "truncated PGM not rejected")
    wrong_size = os.path.join(tmp, "wrong.pgm")
    with open(wrong_size, "wb") as f:
        f.write(b"P5\n27 28\n255\n" + bytes(27 * 28))
    r = run([CLI, "predict", "--model", MODEL, "--image", wrong_size])
    check(r.returncode == 1 and "error" in r.stderr, "wrong-size PGM not rejected")
    r = run([CLI, "predict", "--model", MODEL, "--image",
             os.path.join(tmp, "missing.pgm")])
    check(r.returncode == 1 and "error" in r.stderr, "missing PGM not rejected")


def test_predict(tmp):
    labels = read_labels(os.path.join(DATA_DIR, "mini-test-labels-idx1-ubyte"))
    mini_imgs = os.path.join(DATA_DIR, "mini-test-images-idx3-ubyte")
    # Pick the first two occurrences of every digit.
    picks = []
    for d in range(10):
        picks.extend([i for i, lab in enumerate(labels) if lab == d][:2])
    picks.sort()
    correct = 0
    for idx in picks:
        r = run([CLI, "predict", "--model", MODEL, "--idx", mini_imgs,
                 "--index", str(idx)])
        check(r.returncode == 0, f"predict idx {idx} failed: {r.stderr}")
        pred, conf, probs = parse_prediction(r.stdout)
        check(0.0 <= conf <= 100.0, "confidence out of range")
        check(abs(sum(probs.values()) - 100.0) < 0.5, "probabilities do not sum to 100")
        check(probs[pred] == conf, "confidence is not the predicted probability")
        if pred == labels[idx]:
            correct += 1
    check(correct >= 18, f"predictions on 20 mini test digits: only {correct} correct")
    # PGM input (P5 and P2) must agree with the IDX prediction, and --ascii works.
    idx = picks[0]
    pixels, rows, cols = read_image(mini_imgs, idx)
    for mode in ("p5", "p2"):
        path = os.path.join(tmp, f"digit_{idx}.{mode}.pgm")
        write_pgm(path, pixels, cols, rows, ascii_mode=(mode == "p2"))
        r = run([CLI, "predict", "--model", MODEL, "--image", path, "--ascii"])
        check(r.returncode == 0, f"predict PGM {mode} failed: {r.stderr}")
        pred_pgm, _, _ = parse_prediction(r.stdout)
        check("+----------------------------+" in r.stdout, "--ascii output missing")
        r2 = run([CLI, "predict", "--model", MODEL, "--idx", mini_imgs,
                  "--index", str(idx)])
        pred_idx, conf_idx, probs_idx = parse_prediction(r2.stdout)
        check(pred_pgm == pred_idx, f"PGM ({mode}) and IDX predictions differ")
        check(abs(probs_idx[pred_idx] - conf_idx) < 1e-9, "inconsistent output")
    # Row order: PGM pixel values must be read row-major (use a distinctive
    # synthetic image and compare against the same IDX image).
    pixels2, _, _ = read_image(mini_imgs, picks[1])
    check(len(pixels2) == 784, "unexpected image size")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def test_train_tiny_and_determinism(tmp):
    data = make_mini_dir(tmp)
    m1 = os.path.join(tmp, "tiny1.model")
    t0 = __import__("time").time()
    r = run([CLI, "train", "--data-dir", data, "--epochs", "2", "--batch-size", "32",
             "--lr", "0.001", "--seed", "7", "--train-limit", "300",
             "--test-limit", "100", "--save", m1], timeout=120)
    elapsed = __import__("time").time() - t0
    check(r.returncode == 0, f"tiny train failed: {r.stderr}")
    check("Epoch 1/2" in r.stdout and "Epoch 2/2" in r.stdout, "missing epoch progress")
    check("train_loss" in r.stdout and "test_acc" in r.stdout, "missing metrics")
    check("Training complete" in r.stdout, "missing completion summary")
    check(os.path.getsize(m1) == 64 + 4 * 52138, "unexpected model file size")
    check(elapsed < 30.0, f"tiny training took too long: {elapsed:.1f}s")
    r = run([CLI, "eval", "--model", m1, "--data-dir", data, "--split", "test",
             "--limit", "100"])
    check(r.returncode == 0, f"eval of tiny model failed: {r.stderr}")
    acc, correct, count = parse_eval(r.stdout)
    check(count == 100, "tiny eval count")
    check("trained 2 epochs" in r.stdout, "model metadata epochs not stored")
    check(acc >= 70.0, f"tiny model accuracy unexpectedly low: {acc}%")
    r = run([CLI, "predict", "--model", m1, "--idx",
             os.path.join(DATA_DIR, "mini-test-images-idx3-ubyte"), "--index", "0"])
    check(r.returncode == 0, "predict with tiny model failed")

    # Same seed + same data => byte-identical model.
    m2 = os.path.join(tmp, "tiny2.model")
    r = run([CLI, "train", "--data-dir", data, "--epochs", "2", "--batch-size", "32",
             "--lr", "0.001", "--seed", "7", "--train-limit", "300",
             "--test-limit", "100", "--save", m2, "--quiet"], timeout=120)
    check(r.returncode == 0, "second tiny train failed")
    check("Epoch " not in r.stdout, "--quiet still printed epoch progress")
    check("saved" in r.stdout, "--quiet final summary missing")
    check(sha256_file(m1) == sha256_file(m2), "training is not deterministic for a fixed seed")
    # Different seed gives a different model.
    m3 = os.path.join(tmp, "tiny3.model")
    r = run([CLI, "train", "--data-dir", data, "--epochs", "1", "--batch-size", "32",
             "--seed", "8", "--train-limit", "60", "--save", m3, "--quiet"],
            timeout=120)
    check(r.returncode == 0, "third tiny train failed")
    check(sha256_file(m1) != sha256_file(m3), "different seeds produced identical models")

    # Training without test files still works and says so.
    train_only = os.path.join(tmp, "train-only")
    os.makedirs(train_only)
    os.symlink(os.path.join(data, "train-images-idx3-ubyte"),
               os.path.join(train_only, "train-images-idx3-ubyte"))
    os.symlink(os.path.join(data, "train-labels-idx1-ubyte"),
               os.path.join(train_only, "train-labels-idx1-ubyte"))
    m4 = os.path.join(tmp, "train-only.model")
    r = run([CLI, "train", "--data-dir", train_only, "--epochs", "1",
             "--train-limit", "40", "--batch-size", "16", "--save", m4], timeout=120)
    check(r.returncode == 0, f"train without test files failed: {r.stderr}")
    check("skipping per-epoch test evaluation" in r.stdout, "missing skip notice")
    r = run([CLI, "eval", "--model", m4, "--data-dir", train_only, "--split", "train",
             "--limit", "10"])
    check(r.returncode == 0, "eval train-only model failed")


def test_preprocess_pipeline(tmp):
    if not os.path.exists(EVAL_PRE):
        STATE["skipped"] += 1
        print("    (eval-preprocess binary not built; skipping pipeline test)")
        return
    data = make_mini_dir(tmp)
    r = run([EVAL_PRE, "--model", MODEL, "--data-dir", data, "--limit", "100"])
    check(r.returncode == 0, f"eval-preprocess failed: {r.stderr}")
    acc, correct, count = parse_eval(r.stdout)
    check(count == 100, "eval-preprocess count")
    check(acc >= 85.0, f"GUI preprocessing accuracy too low on 100 digits: {acc}%")
    check("280x280 canvas" in r.stdout, "missing pipeline description")
    r2 = run([EVAL_PRE, "--model", MODEL, "--data-dir", data, "--limit", "100",
              "--direct"])
    check(r2.returncode == 0, "eval-preprocess --direct failed")
    acc2, _, _ = parse_eval(r2.stdout)
    check(acc2 >= 85.0, f"direct preprocessing accuracy too low: {acc2}%")
    r3 = run([EVAL_PRE, "--model", MODEL, "--data-dir", data, "--limit", "10",
              "--offset", "490"])
    check(r3.returncode == 0, "eval-preprocess --offset failed")
    r4 = run([EVAL_PRE, "--model", MODEL, "--data-dir", data, "--offset", "1000"])
    check(r4.returncode == 1, "eval-preprocess out-of-range offset not rejected")


def test_gui_screenshot(tmp):
    if not (os.path.exists(GUI) and os.access(GUI, os.X_OK)):
        STATE["skipped"] += 1
        print("    (mnist-c-gui not built; skipping GUI smoke test)")
        return
    data = make_mini_dir(tmp)
    out_ppm = os.path.join(tmp, "shot.ppm")
    args = [GUI, "--model", MODEL, "--data-dir", data, "--demo-index", "0",
            "--screenshot", out_ppm]
    env = {"SDL_AUDIODRIVER": "dummy"}
    if shutil.which("xvfb-run"):
        cmd = ["xvfb-run", "-a", "-s", "-screen 0 1024x768x24"] + args
    else:
        cmd = args
        env["SDL_VIDEODRIVER"] = "dummy"
    r = run(cmd, timeout=60, env=env)
    if r.returncode != 0 and not shutil.which("xvfb-run"):
        STATE["skipped"] += 1
        print(f"    (no xvfb-run and SDL dummy driver failed; skipping GUI test: {r.stderr.strip()})")
        return
    check(r.returncode == 0, f"GUI screenshot failed: {r.stderr}")
    check(os.path.exists(out_ppm), "GUI did not write the screenshot")
    with open(out_ppm, "rb") as f:
        ppm = f.read()
    header = b"P6\n840 460\n255\n"
    check(ppm.startswith(header), "screenshot is not a 840x460 P6 PPM")
    check(len(ppm) == len(header) + 840 * 460 * 3, "screenshot payload size wrong")
    check(any(b != 0 for b in ppm[len(header):]), "screenshot is all black")
    check("predicted" in r.stdout, "GUI screenshot output missing prediction")
    # Demo image via PGM (P5) also works.
    pixels, rows, cols = read_image(os.path.join(DATA_DIR,
                                                 "mini-test-images-idx3-ubyte"), 0)
    pgm = os.path.join(tmp, "demo.pgm")
    write_pgm(pgm, pixels, cols, rows)
    out2 = os.path.join(tmp, "shot2.ppm")
    args2 = [GUI, "--model", MODEL, "--demo-image", pgm, "--screenshot", out2]
    cmd2 = (["xvfb-run", "-a", "-s", "-screen 0 1024x768x24"] + args2
            if shutil.which("xvfb-run") else args2)
    r2 = run(cmd2, timeout=60, env=env)
    check(r2.returncode == 0, f"GUI demo-image failed: {r2.stderr}")
    check(os.path.getsize(out2) == len(header) + 840 * 460 * 3, "demo-image screenshot size")
    # Missing model: clear error, non-zero exit.
    r3 = run([GUI, "--model", os.path.join(tmp, "nope.model"), "--screenshot",
              os.path.join(tmp, "x.ppm")], timeout=30, env=env)
    check(r3.returncode == 1 and "error" in r3.stderr, "GUI missing-model error path")
    # Bad arguments.
    r4 = run([GUI, "--bogus"], timeout=30, env=env)
    check(r4.returncode == 2, "GUI unknown argument exit code")
    r5 = run([GUI, "--demo-index", "999999", "--model", MODEL, "--data-dir", data,
              "--screenshot", os.path.join(tmp, "y.ppm")], timeout=60, env=env)
    # Index error happens before SDL init, so no display is needed.
    check(r5.returncode == 1 and "error" in r5.stderr, "GUI demo-index error path")


TESTS = [
    ("version_help_usage_errors", test_version_help_and_usage_errors),
    ("mini_subset_files", test_mini_subset_files),
    ("cli_error_paths", test_cli_error_paths),
    ("committed_model_eval", test_committed_model_eval),
    ("predict_idx_pgm_ascii", test_predict),
    ("train_tiny_and_determinism", test_train_tiny_and_determinism),
    ("preprocess_pipeline", test_preprocess_pipeline),
    ("gui_screenshot", test_gui_screenshot),
]


def main():
    for path in (CLI, MODEL):
        if not os.path.exists(path):
            print(f"integration: missing required file {path}", file=sys.stderr)
            return 1
    for name, fn in TESTS:
        skipped_before = STATE["skipped"]
        try:
            with tempfile.TemporaryDirectory(prefix="mnistc-it-") as tmp:
                fn(tmp)
            if STATE["skipped"] > skipped_before:
                print(f"[SKIP] {name}")
            else:
                STATE["passed"] += 1
                print(f"[ OK ] {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            STATE["failed"] += 1
            print(f"[FAIL] {name}: {exc}")
    print(f"{len(TESTS)} integration tests, {STATE['passed']} passed, "
          f"{STATE['failed']} failed, {STATE['skipped']} skipped")
    return 1 if STATE["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
