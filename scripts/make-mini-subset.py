#!/usr/bin/env python3
"""Build tiny stratified MNIST subsets (checked into data/ for tests/demos).

Selects the first --train-per-digit and --test-per-digit occurrences of each
digit from the full official MNIST IDX files (preserving source order) and
writes them as standard IDX files.
"""
import argparse
import os
import struct
import sys


def read_idx_images(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, count, rows, cols = struct.unpack(">IIII", data[:16])
    if magic != 0x00000803:
        raise ValueError(f"{path}: bad image magic 0x{magic:08x}")
    payload = data[16:]
    if len(payload) != count * rows * cols:
        raise ValueError(f"{path}: size mismatch")
    return count, rows, cols, payload


def read_idx_labels(path):
    with open(path, "rb") as f:
        data = f.read()
    magic, count = struct.unpack(">II", data[:8])
    if magic != 0x00000801:
        raise ValueError(f"{path}: bad label magic 0x{magic:08x}")
    payload = data[8:]
    if len(payload) != count:
        raise ValueError(f"{path}: size mismatch")
    return count, payload


def select(indices, per_digit):
    chosen = []
    for digit in range(10):
        found = [i for i, lab in enumerate(indices) if lab == digit][:per_digit]
        if len(found) < per_digit:
            raise ValueError(f"only {len(found)} examples of digit {digit}")
        chosen.extend(found)
    chosen.sort()
    return chosen


def write_images(path, payload, rows, cols, order):
    count = len(order)
    with open(path, "wb") as f:
        f.write(struct.pack(">IIII", 0x00000803, count, rows, cols))
        for i in order:
            start = i * rows * cols
            f.write(payload[start:start + rows * cols])


def write_labels(path, payload, order):
    with open(path, "wb") as f:
        f.write(struct.pack(">II", 0x00000801, len(order)))
        f.write(bytes(payload[i] for i in order))


def build(src_dir, out_dir, split_prefix, src_img, src_lab, per_digit, out_prefix):
    img_path = os.path.join(src_dir, src_img)
    lab_path = os.path.join(src_dir, src_lab)
    count, rows, cols, pixels = read_idx_images(img_path)
    lcount, labels = read_idx_labels(lab_path)
    if count != lcount:
        raise ValueError("image/label count mismatch")
    order = select(labels, per_digit)
    out_img = os.path.join(out_dir, f"mini-{out_prefix}-images-idx3-ubyte")
    out_lab = os.path.join(out_dir, f"mini-{out_prefix}-labels-idx1-ubyte")
    write_images(out_img, pixels, rows, cols, order)
    write_labels(out_lab, labels, order)
    print(f"wrote {out_img} ({len(order)} images)")
    print(f"wrote {out_lab} ({len(order)} labels)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mnist-dir", default="data/mnist")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--train-per-digit", type=int, default=50)
    ap.add_argument("--test-per-digit", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    build(args.mnist_dir, args.out_dir, "train",
          "train-images-idx3-ubyte", "train-labels-idx1-ubyte",
          args.train_per_digit, "train")
    build(args.mnist_dir, args.out_dir, "test",
          "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte",
          args.test_per_digit, "test")
    return 0


if __name__ == "__main__":
    sys.exit(main())
