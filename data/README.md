# Data

## Full MNIST (not committed)

`scripts/download-mnist.sh` downloads the four official MNIST IDX files from the
Google Cloud mirror (`https://storage.googleapis.com/cvdf-datasets/mnist/`),
verifies checksums, gunzips them and stores the raw IDX files in `data/mnist/`
(gitignored):

| Raw file | Records | Size (bytes) | MD5 (raw) | SHA-256 (raw) |
|---|---|---:|---|---|
| `train-images-idx3-ubyte` | 60000 x 28 x 28 | 47040016 | `6bbc9ace898e44ae57da46a324031adb` | `ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db` |
| `train-labels-idx1-ubyte` | 60000 | 60008 | `a25bea736e30d166cdddb491f175f624` | `65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5` |
| `t10k-images-idx3-ubyte` | 10000 x 28 x 28 | 7840016 | `2646ac647ad5339dbf082846283269ea` | `0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7` |
| `t10k-labels-idx1-ubyte` | 10000 | 10008 | `27ae3e4e09519cfbb04c329615203637` | `ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2` |

The download script also verifies the checksums of the `.gz` archives before
decompressing them. The published MNIST MD5 sums are for the gzip files:

| Archive | MD5 (`.gz`) | SHA-256 (`.gz`) |
|---|---|---|
| `train-images-idx3-ubyte.gz` | `f68b3c2dcbeaaa9fbdd348bbdeb94873` | `440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609` |
| `train-labels-idx1-ubyte.gz` | `d53e105ee54ea40749a09fcbcd1e9432` | `3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c` |
| `t10k-images-idx3-ubyte.gz` | `9fb629c4189551a2d022fa330f9573f3` | `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6` |
| `t10k-labels-idx1-ubyte.gz` | `ec29112dd5afa0611ce80d1b7f02629c` | `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6` |

All of the above values were checked against files downloaded from the mirror
above. `scripts/download-mnist.sh` re-checks them on every run and refuses to
use a file that does not match.

## Bundled stratified subset (committed)

To let tests, CI and demos run without downloading ~54 MB of data, a small
subset of MNIST is committed directly in `data/` (about 767 KiB total):

| File | Records | Size (bytes) | MD5 | SHA-256 |
|---|---|---:|---|---|
| `mini-train-images-idx3-ubyte` | 500 x 28 x 28 | 392016 | `10de5eae12901208f42bccafba200a7a` | `7a74a8ab5f68427a871c362ece24c065db2dd19b84a3d688f01f233255ad9d64` |
| `mini-train-labels-idx1-ubyte` | 500 | 508 | `941d7f7869553c928912f0e4e9f3cc4f` | `81ed0a4439aa1dd4d35933225307ffb955fcc201c8633f811480ab3c106c635c` |
| `mini-test-images-idx3-ubyte` | 500 x 28 x 28 | 392016 | `cfa327d4f42f67ae8d1dde8aa9efe454` | `97ec3e530cd55441a2c634c869ee2db6ac4224e52db5b7b8f60743ac7c976ec7` |
| `mini-test-labels-idx1-ubyte` | 500 | 508 | `6a460557ed80a21701d8ee2b07271948` | `ff9110acc0bd87bce7a4ef183f1e00fcd66145d7f0db2ed8cd3aee4b1f6d5b03` |

Provenance and construction:

- Source: the official MNIST training set (60 000 images) and test set
  (10 000 images) as distributed by Yann LeCun, Corinna Cortes and Christopher
  J. C. Burges at <http://yann.lecun.com/exdb/mnist/> (downloaded via the mirror
  above by `scripts/download-mnist.sh`).
- Selection rule (`scripts/make-mini-subset.py`): for each digit 0-9, take the
  first 50 occurrences of that digit in the source split, then sort the chosen
  indices in source order. This yields 500 training images and 500 test images,
  50 per class each (stratified). No pixel values or labels were modified.
- The mini files use the same canonical IDX format (big-endian header, magic
  `0x00000803` for images and `0x00000801` for labels) as the full files.
- To regenerate them, download the full MNIST into `data/mnist/` and run:

  ```bash
  python3 scripts/make-mini-subset.py
  ```

- The full `data/mnist/` directory is gitignored; only the mini subset is
  tracked.

MNIST is widely used for research and education; please cite the original
authors (LeCun, Cortes, Burges; "Gradient-based learning applied to document
recognition", Proceedings of the IEEE, 1998) when using the data.
