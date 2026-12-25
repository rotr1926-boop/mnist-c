#!/usr/bin/env bash
# Download the four official MNIST IDX files into data/mnist/ (raw, gunzipped)
# and verify both gzip and raw checksums before use.
#
# Usage: scripts/download-mnist.sh [DEST_DIR]   (default: data/mnist)
# Env:   MNIST_BASE_URL (default: https://storage.googleapis.com/cvdf-datasets/mnist)
set -euo pipefail

cd "$(dirname "$0")/.."

DEST="${1:-data/mnist}"
BASE_URL="${MNIST_BASE_URL:-https://storage.googleapis.com/cvdf-datasets/mnist}"
mkdir -p "$DEST"

NAMES=(
  train-images-idx3-ubyte
  train-labels-idx1-ubyte
  t10k-images-idx3-ubyte
  t10k-labels-idx1-ubyte
)

# Standard MNIST checksums. The MD5 sums published by the MNIST authors are for
# the .gz archives; the SHA-256 sums cover both the archives and the extracted
# raw IDX files. All values below were verified against the mirror above.
GZ_MD5=(
  f68b3c2dcbeaaa9fbdd348bbdeb94873
  d53e105ee54ea40749a09fcbcd1e9432
  9fb629c4189551a2d022fa330f9573f3
  ec29112dd5afa0611ce80d1b7f02629c
)
GZ_SHA256=(
  440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609
  3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c
  8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6
  f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6
)
RAW_MD5=(
  6bbc9ace898e44ae57da46a324031adb
  a25bea736e30d166cdddb491f175f624
  2646ac647ad5339dbf082846283269ea
  27ae3e4e09519cfbb04c329615203637
)
RAW_SHA256=(
  ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db
  65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5
  0fa7898d509279e482958e8ce81c8e77db3f2f8254e26661ceb7762c4d494ce7
  ff7bcfd416de33731a308c3f266cc351222c34898ecbeaf847f06e48f7ec33f2
)

for tool in curl gzip md5sum sha256sum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "error: required tool '$tool' not found" >&2
    exit 1
  fi
done

verify() { # file md5 sha256
  local file="$1" md5="$2" sha="$3"
  [ -f "$file" ] || return 1
  echo "$md5  $file" | md5sum -c --status - && echo "$sha  $file" | sha256sum -c --status -
}

for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  raw="$DEST/$name"
  gz="$DEST/$name.gz"
  tmp_gz="$DEST/.$name.gz.part"
  tmp_raw="$DEST/.$name.part"

  if verify "$raw" "${RAW_MD5[$i]}" "${RAW_SHA256[$i]}"; then
    echo "ok (cached)  $raw"
    continue
  fi

  rm -f "$raw" "$gz" "$tmp_gz" "$tmp_raw"
  echo "downloading  $BASE_URL/$name.gz"
  curl -fsSL --retry 3 --retry-delay 2 -o "$tmp_gz" "$BASE_URL/$name.gz"

  echo "${GZ_MD5[$i]}  $tmp_gz" | md5sum -c --status - || {
    echo "error: MD5 mismatch for $name.gz" >&2
    rm -f "$tmp_gz"
    exit 1
  }
  echo "${GZ_SHA256[$i]}  $tmp_gz" | sha256sum -c --status - || {
    echo "error: SHA-256 mismatch for $name.gz" >&2
    rm -f "$tmp_gz"
    exit 1
  }

  gzip -dc "$tmp_gz" > "$tmp_raw"
  echo "${RAW_MD5[$i]}  $tmp_raw" | md5sum -c --status - || {
    echo "error: MD5 mismatch for extracted $name" >&2
    rm -f "$tmp_gz" "$tmp_raw"
    exit 1
  }
  echo "${RAW_SHA256[$i]}  $tmp_raw" | sha256sum -c --status - || {
    echo "error: SHA-256 mismatch for extracted $name" >&2
    rm -f "$tmp_gz" "$tmp_raw"
    exit 1
  }
  mv "$tmp_raw" "$raw"
  rm -f "$tmp_gz"
  echo "ok           $raw"
done

echo "MNIST is ready in $DEST"
