#!/bin/bash
# Download the large G-set instances (G55-G81) from the official Stanford copy into $1.
set -euo pipefail
dst=$1; mkdir -p "$dst"
for i in 55 56 57 58 59 60 61 62 63 64 65 66 67 70 72 77 81 ${EXTRA_GSET:-}; do
  [ -s "$dst/G$i" ] || curl -sf --retry 5 -o "$dst/G$i" "https://web.stanford.edu/~yyye/yyye/Gset/G$i"
done
sha1sum "$dst"/G* > "$dst/SHA1SUMS"
