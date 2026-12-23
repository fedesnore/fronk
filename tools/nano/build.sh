#!/bin/sh
# Build into a fresh, private tree and publish it only after verification.
set -eu
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
revision=3ac9b79bea2dbd8375c47ddf347fe35535197038
sha=00ab3687ff81cf176c59da6589590476726acbeaf371a8df89f2a44a2a912b93
[ "$#" -le 2 ] || { echo "unexpected build arguments" >&2; exit 2; }
variant=engine
case ${1:-} in
    reference-cpu|reference-metal) variant=reference; backend=${1#reference-};;
    *) backend=${1:-};;
esac
case "$backend" in
    cpu) ;;
    metal) [ "$(uname -s)" = Darwin ] || { echo "Metal needs macOS" >&2; exit 2; };;
    *) echo "usage: $0 cpu|metal|reference-cpu|reference-metal [new-directory]" >&2; exit 2;;
esac
out=${2:-build/nano-$1}
if [ -e "$out" ] || [ -L "$out" ]; then
    echo "Choose a new build directory. $out already exists." >&2
    exit 1
fi
mkdir -p "$(dirname "$out")"
tmp=$(mktemp -d "$out.tmp.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
if [ -n "${NANO_ARCHIVE:-}" ]; then
    cp "$NANO_ARCHIVE" "$tmp/source.tar.gz"
else
    curl -fsSL "https://codeload.github.com/antirez/ds4/tar.gz/$revision" -o "$tmp/source.tar.gz"
fi
(cd "$tmp" && printf '%s  source.tar.gz\n' "$sha" | shasum -a 256 -c -)
mkdir "$tmp/src"
tar -xzf "$tmp/source.tar.gz" --strip-components=1 -C "$tmp/src"
sh "$here/engine.sh" "$tmp/src" "$tmp/out" "$backend" "$variant"
make -C "$here/../.." -f Makefile -f tools/nano/pair.mk DS4= \
    PAIR_OUT="$(cd "$tmp/out" && pwd)/nano-pair" nano-pair
cp "$here/link.py" "$here/placement.py" "$here/pairing.py" "$tmp/out/"
chmod +x "$tmp/out/link.py"
ln -s link.py "$tmp/out/fronk-nano"
printf '%s\n' "$backend" > "$tmp/out/backend"
printf '%s\n' "$variant" > "$tmp/out/variant"
mv "$tmp/out" "$out"
printf 'Built %s.\n' "$1"
