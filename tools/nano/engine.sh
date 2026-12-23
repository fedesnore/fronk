#!/bin/sh
# Usage: sh engine.sh ds4-source-dir fresh-build-dir cpu|metal [engine|reference]
set -eu
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
base=$(CDPATH= cd -- "$1" && pwd)
dst=$2
case "$3" in cpu|metal) ;; *) exit 2;; esac
variant=${4:-engine}
case "$variant" in
    engine|reference) engine=$here/$variant;;
    *) exit 2;;
esac
(cd "$base" && shasum -a 256 -c "$here/upstream.sha256")
mkdir "$dst"
# The source is an unpacked DwarfStar tarball. Never copy a model/cache.
for src in "$base"/*.c "$base"/*.h "$base"/*.inc "$base"/*.m "$base"/Makefile "$base"/LICENSE "$base"/metal "$base"/third_party "$base"/licenses "$base"/gguf-tools; do
    if [ -e "$src" ]; then cp -R "$src" "$dst"/; fi
done
cd "$dst"
# Stop git apply from discovering a parent Fronk checkout.
export GIT_CEILING_DIRECTORIES="$(cd .. && pwd -P)"
git apply --no-index --check "$engine/ds4-nano.patch"
git apply --no-index "$engine/ds4-nano.patch"
cp "$engine/fronk_nano.inc" "$here/datagram.h" .
if [ "$variant" = engine ]; then
    for name in fr_next.inc tv_head.inc tv_wire.inc dflash.inc; do cp "$engine/$name" .; done
fi
for name in net.c net.h sha256.c sha256.h; do cp "$here/../../src/$name" .; done
shasum -a 256 -c "$engine/engine.sha256"
case $(uname -m) in arm64|aarch64) native=-mcpu=native;; *) native=-march=native;; esac
if [ "$variant" = engine ]; then
    # The draft ranker uses infinity sentinels and checks finite scores.
    native="$native -fno-finite-math-only"
fi
case $(uname -s) in
  Darwin) lib=gguf-tools/libds4quants.dylib; link=-dynamiclib; strip=-Wl,-dead_strip;;
  Linux) lib=gguf-tools/libds4quants.so; link=-shared; strip=-Wl,--gc-sections;;
  *) echo "Unsupported system" >&2; exit 2;;
esac
${CC:-cc} -O3 -fPIC "$link" gguf-tools/quants.c -o "$lib" -lm -pthread
if [ "$3" = metal ]; then
    if [ "$variant" = reference ]; then
        make -j4 NATIVE_CPU_FLAG="$native" DEBUG_FLAGS= ds4
    else
        # fr_next_init constructs the correction matrices using cblas_sgemm.
        make -j4 NATIVE_CPU_FLAG="$native" DEBUG_FLAGS= LDLIBS="-lm -pthread -framework Accelerate" ds4
    fi
else
    objs='ds4_cli_cpu.o ds4_help.o ds4_prompt_prefix.o linenoise.o ds4_gpu_args_cpu.o ds4_cpu.o ds4_image.o ds4_distributed.o ds4_tp.o ds4_ssd.o ds4_layer_pack.o'
    make -j3 NATIVE_CPU_FLAG="$native" DEBUG_FLAGS= $objs
    ${CC:-cc} -o ds4 $objs -lm -pthread
fi
python3 gguf-tools/mistral5_convert.py --synthetic-mini --quant q8_0 --expert-quant mxfp4 --with-dsa --with-moe-mtp --out mini.gguf

# Only the parser, scalar routines and private transport are needed here.
# Compile without fast-math so the worker can reject nonfinite requests.
cp "$here/worker.c" .
${CC:-cc} -O2 -std=c11 -Wall -Wextra -Wno-unused-function -DDS4_NO_GPU \
    -ffunction-sections -fdata-sections "$strip" worker.c -o nano-worker -pthread -lm
./nano-worker mini.gguf
shasum -a 256 mini.gguf > mini.sha256
