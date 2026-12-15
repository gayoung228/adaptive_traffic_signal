#!/bin/bash
set -eu
cd "$(dirname "$0")"
trtexec=/usr/src/tensorrt/bin/trtexec
if [ ! -x "$trtexec" ]; then trtexec=$(command -v trtexec || true); fi
if [ -z "$trtexec" ]; then echo "Install libnvinfer-bin (trtexec)" >&2; exit 1; fi
test -s road.onnx || { echo "Missing road.onnx" >&2; exit 1; }
g++ -std=c++14 -O2 -shared -fPIC runtime.cpp -o libroad.so \
    -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -lnvinfer -lcudart
tmp=$(mktemp ./road.engine.XXXXXX)
trap 'rm -f "$tmp"' EXIT
"$trtexec" --onnx=road.onnx --explicitBatch --fp16 --workspace=512 \
    --saveEngine="$tmp" --warmUp=200 --duration=1
test -s "$tmp"
mv "$tmp" road.engine
echo "Ready: python camera.py"
