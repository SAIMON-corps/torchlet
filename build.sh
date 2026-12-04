#!/bin/sh
# Builds libtorchlet.so with the right flags for this device.
#   sh build.sh        -> build the library
#   sh build.sh test   -> build the library, then build and run the C++ correctness suites (test9, test10)
cd "$(dirname "$0")"
FLAGS="-std=c++17 -O3 -ffast-math -pthread"
case "$(uname -m)" in
  armv8l) FLAGS="$FLAGS -march=armv8-a -mfpu=neon-fp-armv8" ;;  # 32-bit userland on a 64-bit CPU: NEON + fused multiply-add
  armv7*|arm) FLAGS="$FLAGS -mfpu=neon" ;;                      # older 32-bit ARM
esac
echo "arch: $(uname -m)"
echo "clang++ $FLAGS"
clang++ $FLAGS -shared -fPIC capi.cpp -o libtorchlet.so || exit 1
echo "built libtorchlet.so"
if [ "$1" = "test" ]; then
  clang++ $FLAGS test9.cpp -o test9 || exit 1
  ./test9 || exit 1
  clang++ $FLAGS test10.cpp -o test10 || exit 1
  ./test10
fi
