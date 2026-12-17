#!/bin/sh
# Cleans the project and builds dist/ (libtorchlet.so + the torchlet Python package).
#   sh release.sh          -> clean + build + package
#   sh release.sh strip    -> also delete the tests/bench (private copy: main files only)
cd "$(dirname "$0")" || exit 1
rm -rf old __pycache__ torchlet/__pycache__ dist
rm -f *.bak *.new test3* test6* test7* test8* diag.py elem.cpp elem patch_cache.py test9 test10 test11 libtorchlet.so
sh build.sh || exit 1
mkdir -p dist/torchlet
cp torchlet/*.py dist/torchlet/
cp libtorchlet.so dist/torchlet/
cp libtorchlet.so dist/
tar czf torchlet-0.7-armv8l.tar.gz -C dist torchlet
if [ "$1" = "strip" ]; then
  rm -f test9.cpp test10.cpp test_py.py test_v07.py test_moe.py test_ops.py test_nn2.py test_grow.py bench.py
fi
echo "---- kept files ----"
ls
echo "---- dist ----"
ls -la dist dist/torchlet
echo "package: torchlet-0.7-armv8l.tar.gz"
