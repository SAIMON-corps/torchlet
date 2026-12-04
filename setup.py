"""Builds libtorchlet.so with the system C++ compiler during `pip install`."""
import os
import platform
import shutil
import subprocess
import sys

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

HERE = os.path.dirname(os.path.abspath(__file__))


def _compiler():
    for c in (os.environ.get("CXX"), "clang++", "g++", "c++"):
        if c and shutil.which(c.split()[0]):
            return c.split()
    sys.exit("torchlet: no C++ compiler found. Install one (Termux: pkg install clang) or set CXX.")


def _flags():
    f = ["-std=c++17", "-O3", "-ffast-math", "-pthread", "-shared", "-fPIC"]
    m = platform.machine().lower()
    if m == "armv8l":
        f += ["-march=armv8-a", "-mfpu=neon-fp-armv8"]
    elif m.startswith("armv7") or m == "arm":
        f += ["-mfpu=neon"]
    return f


def build_lib(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "libtorchlet.so")
    cmd = _compiler() + _flags() + [os.path.join(HERE, "capi.cpp"), "-o", out]
    print("torchlet: " + " ".join(cmd))
    subprocess.check_call(cmd, cwd=HERE)
    return out


class BuildPy(build_py):
    def run(self):
        super().run()
        build_lib(os.path.join(self.build_lib, "torchlet"))
        if self.editable_mode:  # pip install -e: also build next to the sources
            build_lib(os.path.join(HERE, "torchlet"))


class BinaryDistribution(Distribution):
    def has_ext_modules(self):  # makes the wheel platform specific (it contains a native library)
        return True


setup(cmdclass={"build_py": BuildPy}, distclass=BinaryDistribution, package_data={"torchlet": ["libtorchlet.so"]})
