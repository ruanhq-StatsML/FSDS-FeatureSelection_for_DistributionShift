"""Compile the optional Linux native speedup. The standard runner needs no C++."""

import os
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
for src, out in (("cart.cpp", "libcart.so"), ("sweep.cpp", "sweep.so.kernel")):
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-march=native",
            "-std=c++17",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            src,
            "-o",
            out,
        ],
        cwd=here,
        check=True,
    )
