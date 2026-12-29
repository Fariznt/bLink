"""Build a shared C library for ctypes, using NumPy's random distributions."""

from pathlib import Path
import sys

import numpy
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class SharedLibrary(build_ext):
    def get_export_symbols(self, ext):
        # ctypes loads this directly, so there is no Python module initializer.
        return ["run_chain", "beta_cache"]


setup(
    cmdclass={"build_ext": SharedLibrary},
    ext_modules=[Extension(
        "linkage._sampler",
        ["linkage/_sampler.c"],
        include_dirs=[numpy.get_include()],
        library_dirs=[str(Path(numpy.__file__).parent / "random" / "lib")],
        libraries=["npyrandom"] + ([] if sys.platform == "win32" else ["m"]),
        extra_compile_args=[] if sys.platform == "win32" else ["-ffp-contract=off"],
    )],
)
