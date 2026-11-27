# Build the alignment search in place, WITH OpenMP so `prange` in core.pyx really runs the batch rows in parallel (built without -fopenmp it runs them
# one after another: 31 ms of a 97 ms duration-sampler step on winrex, 2026-11-25). Rows are independent, so the result is identical either way.
#
#     cd jyutvoice/utils/monotonic_align && python setup.py build_ext --inplace
import numpy
from Cython.Build import cythonize
from setuptools import Extension, setup

ext = Extension("core", ["core.pyx"], include_dirs=[numpy.get_include()], extra_compile_args=["-O3", "-fopenmp"], extra_link_args=["-fopenmp"])
setup(name="monotonic_align", ext_modules=cythonize([ext], language_level=3))
