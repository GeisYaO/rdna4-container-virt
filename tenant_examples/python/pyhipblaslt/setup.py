# Build the pyhipblaslt extension with hipcc (the ROCm C++ compiler) + pybind11.
#
#   pip install pybind11
#   ROCM=/opt/rocm CXX=hipcc python setup.py build_ext --inplace
#   # -> produces pyhipblaslt*.so next to this file; `import pyhipblaslt`
#
# We drive the build through setuptools but force the compiler to hipcc so the
# hipBLASLt / HIP headers and libraries resolve. No PyTorch, no TunableOp.
import os, sys, subprocess, sysconfig, pybind11

ROCM = os.environ.get("ROCM", "/opt/rocm")
HERE = os.path.dirname(os.path.abspath(__file__))
out  = os.path.join(HERE, "pyhipblaslt" + sysconfig.get_config_var("EXT_SUFFIX"))

inc = [pybind11.get_include(), sysconfig.get_path("include"), f"{ROCM}/include"]
cmd = [os.environ.get("CXX", "hipcc"), "-O3", "-std=c++17", "-fPIC", "-shared",
       "-D__HIP_PLATFORM_AMD__",
       *[f"-I{i}" for i in inc],
       os.path.join(HERE, "binding.cpp"),
       f"-L{ROCM}/lib", "-lhipblaslt", "-lamdhip64",
       "-o", out]

if __name__ == "__main__":
    print(" ".join(cmd))
    sys.exit(subprocess.call(cmd))
