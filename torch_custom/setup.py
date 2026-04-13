import os
import torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension

import torch_npu
from torch_npu.utils.cpp_extension import NpuExtension

PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))
USE_NINJA = os.getenv('USE_NINJA') == '1'
BASE_DIR = os.path.dirname(os.path.realpath(__file__))

ASCEND_HOME = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-8.5.0")
ASCEND_ARCH = os.environ.get("ASCEND_ARCH", "aarch64-linux")
CUSTOM_VENDOR = os.environ.get("CUSTOM_OP_VENDOR", "custom_transformer")
CUSTOM_VENDOR_DIR = os.path.join(ASCEND_HOME, "opp", "vendors", CUSTOM_VENDOR)

source_files = [
    os.path.join(BASE_DIR, "csrc", "registration.cpp"),
    os.path.join(BASE_DIR, "csrc", "causal_conv1d.cpp"),
    os.path.join(BASE_DIR, "csrc", "aclnn_torch_adapter", "NPUBridge.cpp"),
    os.path.join(BASE_DIR, "csrc", "aclnn_torch_adapter", "NPUStorageImpl.cpp"),
]

include_dirs = [
    os.path.join(BASE_DIR, "csrc"),
    os.path.join(PYTORCH_NPU_INSTALL_PATH, "include"),
    os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"),
    os.path.join(ASCEND_HOME, ASCEND_ARCH, "include"),
    os.path.join(ASCEND_HOME, ASCEND_ARCH, "include", "aclnn"),
    os.path.join(CUSTOM_VENDOR_DIR, "op_api", "include"),
    os.path.join(CUSTOM_VENDOR_DIR, "op_api", "include", "aclnnop"),
]

extra_compile_args = []
for dir_path in include_dirs:
    if os.path.exists(dir_path):
        extra_compile_args.append('-I' + dir_path)
    else:
        print(f"Warning: Include path does not exist: {dir_path}")

library_dirs = [
    os.path.join(ASCEND_HOME, ASCEND_ARCH, "lib64"),
    os.path.join(CUSTOM_VENDOR_DIR, "op_api", "lib"),
]
libraries = ["ascendcl", "cust_opapi"]
extra_link_args = []
for d in library_dirs:
    if os.path.exists(d):
        extra_link_args += ['-L' + d, '-Wl,-rpath,' + d]

exts = []
ext = NpuExtension(
    name="custom_ops_lib",
    sources=source_files,
    extra_compile_args=extra_compile_args,
    library_dirs=library_dirs,
    libraries=libraries,
    extra_link_args=extra_link_args,
)
exts.append(ext)

print("Include directories:")
for arg in extra_compile_args:
    print(f"  {arg}")

setup(
    name="custom_ops",
    version='1.0',
    keywords='custom_ops',
    ext_modules=exts,
    packages=find_packages(),
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=USE_NINJA)},
)