# Custom Operator Integration Guide: CANN OPP + torch_custom whl

This document captures the end-to-end flow used to expose a custom CANN
operator (here `CausalConv1d` from flash-linear-attention-npu PR#50) to
PyTorch via `torch.ops.<ns>.<op>`. Following these steps you can take any
operator that ships as `op_host` + `op_kernel` source and end up with an
installable Python wheel that calls into it.

The two artifacts you produce are:
1. A CANN custom-op vendor package (`cann-ops-*.run`) installed under
   `${ASCEND_HOME_PATH}/opp/vendors/<vendor>/`. This contributes the op
   proto, tiling, kernel binary, and a `libcust_opapi.so` exposing
   `aclnn<OpName>` C entrypoints.
2. A Python wheel (`custom_ops-*.whl`) holding a torch extension that
   registers schemas under a torch namespace and uses `EXEC_NPU_CMD` to
   call the aclnn entrypoints.

The kernel author owns artifact 1; this guide focuses on artifact 2 and
the glue that makes both work together.

---

## 0. Prerequisites

- CANN toolkit installed at `${ASCEND_HOME_PATH}` (e.g.
  `/usr/local/Ascend/cann-8.5.0`). `cat $ASCEND_HOME_PATH/opp/version.info`
  should print the version.
- `torch_npu` installed and matching the CANN version. `python3 -c "import
  torch_npu; print(torch_npu.__file__)"` must succeed.
- A scratch volume with several GB free. **Important:** the build dir,
  the wheel `dist/` dir, and the kernel build can each consume hundreds
  of MB. If your home/overlay filesystem is tight, redirect those to a
  larger disk via symlinks (see §2.4 below).
- `gawk` may be required by the upstream `build.sh`. If unavailable,
  patch `build.sh` to use plain `awk` (see §2.1).

The flow assumes Ascend 910B / 910_93. Substitute the SoC tag if you
target another part.

---

## 1. Operator side: source layout the build script expects

The CANN build script (`build.sh --pkg --soc=ascend910b --ops=<op>`)
recursively scans for an op directory matching `--ops`. Inside that
directory it looks for `op_host/` and `op_kernel/`:

```
<op_root>/<op_name>/
├── CMakeLists.txt
├── op_host/
│   ├── <op_name>_def.cpp          # OpDef registration (schema)
│   ├── <op_name>_infershape.cpp   # Output shape/dtype inference
│   └── <op_name>_tiling.cpp       # IMPL_OP_OPTILING + tiling logic
└── op_kernel/
    ├── <op_name>.cpp              # Kernel entry: __global__ aicore
    └── <op_name>_*.h              # Kernel templates
```

The `op_def.cpp` file declares the operator name, inputs, outputs and
attributes. The name there (e.g. `CausalConv1d`) is what the build
toolchain converts into the C entrypoints `aclnnCausalConv1d` and
`aclnnCausalConv1dGetWorkspaceSize` exposed in `libcust_opapi.so`.

Two flavors of entrypoints get auto-generated when an input has
`.ValueDepend(OPTIONAL)`:

- `aclnn<Op>` taking `aclIntArray *` for that argument, and
- `aclnn<Op>Tensor` taking `aclTensor *` for that argument.

Prefer the `aclIntArray` flavor (`aclnn<Op>`) from the torch binding —
the host tiling code can then read indices directly without staging a
device → host copy. We hit a hard segfault calling the `Tensor` flavor
through a hand-rolled binding; the IntArray flavor went through cleanly.

---

## 2. Building & installing the CANN custom-op run package

### 2.1 Patch `build.sh` if `gawk` is missing

Upstream pipes the build through `gawk`:
```
} | gawk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0}'
```
On systems without `gawk`, replace with `awk` shelling out to `date`:
```
} | awk '{ "date +\"[%Y-%m-%d %H:%M:%S]\"" | getline ts; close("date +\"[%Y-%m-%d %H:%M:%S]\""); print ts, $0; fflush() }'
```

### 2.2 Build the run package

```bash
cd <fla-npu-or-equivalent-repo-root>
TMPDIR=/data2/tmp bash build.sh --pkg --soc=ascend910b --ops=causal_conv1d
```

Output lands under `build_out/cann-ops-transformer-custom_linux-<arch>.run`
(name is fixed by the upstream CMake; the vendor inside the run package
is `custom_transformer` by default).

`--ops=` accepts a comma-separated list. `--soc=` accepts e.g.
`ascend910b` or `ascend910_93`.

### 2.3 Install the run package

The `.run` archive self-extracts into `$TMPDIR` before installing — set
this to a disk with room.

```bash
TMPDIR=/data2/tmp ./build_out/cann-ops-transformer-custom_linux-aarch64.run
```

You should see:
```
SUCCESS
```
and the vendor tree appears at:
```
${ASCEND_HOME_PATH}/opp/vendors/custom_transformer/
├── op_api/
│   ├── include/aclnnop/aclnn_causal_conv1d.h    # public API header
│   └── lib/libcust_opapi.so                      # aclnn entrypoints
├── op_impl/ai_core/tbe/...                       # tiling .so + kernel .o
└── op_proto/                                     # op proto registry
```

The `${ASCEND_HOME_PATH}/opp/vendors/config.ini` will list this vendor
under `load_priority=`. If you want the loader to find your vendor
without depending on that config you can also export:
```bash
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_transformer
```

### 2.4 Disk-full workaround

If the build directory or the install destination sit on a small volume
(common: `/`, `/home`, container overlay), symlink them to a larger
disk before the build:
```bash
mkdir -p /data2/conv1d_build /data2/conv1d_dist
ln -s /data2/conv1d_build <repo>/torch_custom/build
ln -s /data2/conv1d_dist  <repo>/torch_custom/dist
```
The CANN run package itself still installs into
`${ASCEND_HOME_PATH}/opp/vendors/...`, which lives on the same partition
as CANN — make sure that partition has room.

---

## 3. Python side: writing the torch binding

The wheel layout we use:
```
torch_custom/
├── csrc/
│   ├── registration.cpp          # TORCH_LIBRARY schema declarations
│   ├── causal_conv1d.cpp         # Op implementations using EXEC_NPU_CMD
│   └── aclnn_torch_adapter/      # Vendored from vllm-ascend, see §3.1
│       ├── op_api_common.h
│       ├── NPUBridge.{h,cpp}
│       └── NPUStorageImpl.{h,cpp}
├── custom_ops/
│   ├── __init__.py               # re-exports
│   └── causal_conv1d.py          # thin Python wrappers
├── test/
│   └── test_conv1d_update.py
└── setup.py
```

### 3.1 Why we vendor `aclnn_torch_adapter` from vllm-ascend

A naive binding that calls `aclnnCausalConv1dGetWorkspaceSize` directly
through the static-linked `libcust_opapi.so` segfaults inside the
workspace-sizing call. The reason is that the aclnn entrypoint relies
on torch_npu's PTA caches and the dlopen-resolved `aclCreateTensor` /
`InitHugeMemThreadLocal` lookups that the standard torch_npu macros set
up. The cleanest fix is to reuse vllm-ascend's slimmed
`op_api_common.h` (≈600 lines, no heavy `op-plugin` dependency). It
provides `EXEC_NPU_CMD`, `ConvertType` overloads for `at::Tensor` /
`at::IntArrayRef` / `c10::optional<...>`, and `OpCommand` integration.

```bash
cp -r <vllm-ascend>/csrc/aclnn_torch_adapter <our>/torch_custom/csrc/
```

The five files are self-contained — they only depend on torch_npu
public headers and on `libcust_opapi.so` resolved at runtime.

### 3.2 `csrc/registration.cpp` — schema only

`TORCH_LIBRARY` declares the schema in the chosen namespace (here
`myops`). Use `int[]` for index arguments rather than `Tensor`: this
makes call sites cheap (no host sync needed) and lines up with the
`aclIntArray` aclnn flavor.

```cpp
#include <torch/library.h>
#include <torch/extension.h>

TORCH_LIBRARY(myops, m) {
    m.def("causal_conv1d_fla_update("
          "Tensor x, Tensor weight, Tensor conv_state, "
          "int[] conv_state_indices, Tensor? bias, "
          "bool activation_mode, int pad_slot_id, "
          "int[]? num_accepted_tokens) -> Tensor");
    m.def("causal_conv1d_fla_prefill("
          "Tensor x, Tensor weight, Tensor conv_state, "
          "int[] query_start_loc, int[]? cache_indices, "
          "int[]? initial_state_mode, Tensor? bias, "
          "bool activation_mode, int pad_slot_id) -> Tensor");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
```

The empty `PYBIND11_MODULE` keeps the extension importable as a Python
module; the schemas are registered as a side-effect of loading the .so.

### 3.3 `csrc/causal_conv1d.cpp` — call EXEC_NPU_CMD

Each schema gets a `TORCH_LIBRARY_IMPL(<ns>, PrivateUse1, ...)` entry
binding it to a C++ function, and that function calls
`EXEC_NPU_CMD(aclnn<Op>, ...)`. Argument order must match the aclnn
signature in `aclnn_<op>.h`.

```cpp
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>

#include "acl/acl.h"
#include "aclnn_torch_adapter/op_api_common.h"

namespace {

at::Tensor causal_conv1d_fla_update(
    const at::Tensor &x, const at::Tensor &weight,
    const at::Tensor &conv_state, at::IntArrayRef conv_state_indices,
    const c10::optional<at::Tensor> &bias,
    bool activation_mode, int64_t pad_slot_id,
    c10::optional<at::IntArrayRef> num_accepted_tokens) {
  auto out = at::empty(x.sizes(), x.options());

  c10::optional<at::IntArrayRef> qsl_opt = c10::nullopt;
  c10::optional<at::IntArrayRef> ci_opt  = conv_state_indices;
  c10::optional<at::IntArrayRef> ism_opt = c10::nullopt;

  int64_t act_mode = activation_mode ? 1 : 0;
  int64_t run_mode = 1;  // 0 = prefill, 1 = update
  EXEC_NPU_CMD(aclnnCausalConv1d, x, weight, bias, conv_state,
               qsl_opt, ci_opt, ism_opt, num_accepted_tokens,
               act_mode, pad_slot_id, run_mode, out);
  return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
  m.impl("causal_conv1d_fla_update",
         torch::dispatch(c10::DispatchKey::PrivateUse1,
                         TORCH_FN(causal_conv1d_fla_update)));
}
```

Notes:
- The aclnn entrypoint expects all parameters even if unused; pass
  `c10::nullopt` for unused optional fields. The adapter's `ConvertType`
  on `c10::optional<>` returns `nullptr`, which the host treats as
  absent.
- Output tensor allocation belongs to the caller — `at::empty(x.sizes(),
  x.options())` here. Pass it as the **last** positional aclnn argument.
- Two attributes after the data inputs: `act_mode`, `pad_slot_id`,
  `run_mode` — order and types must match `aclnn_<op>.h`. Bool maps to
  `int64_t` for aclnn.

### 3.4 `custom_ops/causal_conv1d.py` — Python wrapper

A thin Python helper accepts either lists or tensors and forwards to
the schema. Since we picked `int[]` schema, anything tensor-shaped must
be flattened to a Python list first:

```python
import torch
import custom_ops_lib  # noqa: F401  (registers torch.ops.myops.*)


def _to_int_list(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.int64).tolist()
    return list(x)


def causal_conv1d_fla_update(
    x, weight, conv_state, conv_state_indices,
    bias=None, activation_mode=True, pad_slot_id=-1,
    num_accepted_tokens=None,
):
    return torch.ops.myops.causal_conv1d_fla_update(
        x, weight, conv_state,
        _to_int_list(conv_state_indices),
        bias, bool(activation_mode), int(pad_slot_id),
        _to_int_list(num_accepted_tokens),
    )
```

If the caller already has a Python list (the fast path), no copy is
performed.

### 3.5 `setup.py`

Build with `NpuExtension` from `torch_npu.utils.cpp_extension`. Point
at the CANN headers and to your installed vendor's `op_api/include` and
`op_api/lib`. Link to `cust_opapi` and `ascendcl`:

```python
import os, torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension
import torch_npu
from torch_npu.utils.cpp_extension import NpuExtension

PYTORCH_NPU = os.path.dirname(os.path.abspath(torch_npu.__file__))
BASE_DIR    = os.path.dirname(os.path.realpath(__file__))
ASCEND_HOME = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-8.5.0")
ASCEND_ARCH = os.environ.get("ASCEND_ARCH", "aarch64-linux")
VENDOR      = os.environ.get("CUSTOM_OP_VENDOR", "custom_transformer")
VENDOR_DIR  = os.path.join(ASCEND_HOME, "opp", "vendors", VENDOR)

sources = [
    os.path.join(BASE_DIR, "csrc", "registration.cpp"),
    os.path.join(BASE_DIR, "csrc", "causal_conv1d.cpp"),
    os.path.join(BASE_DIR, "csrc", "aclnn_torch_adapter", "NPUBridge.cpp"),
    os.path.join(BASE_DIR, "csrc", "aclnn_torch_adapter", "NPUStorageImpl.cpp"),
]
includes = [
    os.path.join(BASE_DIR, "csrc"),
    os.path.join(PYTORCH_NPU, "include"),
    os.path.join(PYTORCH_NPU, "include/third_party/acl/inc"),
    os.path.join(ASCEND_HOME, ASCEND_ARCH, "include"),
    os.path.join(ASCEND_HOME, ASCEND_ARCH, "include", "aclnn"),
    os.path.join(VENDOR_DIR, "op_api", "include"),
    os.path.join(VENDOR_DIR, "op_api", "include", "aclnnop"),
]
libdirs = [
    os.path.join(ASCEND_HOME, ASCEND_ARCH, "lib64"),
    os.path.join(VENDOR_DIR, "op_api", "lib"),
]
extra_link = []
for d in libdirs:
    if os.path.exists(d):
        extra_link += ['-L' + d, '-Wl,-rpath,' + d]

setup(
    name="custom_ops",
    version='1.0',
    packages=find_packages(),
    ext_modules=[NpuExtension(
        name="custom_ops_lib",
        sources=sources,
        extra_compile_args=['-I' + p for p in includes if os.path.exists(p)],
        library_dirs=libdirs,
        libraries=["ascendcl", "cust_opapi"],
        extra_link_args=extra_link,
    )],
    cmdclass={"build_ext": BuildExtension},
)
```

The `-Wl,-rpath` lets the resulting `.so` find `libcust_opapi.so` at
runtime without `LD_LIBRARY_PATH`.

---

## 4. Build, install, smoke test

```bash
cd torch_custom
TMPDIR=/data2/tmp python3 setup.py bdist_wheel
TMPDIR=/data2/tmp pip3 install dist/*.whl --force-reinstall --no-deps

# rpath should already cover this, but if you skip it:
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_transformer/op_api/lib:$LD_LIBRARY_PATH

python3 - <<'PY'
import torch, torch_npu
import custom_ops_lib

bsz, dim, sl, w, sln = 4, 4096, 1, 4, 3
x = torch.randn(bsz, sl, dim, device='npu', dtype=torch.bfloat16)
weight = torch.randn(w, dim, device='npu', dtype=torch.bfloat16)
cs = torch.randn(bsz + 2, sln, dim, device='npu', dtype=torch.bfloat16)
ci = list(range(bsz))   # int[] - no host sync at call time
y = torch.ops.myops.causal_conv1d_fla_update(
    x, weight, cs, ci, None, True, -1, None)
torch.npu.synchronize()
print('OK', y.shape, y.flatten()[0].item())
PY
```

If accuracy and shape check out, the integration is complete.

---

## 5. Adapting the existing test script

The test was originally written against another binding under
`torch.ops.npu.<op>`. Two changes:

1. Switch the Python-side import:
   ```python
   import torch_npu
   import custom_ops_lib  # was: import sgl_kernel_npu
   ```

2. Switch the namespace:
   ```python
   y = torch.ops.myops.causal_conv1d_fla_update(...)
   #             ^^^^^                was: torch.ops.npu
   ```

3. Pass index inputs as Python lists, not NPU tensors:
   ```python
   conv_state_indices = list(range(bsz))                       # not torch.arange(...).npu()
   num_accepted_tokens = [nat] * bsz if nat is not None else None
   ```
   The reference path that compared against `vllm_causal_conv1d_update_ref`
   still wants tensors, so wrap on the call site:
   ```python
   y_ref = vllm_causal_conv1d_update_ref(
       x.cpu(), weight.cpu(), conv_state_ref,
       torch.tensor(conv_state_indices, dtype=torch.int64),
       ...,
       num_accepted_tokens=torch.tensor(num_accepted_tokens, dtype=torch.int64)
           if num_accepted_tokens is not None else None,
   )
   ```

---

## 6. Performance comparison (spec_decode_large_batch, bsz=140 dim=4096 sl=4)

| Path                                                    | Device kernel avg | Python E2E |
|---------------------------------------------------------|-------------------|------------|
| sgl-kernel-npu, hand-rolled aclrtlaunch (pre-opt)       | ~113 us           | 218 us     |
| sgl-kernel-npu, hand-rolled aclrtlaunch (post-opt)      | ~72 us            | 104 us     |
| **PR50 + CANN OPP + EXEC_NPU_CMD (Tensor index, .cpu())** | **40 us**         | 200 us     |
| **PR50 + CANN OPP + EXEC_NPU_CMD (int[] index)**          | **38.7 us**       | **95.9 us** |

Two takeaways:
- The kernel itself runs ≈40us on device through the OPP framework,
  which is what PR50 advertises. Going through the upstream framework
  is fastest because it gets stride-loop scheduling, executor caching,
  and batch-friendly `KERNEL_TASK_TYPE_AIV_ONLY` dispatch for free.
- Picking `int[]` over `Tensor` for index inputs cuts ~100us of E2E
  overhead per call by removing the implicit `.cpu()` sync.

---

## 7. Common pitfalls and gotchas

| Symptom                                                        | Cause                                                                                       | Fix |
|---------------------------------------------------------------|----------------------------------------------------------------------------------------------|-----|
| `gawk: command not found` from `build.sh`                      | mawk doesn't have `strftime`                                                                | patch the gawk pipe to `awk` shelling out to `date` (§2.1) |
| `Not enough space left in /root` from `.run` install            | self-extract uses `/tmp` or `$HOME`                                                          | `TMPDIR=/data2/tmp ./...run` |
| `No space left on device` mid-build                            | overlay/home tight                                                                           | symlink `build/` and `dist/` to a roomy disk (§2.4) |
| Extension import succeeds, op call **segfaults** silently      | hand-rolled aclnn call without PTA cache + dlopen lookups                                   | use `EXEC_NPU_CMD` from `aclnn_torch_adapter` (§3.1) |
| `aclnn<Op>Tensor*` segfaults; `aclnn<Op>` works                | host tiling for the Tensor flavor reads device data on host path                            | use the `aclIntArray` flavor (i.e. `aclnn<Op>` without the `Tensor` suffix) and pass `int[]` |
| Schema rejects positional args                                 | optional arg without default + missing call-site value                                      | always pass `None` for `Tensor?` / `int[]?` arguments, or set defaults in the schema |
| `cannot find -lcust_opapi`                                     | vendor lib dir not on `library_dirs`                                                        | add `${ASCEND_HOME_PATH}/opp/vendors/<vendor>/op_api/lib` to `setup.py`'s `library_dirs` |
| Loaded extension can't find `libcust_opapi.so`                 | rpath missing                                                                                | add `-Wl,-rpath,<vendor>/op_api/lib` to `extra_link_args`, or export `LD_LIBRARY_PATH` |
| Python E2E slow but device kernel fast                         | implicit `.cpu()` sync in binding                                                            | switch index args to `int[]`, pass Python lists |
| CANN says it can't find your op proto                          | vendor not in `vendors/config.ini`'s `load_priority=`                                       | reinstall the run package, or `export ASCEND_CUSTOM_OPP_PATH=<vendor_dir>` |

---

## 8. Repo layout summary

```
fla-npu/
├── chunk_gated_delta_rule/causal_conv1d/    # operator source (kernel author)
│   ├── op_host/{def,infershape,tiling}.cpp
│   ├── op_kernel/causal_conv1d.{cpp,h}
│   └── ...
├── build.sh                                  # CANN build script (--pkg --soc=...)
├── build_out/cann-ops-transformer-*.run     # produced by build.sh
└── torch_custom/                             # python binding (this guide)
    ├── csrc/
    │   ├── registration.cpp
    │   ├── causal_conv1d.cpp
    │   └── aclnn_torch_adapter/             # vendored from vllm-ascend
    ├── custom_ops/
    │   ├── __init__.py
    │   └── causal_conv1d.py
    ├── test/
    │   └── test_conv1d_update.py
    ├── setup.py
    └── dist/custom_ops-*.whl                # produced by setup.py bdist_wheel
```

The same scaffolding works for any other operator: drop a new
`<op>.cpp` next to `causal_conv1d.cpp`, add its schema to
`registration.cpp`, re-export it from `custom_ops/__init__.py`, and
rebuild.
