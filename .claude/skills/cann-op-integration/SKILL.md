---
name: cann-op-integration
description: Use this skill whenever the user wants to expose an Ascend CANN custom operator (source in op_host/ + op_kernel/ form) to Python/PyTorch as torch.ops.<ns>.<op>. It walks through building the CANN custom-op run package, installing it under the custom_transformer vendor, writing a torch_custom extension that calls the aclnn entrypoints via EXEC_NPU_CMD, and packaging as a pip-installable wheel. Trigger this skill whenever the user mentions integrating a CANN operator, wrapping an aclnn op for torch, building a torch binding for an Ascend custom op, a cann-ops-transformer .run package, the custom_transformer vendor, aclnn<OpName> entrypoints, or when they point at a repo with op_host/ + op_kernel/ directories and ask to get it callable from Python. Use this even if the user just says "接入算子", "wrap this op", "make it callable from torch", or "from CANN source to pip install" — the signal is CANN custom op source + the need for a Python/torch entrypoint.
---

# CANN Custom Operator → torch.ops Integration

## Goal

Take a CANN custom operator that ships as `op_host/` + `op_kernel/` source
(e.g. flash-linear-attention-npu PR#50's `causal_conv1d`, or any equivalent)
and deliver a `pip install`-ready Python wheel so callers can invoke it
as `torch.ops.<ns>.<op>(...)` on NPU tensors.

The approach produces two artifacts:

1. **CANN custom-op run package** installed under
   `${ASCEND_HOME_PATH}/opp/vendors/<vendor>/`. Exposes the operator via
   `libcust_opapi.so` with `aclnn<OpName>` / `aclnn<OpName>GetWorkspaceSize`
   entrypoints and drops a public header in `op_api/include/aclnnop/`.
2. **Python wheel** (`custom_ops-*.whl`) carrying a torch extension that
   declares the schema with `TORCH_LIBRARY`, dispatches to a C++ impl via
   `TORCH_LIBRARY_IMPL(..., PrivateUse1, ...)`, and calls `EXEC_NPU_CMD`
   through a vendored `aclnn_torch_adapter` from vllm-ascend.

## When to reach for this skill

- User hands you a repo/branch like "here's PR#50 of flash-linear-attention-npu,
  wire it up so Python can call it."
- User has `op_host/*_def.cpp` + `op_kernel/*.cpp` and wants `torch.ops.<ns>.<op>`
  without writing a full vLLM-style monorepo.
- User wants to reuse a CANN op that ships as a vendor run package but has no
  PyTorch binding yet.

If the op is already exposed via `torch_npu.npu.*` or already has a wheel,
use the existing path — don't re-wrap.

## End-to-end flow

Execute these steps in order. At each step, confirm the artifact exists
before moving on — silent failures here turn into segfaults or wrong-result
ops later.

1. **Locate the CANN operator source.** Identify the `<op_root>/<op_name>/`
   directory holding `op_host/` + `op_kernel/`. Skim `op_host/*_def.cpp` to
   find the OpDef name — that determines the `aclnn<OpName>` entrypoint.
   Note `.ValueDepend(OPTIONAL)` inputs: those get dual `aclnn<Op>` (IntArray)
   and `aclnn<Op>Tensor` flavors. Prefer the IntArray flavor from the torch
   side; the Tensor flavor's host tiling has historically segfaulted when
   called through a hand-rolled binding.

2. **Build the CANN run package.**
   `TMPDIR=<roomy> bash build.sh --pkg --soc=ascend910b --ops=<op_name>`
   in the operator repo root. Output: `build_out/cann-ops-*.run`.
   - If `gawk` missing: patch the timestamp pipe to plain `awk + date`.
     See `references/integration_guide.md` §2.1.
   - If `/` or `/home` is tight: symlink `build/` and `dist/` to a bigger
     disk *before* building. See §2.4.

3. **Install the run package.**
   `TMPDIR=<roomy> ./build_out/cann-ops-*.run`. Expect `SUCCESS`.
   After install, verify these exist:
   - `${ASCEND_HOME_PATH}/opp/vendors/<vendor>/op_api/include/aclnnop/aclnn_<op>.h`
   - `${ASCEND_HOME_PATH}/opp/vendors/<vendor>/op_api/lib/libcust_opapi.so`
   - The vendor listed in `${ASCEND_HOME_PATH}/opp/vendors/config.ini` under
     `load_priority=`.

4. **Scaffold the Python binding.** Expected layout:
   ```
   torch_custom/
   ├── csrc/
   │   ├── registration.cpp          # TORCH_LIBRARY schema
   │   ├── <op>.cpp                  # impl: EXEC_NPU_CMD call
   │   └── aclnn_torch_adapter/      # copy from vllm-ascend (see below)
   ├── custom_ops/
   │   ├── __init__.py
   │   └── <op>.py                   # thin Python wrapper
   ├── test/
   │   └── test_<op>.py
   └── setup.py
   ```
   Vendor the `aclnn_torch_adapter` directory (5 files, ~600 lines) from
   [vllm-ascend](https://github.com/vllm-project/vllm-ascend) at
   `csrc/aclnn_torch_adapter/`. Do NOT try to call aclnn directly — naive
   `aclCreateTensor` + `aclnn<Op>GetWorkspaceSize` calls segfault because
   they bypass torch_npu's PTA cache and dlopen-resolved symbol table.
   `EXEC_NPU_CMD` (which that adapter provides) sets both up correctly.

5. **Write the three code files.** Templates in `assets/` (copy + edit).
   Key invariants:
   - Schema index args as `int[]` / `int[]?`, not `Tensor` — the aclnn
     IntArray flavor wants host values anyway, and this avoids a silent
     `.cpu()` sync on every call (≈100us E2E overhead).
   - Pass `c10::nullopt` for unused optional aclnn args; the adapter's
     `ConvertType(optional)` translates that to a `nullptr` aclTensor/
     aclIntArray which the host treats as absent.
   - `run_mode` and other attribute ints come after all data inputs and
     before the output tensor. Match the order in `aclnn_<op>.h`.
   - Register impls under `TORCH_LIBRARY_IMPL(<ns>, PrivateUse1, m)`.

6. **Build + install + smoke test.**
   ```bash
   cd torch_custom
   TMPDIR=<roomy> python3 setup.py bdist_wheel
   TMPDIR=<roomy> pip3 install dist/*.whl --force-reinstall --no-deps
   ```
   The `-Wl,-rpath` entry in `setup.py` should let the `.so` find
   `libcust_opapi.so` without `LD_LIBRARY_PATH`. If your build lacks rpath:
   `export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/<vendor>/op_api/lib:$LD_LIBRARY_PATH`.

   Minimal smoke test:
   ```python
   import torch, torch_npu
   import custom_ops_lib
   y = torch.ops.<ns>.<op>(...)
   torch.npu.synchronize()
   ```

7. **Adapt the accuracy/perf test.** If an existing test targets another
   binding (e.g. `torch.ops.npu.<op>` via a different extension), three
   edits are usually enough:
   - Swap the import (`sgl_kernel_npu` → `custom_ops_lib`).
   - Swap the namespace (`torch.ops.npu.*` → `torch.ops.<ns>.*`).
   - Index args: pass Python lists (`list(range(bsz))`, `[val] * bsz`)
     instead of device int tensors.

## Code templates

See `assets/registration.cpp.tmpl`, `assets/op_impl.cpp.tmpl`, and
`assets/setup.py.tmpl` for starting points. Fill in:

- `<ns>` — torch op namespace (e.g. `myops`)
- `<op>` — schema name (e.g. `causal_conv1d_fla_update`)
- `<aclnn_api>` — aclnn entrypoint name (e.g. `aclnnCausalConv1d`)
- `<vendor>` — custom-op vendor directory (default `custom_transformer`)
- argument list / schema — match `aclnn_<op>.h` order exactly

## Troubleshooting pointers

If anything goes wrong, consult `references/integration_guide.md` §7.
The short form:

- Segfault inside `aclnn<Op>GetWorkspaceSize` → use `EXEC_NPU_CMD`, not
  direct `aclnn` calls; also use the IntArray flavor, not the Tensor one.
- Extension loads but `torch.ops.<ns>.<op>` missing → missing
  `TORCH_LIBRARY` schema, or `PYBIND11_MODULE` block not present.
- `cannot find -lcust_opapi` → vendor lib dir not on `library_dirs`.
- Slow E2E despite fast device kernel → index args still going through
  tensor `.cpu()`. Switch schema to `int[]`.

## Deeper reference

`references/integration_guide.md` has the full doc with measured
perf numbers, every pitfall I hit during the first pass, and the
complete rationale for why the `aclnn_torch_adapter` detour is
necessary. Read it when:
- The user asks *why* a particular design choice (Tensor vs IntArray,
  EXEC_NPU_CMD vs direct aclnn, rpath vs LD_LIBRARY_PATH).
- Something fails in a way the brief troubleshooting list doesn't cover.
- You want to cite concrete before/after timing.
