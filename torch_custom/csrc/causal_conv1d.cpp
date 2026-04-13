/**
 * @file causal_conv1d.cpp
 *
 * torch binding for the CausalConv1d custom op (PR50).
 * Uses the EXEC_NPU_CMD adapter from vllm-ascend.
 */
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>

#include "acl/acl.h"
#include "aclnn_torch_adapter/op_api_common.h"

namespace {

at::Tensor causal_conv1d_fla_update(const at::Tensor &x,
                                    const at::Tensor &weight,
                                    const at::Tensor &conv_state,
                                    at::IntArrayRef conv_state_indices,
                                    const c10::optional<at::Tensor> &bias,
                                    bool activation_mode,
                                    int64_t pad_slot_id,
                                    c10::optional<at::IntArrayRef> num_accepted_tokens) {
    auto out = at::empty(x.sizes(), x.options());

    c10::optional<at::IntArrayRef> qsl_opt = c10::nullopt;
    c10::optional<at::IntArrayRef> ci_opt = conv_state_indices;
    c10::optional<at::IntArrayRef> ism_opt = c10::nullopt;

    int64_t act_mode = activation_mode ? 1 : 0;
    int64_t run_mode = 1;
    EXEC_NPU_CMD(aclnnCausalConv1d, x, weight, bias, conv_state,
                 qsl_opt, ci_opt, ism_opt, num_accepted_tokens,
                 act_mode, pad_slot_id, run_mode, out);
    return out;
}

at::Tensor causal_conv1d_fla_prefill(const at::Tensor &x,
                                     const at::Tensor &weight,
                                     const at::Tensor &conv_state,
                                     at::IntArrayRef query_start_loc,
                                     c10::optional<at::IntArrayRef> cache_indices,
                                     c10::optional<at::IntArrayRef> initial_state_mode,
                                     const c10::optional<at::Tensor> &bias,
                                     bool activation_mode,
                                     int64_t pad_slot_id) {
    auto out = at::empty(x.sizes(), x.options());

    c10::optional<at::IntArrayRef> qsl_opt = query_start_loc;
    c10::optional<at::IntArrayRef> nat_opt = c10::nullopt;

    int64_t act_mode = activation_mode ? 1 : 0;
    int64_t run_mode = 0;
    EXEC_NPU_CMD(aclnnCausalConv1d, x, weight, bias, conv_state,
                 qsl_opt, cache_indices, initial_state_mode, nat_opt,
                 act_mode, pad_slot_id, run_mode, out);
    return out;
}

}  // namespace

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("causal_conv1d_fla_update", torch::dispatch(c10::DispatchKey::PrivateUse1,
                                                       TORCH_FN(causal_conv1d_fla_update)));
    m.impl("causal_conv1d_fla_prefill", torch::dispatch(c10::DispatchKey::PrivateUse1,
                                                        TORCH_FN(causal_conv1d_fla_prefill)));
}
