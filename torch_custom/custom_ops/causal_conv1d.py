import torch
import custom_ops_lib  # noqa: F401  (registers torch.ops.myops.*)


def _to_int_list(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.int64).tolist()
    return list(x)


def causal_conv1d_fla_update(
    x,
    weight,
    conv_state,
    conv_state_indices,
    bias=None,
    activation_mode=True,
    pad_slot_id=-1,
    num_accepted_tokens=None,
):
    return torch.ops.myops.causal_conv1d_fla_update(
        x,
        weight,
        conv_state,
        _to_int_list(conv_state_indices),
        bias,
        bool(activation_mode),
        int(pad_slot_id),
        _to_int_list(num_accepted_tokens),
    )


def causal_conv1d_fla_prefill(
    x,
    weight,
    conv_state,
    query_start_loc,
    cache_indices=None,
    initial_state_mode=None,
    bias=None,
    activation_mode=True,
    pad_slot_id=-1,
):
    return torch.ops.myops.causal_conv1d_fla_prefill(
        x,
        weight,
        conv_state,
        _to_int_list(query_start_loc),
        _to_int_list(cache_indices),
        _to_int_list(initial_state_mode),
        bias,
        bool(activation_mode),
        int(pad_slot_id),
    )
