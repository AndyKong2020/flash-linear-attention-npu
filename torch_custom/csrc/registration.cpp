/**
 * @file registration.cpp
 *
 * Copyright (C) 2024-2025. Tianjin University, Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <torch/library.h>
#include <torch/extension.h>

TORCH_LIBRARY(myops, m) {
    m.def("causal_conv1d_fla_update(Tensor x, Tensor weight, Tensor conv_state, int[] conv_state_indices, Tensor? bias, bool activation_mode, int pad_slot_id, int[]? num_accepted_tokens) -> Tensor");
    m.def("causal_conv1d_fla_prefill(Tensor x, Tensor weight, Tensor conv_state, int[] query_start_loc, int[]? cache_indices, int[]? initial_state_mode, Tensor? bias, bool activation_mode, int pad_slot_id) -> Tensor");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}