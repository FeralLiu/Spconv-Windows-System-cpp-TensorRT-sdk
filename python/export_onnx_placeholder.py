#!/usr/bin/env python
"""Placeholder ONNX export example for the planned v1.1 TensorRT plugin.

Status: PLACEHOLDER (v1.0). The TensorRT plugin (`spconv_trt_plugin.dll`) is not
implemented yet, and the `onnx` package is intentionally not required by this
repository. This script documents the custom-node contract that
`python/export_test_data.py` + a future exporter will produce so the plugin
can be developed without changing the model-side interface.

Planned custom ONNX node
------------------------
    op_type   : SparseConvolution
    domain    : spconv
    inputs    : features [N, C_in] f32
                indices  [N, 4]    i32   (batch, z, y, x)
                weight   [C_out, K, K, K, C_in] f32   (KRSC)
                bias     [C_out]   f32   (optional)
    outputs   : out_features [N_out, C_out] f32
                out_indices  [N_out, 4]     i32
    attributes: in_channels, out_channels, ksize (3 ints), stride (3 ints),
                padding (3 ints), dilation (3 ints), output_padding (3 ints),
                subm (int 0/1), transposed (int 0/1), bias (int 0/1),
                act_type (int, tv::gemm::Activation: 0=None, 1=ReLU, ...)

Template for the real exporter (torch 2.x legacy exporter):

    import torch
    from torch.onnx import register_custom_op_symbolic
    from spconv.core import ConvAlgo
    from spconv.pytorch.conv import SparseConvolution

    # 1. Wrap the spconv module in a torch.library custom op
    #    (e.g. torch.library.custom_op("spconv::sparse_conv3d", mutates_args=()))
    #    and implement it by calling the real spconv forward.
    # 2. Register a symbolic that emits the custom node above:
    #
    #    def symbolic(g, features, indices, weight, bias):
    #        return g.op(
    #            "spconv::SparseConvolution",
    #            features, indices, weight, bias,
    #            in_channels_i=4, out_channels_i=8,
    #            ksize_i=[3, 3, 3], stride_i=[1, 1, 1],
    #            padding_i=[1, 1, 1], dilation_i=[1, 1, 1],
    #            output_padding_i=[0, 0, 0],
    #            subm_i=1, transposed_i=0, bias_i=0,
    #            act_type_i=0,
    #            outputs=2)
    #
    #    register_custom_op_symbolic("spconv::sparse_conv3d", symbolic, 17)
    # 3. torch.onnx.export(model, args, "spconv_placeholder.onnx", opset_version=17)
    # 4. trtexec --plugins=spconv_trt_plugin.dll --onnx=... --saveEngine=...

Run this script to print the contract; it exits 0 without writing files.
"""

from __future__ import annotations


NODE_CONTRACT = {
    "op_type": "SparseConvolution",
    "domain": "spconv",
    "inputs": [
        ("features", "float32 [N, C_in]"),
        ("indices", "int32 [N, 4] (batch, z, y, x)"),
        ("weight", "float32 [C_out, K, K, K, C_in] KRSC"),
        ("bias (optional)", "float32 [C_out]"),
    ],
    "outputs": [
        ("out_features", "float32 [N_out, C_out]"),
        ("out_indices", "int32 [N_out, 4]"),
    ],
    "attributes": {
        "in_channels": "int",
        "out_channels": "int",
        "ksize": "int[3]",
        "stride": "int[3]",
        "padding": "int[3]",
        "dilation": "int[3]",
        "output_padding": "int[3]",
        "subm": "int (0/1)",
        "transposed": "int (0/1)",
        "bias": "int (0/1)",
        "act_type": "int (tv::gemm::Activation: 0=None, 1=ReLU, 2=Sigmoid, 3=LeakyReLU)",
    },
    "notes": [
        "N_out is data-dependent for strided convs; the plugin reports -1 in "
        "getOutputDimensions and resolves it at enqueue time.",
        "The TensorRT plugin must back StaticAllocator with the TRT workspace "
        "and reserve room for ThrustTemp (see trt_plugin/README.md).",
        "v1.0 ships only the bare spconv.dll; this exporter is not functional yet.",
    ],
}


def main() -> None:
    print("=== v1.1 TensorRT plugin ONNX node contract (placeholder) ===")
    for key in ("op_type", "domain"):
        print(f"{key:10s}: {NODE_CONTRACT[key]}")
    print("inputs    :")
    for name, desc in NODE_CONTRACT["inputs"]:
        print(f"  - {name}: {desc}")
    print("outputs   :")
    for name, desc in NODE_CONTRACT["outputs"]:
        print(f"  - {name}: {desc}")
    print("attributes:")
    for name, desc in NODE_CONTRACT["attributes"].items():
        print(f"  - {name}: {desc}")
    print("notes     :")
    for note in NODE_CONTRACT["notes"]:
        print(f"  * {note}")
    print("\nNo ONNX file written (v1.0 placeholder). See the module docstring "
          "for the exporter template.")


if __name__ == "__main__":
    main()
