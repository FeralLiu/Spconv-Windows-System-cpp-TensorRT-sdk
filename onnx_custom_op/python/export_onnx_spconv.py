#!/usr/bin/env python
"""Export ONNX models with spconv_custom::* custom nodes for ORT custom-op tests.

Run with the spconv_test conda env (needs torch, spconv, onnx):

    conda run -n spconv_test python onnx_custom_op/python/export_onnx_spconv.py

Models written to onnx_custom_op/models/:
    subm.onnx               spconv_custom::SubMConv3d          (sample_data/subm)
    spconv_s2.onnx          spconv_custom::SparseConv3d s=2    (sample_data/spconv_s2)
    bias_relu.onnx          spconv_custom::SubMConv3d + bias + ReLU (sample_data/bias_relu)
    spconv_311.onnx         spconv_custom::SparseConv3d (k=(3,1,1), s=(2,1,1), p=(1,0,0))
    sparse_to_dense.onnx    spconv_custom::SparseToDense       (spatial_shape=[10,10,10])
    mini_chain.onnx         SubMConv3d -> SparseConv3d(s=2) -> SubMConv3d(+bias+ReLU) -> SparseToDense

Reference data for SparseToDense and the mini chain is written to
onnx_custom_op/test_data/.

Node contract (domain `spconv_custom`, opset version 1):
    SubMConv3d(features, indices, weight, [bias]) -> (out_features, out_indices)
    SparseConv3d(features, indices, weight, [bias]) -> (out_features, out_indices)
    SparseToDense(features, indices) -> (dense_tensor)
    attributes: spatial_shape, kernel_size, stride, padding, dilation, algo,
                has_bias, activation (and batch_size for SparseToDense).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper
from torch import Tensor, nn

import spconv
from cumm import tensorview as tv
from spconv.core import ConvAlgo
from spconv.pytorch import SparseConv3d, SparseConvTensor
from spconv.pytorch.conv import SparseConvolution

WORK_ROOT = Path(__file__).resolve().parents[1]          # onnx_custom_op/
REPO_ROOT = WORK_ROOT.parent                             # repo root
SAMPLE_DIR = REPO_ROOT / "sample_data"
MODELS_DIR = WORK_ROOT / "models"
DATA_DIR = WORK_ROOT / "test_data"


# ----------------------------------------------------------------------------
# torch.library custom ops + ONNX symbolic registration
# ----------------------------------------------------------------------------
def _dummy_conv_outputs(features: Tensor, indices: Tensor, weight: Tensor
                        ) -> Tuple[Tensor, Tensor]:
    """Dummy eager implementation used only while tracing torch.onnx."""
    out = torch.zeros((features.shape[0], weight.shape[0]),
                      dtype=features.dtype, device=features.device)
    return out, indices.clone()


def _dummy_conv_fake(features: Tensor, indices: Tensor, weight: Tensor
                     ) -> Tuple[Tensor, Tensor]:
    out = torch.empty((features.shape[0], weight.shape[0]),
                      dtype=features.dtype, device=features.device)
    return out, torch.empty_like(indices)


def make_conv_variant(torch_name: str, onnx_op: str, spatial_shape: List[int],
                      kernel_size: List[int], stride: List[int],
                      padding: List[int], dilation: List[int],
                      has_bias: bool, activation: str, algo: int = 0):
    """Register a torch custom op + ONNX symbolic emitting spconv_custom::{onnx_op}."""
    qualname = f"spconv_exp::{torch_name}"

    if has_bias:
        @torch.library.custom_op(qualname, mutates_args=())
        def op(features: Tensor, indices: Tensor, weight: Tensor,
               bias: Tensor) -> Tuple[Tensor, Tensor]:
            return _dummy_conv_outputs(features, indices, weight)

        @op.register_fake
        def _(features, indices, weight, bias):
            return _dummy_conv_fake(features, indices, weight)

        def symbolic(g, features, indices, weight, bias):
            return g.op(
                f"spconv_custom::{onnx_op}", features, indices, weight, bias,
                spatial_shape_i=list(spatial_shape),
                kernel_size_i=list(kernel_size),
                stride_i=list(stride),
                padding_i=list(padding),
                dilation_i=list(dilation),
                algo_i=int(algo),
                has_bias_i=1,
                activation_s=activation,
                outputs=2)
    else:
        @torch.library.custom_op(qualname, mutates_args=())
        def op(features: Tensor, indices: Tensor, weight: Tensor
               ) -> Tuple[Tensor, Tensor]:
            return _dummy_conv_outputs(features, indices, weight)

        @op.register_fake
        def _(features, indices, weight):
            return _dummy_conv_fake(features, indices, weight)

        def symbolic(g, features, indices, weight):
            return g.op(
                f"spconv_custom::{onnx_op}", features, indices, weight,
                spatial_shape_i=list(spatial_shape),
                kernel_size_i=list(kernel_size),
                stride_i=list(stride),
                padding_i=list(padding),
                dilation_i=list(dilation),
                algo_i=int(algo),
                has_bias_i=0,
                activation_s=activation,
                outputs=2)

    torch.onnx.register_custom_op_symbolic(qualname, symbolic, 17)
    return op


def make_sparse_to_dense_variant(torch_name: str, spatial_shape: List[int],
                                 batch_size: int = 1):
    qualname = f"spconv_exp::{torch_name}"
    D, H, W = [int(v) for v in spatial_shape]

    @torch.library.custom_op(qualname, mutates_args=())
    def op(features: Tensor, indices: Tensor) -> Tensor:
        C = features.shape[1]
        return torch.zeros((batch_size, C, D, H, W),
                           dtype=features.dtype, device=features.device)

    @op.register_fake
    def _(features, indices):
        C = features.shape[1]
        return torch.empty((batch_size, C, D, H, W),
                           dtype=features.dtype, device=features.device)

    def symbolic(g, features, indices):
        return g.op(
            "spconv_custom::SparseToDense", features, indices,
            spatial_shape_i=list(spatial_shape),
            batch_size_i=int(batch_size))

    torch.onnx.register_custom_op_symbolic(qualname, symbolic, 17)
    return op


# ----------------------------------------------------------------------------
# ONNX post-processing / reporting
# ----------------------------------------------------------------------------
def finalize_onnx(path: Path) -> onnx.ModelProto:
    model = onnx.load(str(path))
    # ORT 1.18 supports IR version <= 10; normalize to 9 for safety.
    if model.ir_version > 9:
        model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return model


def describe_model(path: Path) -> dict:
    model = onnx.load(str(path))
    rel = path.relative_to(WORK_ROOT).as_posix()
    opsets = [(o.domain or "ai.onnx", o.version) for o in model.opset_import]
    print(f"\n=== {rel} (ir_version={model.ir_version}, opsets={opsets}) ===")

    def vi_desc(vi):
        tt = vi.type.tensor_type
        dtype = TensorProto.DataType.Name(tt.elem_type)
        dims = [d.dim_value if d.HasField("dim_value") else (d.dim_param or "?")
                for d in tt.shape.dim]
        return {"name": vi.name, "dtype": dtype, "dims": dims}

    inputs = [vi_desc(vi) for vi in model.graph.input]
    outputs = [vi_desc(vi) for vi in model.graph.output]
    print("  inputs:")
    for d in inputs:
        print(f"    - {d['name']}: {d['dtype']} {d['dims']}")
    if model.graph.initializer:
        print("  initializers:")
        for init in model.graph.initializer:
            print(f"    - {init.name}: {list(init.dims)}")
    print("  outputs:")
    for d in outputs:
        print(f"    - {d['name']}: {d['dtype']} {d['dims']}")
    print("  nodes:")
    nodes = []
    for node in model.graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        # bytes -> str for printing/JSON friendliness
        attrs_py = {k: (v.decode() if isinstance(v, bytes) else v)
                    for k, v in attrs.items()}
        print(f"    - {node.domain or 'ai.onnx'}::{node.op_type} "
              f"inputs={list(node.input)} outputs={list(node.output)}")
        print(f"      attrs={attrs_py}")
        nodes.append({"domain": node.domain or "ai.onnx", "op_type": node.op_type,
                      "inputs": list(node.input), "outputs": list(node.output),
                      "attrs": attrs_py})
    return {"file": rel, "ir_version": model.ir_version, "opsets": opsets,
            "inputs": inputs, "outputs": outputs, "initializers":
            [{"name": i.name, "dims": list(i.dims)} for i in model.graph.initializer],
            "nodes": nodes}


# ----------------------------------------------------------------------------
# Export: single-node conv models from sample_data
# ----------------------------------------------------------------------------
def _read_bin(path: Path, dtype: np.dtype, shape) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=dtype)
    return arr.reshape(shape)


def export_single_conv_case(case_name: str, torch_variant: str) -> dict:
    case_dir = SAMPLE_DIR / case_name
    meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))

    spatial = [int(v) for v in meta["spatial_shape"]]
    k = int(meta["kernel_size"])
    ksize = [k, k, k]
    stride = [int(meta["stride"])] * 3
    padding = [int(meta["padding"])] * 3
    dilation = [1, 1, 1]
    has_bias = bool(meta["bias"])
    activation = "ReLU" if "ReLU" in meta["activation"] else "None"
    subm = bool(meta["subm"])
    onnx_op = "SubMConv3d" if subm else "SparseConv3d"

    N = int(meta["num_voxels"])
    C_in = int(meta["in_channels"])
    C_out = int(meta["out_channels"])
    weight_shape = tuple(int(v) for v in meta["weight_shape"])

    features = torch.from_numpy(
        _read_bin(case_dir / "in_feat.bin", np.float32, (N, C_in)).copy())
    indices = torch.from_numpy(
        _read_bin(case_dir / "in_idx.bin", np.int32, (N, 4)).copy())
    weight = torch.from_numpy(
        _read_bin(case_dir / "weight.bin", np.float32, weight_shape).copy())
    bias = None
    if has_bias:
        bias = torch.from_numpy(
            _read_bin(case_dir / "bias.bin", np.float32, (C_out,)).copy())

    op = make_conv_variant(torch_variant, onnx_op, spatial, ksize, stride,
                           padding, dilation, has_bias, activation)

    if has_bias:
        class Wrapper(nn.Module):
            def forward(self, features, indices, weight, bias):
                return op(features, indices, weight, bias)

        args = (features, indices, weight, bias)
        input_names = ["features", "indices", "weight", "bias"]
    else:
        class Wrapper(nn.Module):
            def forward(self, features, indices, weight):
                return op(features, indices, weight)

        args = (features, indices, weight)
        input_names = ["features", "indices", "weight"]

    out_path = MODELS_DIR / f"{case_name}.onnx"
    conv_dynamic_axes = {
        "features": {0: "num_voxels"},
        "indices": {0: "num_voxels"},
        "out_features": {0: "num_out_voxels"},
        "out_indices": {0: "num_out_voxels"},
    }
    torch.onnx.export(
        Wrapper(), args, str(out_path), dynamo=False, opset_version=17,
        input_names=input_names, output_names=["out_features", "out_indices"],
        dynamic_axes=conv_dynamic_axes, do_constant_folding=False)
    finalize_onnx(out_path)
    return describe_model(out_path)


# ----------------------------------------------------------------------------
# Export: SparseToDense single-node + reference data
# ----------------------------------------------------------------------------
def export_sparse_to_dense() -> dict:
    spatial = [10, 10, 10]
    batch_size = 1
    sub_dir = SAMPLE_DIR / "subm"
    meta = json.loads((sub_dir / "meta.json").read_text(encoding="utf-8"))
    N = int(meta["num_voxels"])
    C = int(meta["out_channels"])

    features = _read_bin(sub_dir / "ref_out.bin", np.float32, (N, C)).copy()
    indices = _read_bin(sub_dir / "ref_out_idx.bin", np.int32, (N, 4)).copy()

    op = make_sparse_to_dense_variant("sparse_to_dense_s10", spatial, batch_size)

    class Wrapper(nn.Module):
        def forward(self, features, indices):
            return op(features, indices)

    out_path = MODELS_DIR / "sparse_to_dense.onnx"
    torch.onnx.export(
        Wrapper(),
        (torch.from_numpy(features), torch.from_numpy(indices)),
        str(out_path), dynamo=False, opset_version=17,
        input_names=["features", "indices"], output_names=["dense"],
        dynamic_axes={"features": {0: "num_voxels"},
                      "indices": {0: "num_voxels"}},
        do_constant_folding=False)
    finalize_onnx(out_path)
    info = describe_model(out_path)

    D, H, W = spatial
    dense = np.zeros((batch_size, C, D, H, W), dtype=np.float32)
    for i in range(N):
        b, z, y, x = [int(v) for v in indices[i]]
        if 0 <= b < batch_size and 0 <= z < D and 0 <= y < H and 0 <= x < W:
            dense[b, :, z, y, x] = features[i, :]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    features.tofile(DATA_DIR / "sparse_to_dense_in_feat.bin")
    indices.tofile(DATA_DIR / "sparse_to_dense_in_idx.bin")
    dense.tofile(DATA_DIR / "sparse_to_dense_ref_dense.bin")
    (DATA_DIR / "sparse_to_dense_meta.json").write_text(json.dumps({
        "spatial_shape": spatial, "batch_size": batch_size,
        "N": N, "C": C,
        "input_feat_shape": list(features.shape),
        "input_idx_shape": list(indices.shape),
        "ref_dense_shape": list(dense.shape),
        "source": "sample_data/subm/ref_out.bin + ref_out_idx.bin",
    }, indent=2) + "\n", encoding="utf-8")
    return info


# ----------------------------------------------------------------------------
# Export: mini chain and PyTorch reference
# ----------------------------------------------------------------------------
def export_mini_chain() -> dict:
    torch.manual_seed(2026)
    g_idx = torch.Generator().manual_seed(2026)
    linear = torch.randperm(1000, generator=g_idx)[:64]
    z = (linear // 100).to(torch.int32)
    y = ((linear // 10) % 10).to(torch.int32)
    x = (linear % 10).to(torch.int32)
    batch = torch.zeros(64, dtype=torch.int32)
    indices = torch.stack([batch, z, y, x], dim=1).contiguous()
    g_feat = torch.Generator().manual_seed(2027)
    features = torch.randn(64, 4, generator=g_feat, dtype=torch.float32)

    torch.manual_seed(3001)
    m1 = SparseConvolution(
        ndim=3, in_channels=4, out_channels=8, kernel_size=3, stride=1,
        padding=1, dilation=1, groups=1, bias=False, subm=True,
        algo=ConvAlgo.Native)
    torch.manual_seed(3002)
    m2 = SparseConv3d(8, 8, 3, stride=2, padding=1, bias=False,
                      algo=ConvAlgo.Native)
    torch.manual_seed(3003)
    m3 = SparseConvolution(
        ndim=3, in_channels=8, out_channels=8, kernel_size=3, stride=1,
        padding=1, dilation=1, groups=1, bias=True, subm=True,
        algo=ConvAlgo.Native, act_type=tv.gemm.Activation.ReLU)
    for m in (m1, m2, m3):
        m.eval()
    m1c, m2c, m3c = m1.cuda(), m2.cuda(), m3.cuda()

    # PyTorch + spconv reference (N=64)
    with torch.no_grad():
        f_cuda = features.cuda()
        i_cuda = indices.cuda()
        x_in = SparseConvTensor(f_cuda, i_cuda, [10, 10, 10], 1)
        y1 = m1c(x_in)
        y2 = m2c(y1)
        y3 = m3c(y2)
        torch.cuda.synchronize()
        ref_feat = y3.features.detach().cpu().contiguous().numpy().astype(np.float32)
        ref_idx = y3.indices.detach().cpu().contiguous().numpy().astype(np.int32)
        assert list(y2.spatial_shape) == [5, 5, 5], y2.spatial_shape

    dense = np.zeros((1, 8, 5, 5, 5), dtype=np.float32)
    for i in range(ref_feat.shape[0]):
        b, zz, yy, xx = [int(v) for v in ref_idx[i]]
        if 0 <= b < 1 and 0 <= zz < 5 and 0 <= yy < 5 and 0 <= xx < 5:
            dense[b, :, zz, yy, xx] = ref_feat[i, :]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    features.contiguous().numpy().astype(np.float32).tofile(DATA_DIR / "mini_chain_in_feat.bin")
    indices.contiguous().numpy().astype(np.int32).tofile(DATA_DIR / "mini_chain_in_idx.bin")
    dense.tofile(DATA_DIR / "mini_chain_ref_dense.bin")
    ref_feat.tofile(DATA_DIR / "mini_chain_ref_out_features.bin")
    ref_idx.tofile(DATA_DIR / "mini_chain_ref_out_idx.bin")

    # Second input set with a different voxel count (N=128) to verify that the
    # SAME dynamic-axes mini_chain.onnx works with dynamic N.
    dyn_n = 128
    g_idx2 = torch.Generator().manual_seed(4026)
    linear2 = torch.randperm(1000, generator=g_idx2)[:dyn_n]
    indices2 = torch.stack([
        torch.zeros(dyn_n, dtype=torch.int32),
        (linear2 // 100).to(torch.int32),
        ((linear2 // 10) % 10).to(torch.int32),
        (linear2 % 10).to(torch.int32),
    ], dim=1).contiguous()
    features2 = torch.randn(dyn_n, 4, generator=torch.Generator().manual_seed(4027),
                            dtype=torch.float32)
    with torch.no_grad():
        x2 = SparseConvTensor(features2.cuda(), indices2.cuda(), [10, 10, 10], 1)
        z1 = m1c(x2)
        z2 = m2c(z1)
        z3 = m3c(z2)
        torch.cuda.synchronize()
        ref2_feat = z3.features.detach().cpu().contiguous().numpy().astype(np.float32)
        ref2_idx = z3.indices.detach().cpu().contiguous().numpy().astype(np.int32)
        assert list(z2.spatial_shape) == [5, 5, 5], z2.spatial_shape
    dense2 = np.zeros((1, 8, 5, 5, 5), dtype=np.float32)
    for i in range(ref2_feat.shape[0]):
        b, zz, yy, xx = [int(v) for v in ref2_idx[i]]
        if 0 <= b < 1 and 0 <= zz < 5 and 0 <= yy < 5 and 0 <= xx < 5:
            dense2[b, :, zz, yy, xx] = ref2_feat[i, :]
    features2.contiguous().numpy().astype(np.float32).tofile(DATA_DIR / "mini_chain_dynN_in_feat.bin")
    indices2.contiguous().numpy().astype(np.int32).tofile(DATA_DIR / "mini_chain_dynN_in_idx.bin")
    dense2.tofile(DATA_DIR / "mini_chain_dynN_ref_dense.bin")

    # Weights as CPU tensors for ONNX initializers (KRSC layout).
    w1 = m1.weight.detach().cpu().contiguous()
    w2 = m2.weight.detach().cpu().contiguous()
    w3 = m3.weight.detach().cpu().contiguous()
    b3 = m3.bias.detach().cpu().contiguous()
    assert tuple(w1.shape) == (8, 3, 3, 3, 4)
    assert tuple(w2.shape) == (8, 3, 3, 3, 8)
    assert tuple(w3.shape) == (8, 3, 3, 3, 8)

    op1 = make_conv_variant("mini_subm_s1_s10", "SubMConv3d", [10, 10, 10],
                            [3, 3, 3], [1, 1, 1], [1, 1, 1], [1, 1, 1],
                            False, "None")
    op2 = make_conv_variant("mini_sparse_s2_s10", "SparseConv3d", [10, 10, 10],
                            [3, 3, 3], [2, 2, 2], [1, 1, 1], [1, 1, 1],
                            False, "None")
    op3 = make_conv_variant("mini_subm_bias_relu_s5", "SubMConv3d", [5, 5, 5],
                            [3, 3, 3], [1, 1, 1], [1, 1, 1], [1, 1, 1],
                            True, "ReLU")
    op_dense = make_sparse_to_dense_variant("mini_sparse_to_dense_s5", [5, 5, 5], 1)

    class MiniChain(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w1", w1.clone())
            self.register_buffer("w2", w2.clone())
            self.register_buffer("w3", w3.clone())
            self.register_buffer("b3", b3.clone())

        def forward(self, features, indices):
            f1, i1 = op1(features, indices, self.w1)
            f2, i2 = op2(f1, i1, self.w2)
            f3, i3 = op3(f2, i2, self.w3, self.b3)
            return op_dense(f3, i3)

    out_path = MODELS_DIR / "mini_chain.onnx"
    torch.onnx.export(
        MiniChain(), (features, indices), str(out_path), dynamo=False,
        opset_version=17, input_names=["features", "indices"],
        output_names=["dense"],
        dynamic_axes={"features": {0: "num_voxels"},
                      "indices": {0: "num_voxels"}},
        do_constant_folding=False)
    finalize_onnx(out_path)
    info = describe_model(out_path)

    (DATA_DIR / "mini_chain_meta.json").write_text(json.dumps({
        "spatial_shape": [10, 10, 10],
        "intermediate_spatial_shape": [5, 5, 5],
        "num_voxels": 64,
        "in_channels": 4,
        "hidden_channels": 8,
        "out_channels": 8,
        "num_out_voxels": int(ref_feat.shape[0]),
        "ref_dense_shape": list(dense.shape),
        "first4_dense": dense.reshape(-1)[:4].tolist(),
        "dynamic_n_test": {
            "num_voxels": dyn_n,
            "num_out_voxels": int(ref2_feat.shape[0]),
            "ref_dense_shape": list(dense2.shape),
            "first4_dense": dense2.reshape(-1)[:4].tolist(),
        },
    }, indent=2) + "\n", encoding="utf-8")
    return info


# ----------------------------------------------------------------------------
# Export: asymmetric downsampling conv (CenterPoint/BEVFusion conv_out style)
#   kernel_size=(3,1,1), stride=(2,1,1), padding=(1,0,0)
# ----------------------------------------------------------------------------
def export_spconv_311() -> dict:
    spatial = [10, 10, 10]
    ksize = [3, 1, 1]
    stride = [2, 1, 1]
    padding = [1, 0, 0]
    dilation = [1, 1, 1]
    C_in, C_out, N = 4, 8, 64

    g_idx = torch.Generator().manual_seed(3031)
    linear = torch.randperm(1000, generator=g_idx)[:N]
    indices = torch.stack([
        torch.zeros(N, dtype=torch.int32),
        (linear // 100).to(torch.int32),
        ((linear // 10) % 10).to(torch.int32),
        (linear % 10).to(torch.int32),
    ], dim=1).contiguous()
    features = torch.randn(N, C_in, generator=torch.Generator().manual_seed(3032),
                           dtype=torch.float32)

    torch.manual_seed(3033)
    conv = SparseConv3d(C_in, C_out, kernel_size=tuple(ksize), stride=tuple(stride),
                        padding=tuple(padding), dilation=1, bias=False,
                        algo=ConvAlgo.Native)
    conv.eval()
    weight = conv.weight.detach().cpu().contiguous()
    assert tuple(weight.shape) == (C_out, ksize[0], ksize[1], ksize[2], C_in)
    with torch.no_grad():
        out = conv.cuda()(SparseConvTensor(features.cuda(), indices.cuda(), spatial, 1))
        torch.cuda.synchronize()
    ref_feat = out.features.detach().cpu().contiguous().numpy().astype(np.float32)
    ref_idx = out.indices.detach().cpu().contiguous().numpy().astype(np.int32)
    print(f"\n  [spconv_311] out_features={list(ref_feat.shape)} "
          f"out_indices={list(ref_idx.shape)}")

    case_dir = DATA_DIR / "spconv_311"
    case_dir.mkdir(parents=True, exist_ok=True)
    features.numpy().astype(np.float32).tofile(case_dir / "in_feat.bin")
    indices.numpy().astype(np.int32).tofile(case_dir / "in_idx.bin")
    weight.numpy().astype(np.float32).tofile(case_dir / "weight.bin")
    ref_feat.tofile(case_dir / "ref_out.bin")
    ref_idx.tofile(case_dir / "ref_out_idx.bin")
    (case_dir / "meta.json").write_text(json.dumps({
        "name": "spconv_311",
        "subm": False,
        "stride": stride,
        "padding": padding,
        "dilation": dilation,
        "bias": False,
        "activation": "None",
        "spatial_shape": spatial,
        "batch_size": 1,
        "num_voxels": N,
        "in_channels": C_in,
        "out_channels": C_out,
        "kernel_size": ksize,
        "weight_layout": "KRSC",
        "weight_shape": list(weight.shape),
        "out_shape": list(ref_feat.shape),
        "out_indices_shape": list(ref_idx.shape),
        "first4": ref_feat.reshape(-1)[:4].tolist(),
    }, indent=2) + "\n", encoding="utf-8")

    op = make_conv_variant("case_sparse_conv3d_311", "SparseConv3d", spatial,
                           ksize, stride, padding, dilation, False, "None")

    class Wrapper(nn.Module):
        def forward(self, features, indices, weight):
            return op(features, indices, weight)

    out_path = MODELS_DIR / "spconv_311.onnx"
    torch.onnx.export(
        Wrapper(), (features, indices, weight), str(out_path), dynamo=False,
        opset_version=17, input_names=["features", "indices", "weight"],
        output_names=["out_features", "out_indices"],
        dynamic_axes={
            "features": {0: "num_voxels"},
            "indices": {0: "num_voxels"},
            "out_features": {0: "num_out_voxels"},
            "out_indices": {0: "num_out_voxels"},
        },
        do_constant_folding=False)
    finalize_onnx(out_path)
    return describe_model(out_path)



def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("PyTorch :", torch.__version__, "CUDA", torch.version.cuda)
    print("spconv  :", spconv.__version__)
    print("onnx    :", onnx.__version__)
    assert torch.cuda.is_available(), "CUDA is required to compute the mini-chain reference"

    summary = {}
    summary["subm"] = export_single_conv_case("subm", "case_subm_conv3d")
    summary["spconv_s2"] = export_single_conv_case("spconv_s2", "case_sparse_conv3d_s2")
    summary["bias_relu"] = export_single_conv_case("bias_relu", "case_subm_conv3d_bias_relu")
    summary["spconv_311"] = export_spconv_311()
    summary["sparse_to_dense"] = export_sparse_to_dense()
    summary["mini_chain"] = export_mini_chain()

    (MODELS_DIR / "models_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll ONNX models exported to: {MODELS_DIR}")
    print(f"Reference data written to:   {DATA_DIR}")


if __name__ == "__main__":
    main()
