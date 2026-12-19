#!/usr/bin/env python
"""Export deterministic FP32 test data for the bare spconv.dll C++ verification tests.

Run inside the conda environment that has PyTorch + spconv installed:

    conda run -n spconv_test python python/export_test_data.py

For each of the three cases, the following binary files are written to
``sample_data/<case>/``:

    in_feat.bin     float32  [N, C_in]                 input features
    in_idx.bin      int32    [N, 4]                    (batch, z, y, x)
    weight.bin      float32  [C_out, K, K, K, C_in]    spconv KRSC layout
    bias.bin        float32  [C_out]                   only for bias_relu
    ref_out.bin     float32  [N_out, C_out]            PyTorch reference output
    ref_out_idx.bin int32    [N_out, 4]                PyTorch output coordinates

All arrays are raw little-endian C-contiguous binary (`.npy` header stripped).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import spconv
import spconv.constants as spconv_constants
from cumm import tensorview as tv
from spconv.core import ConvAlgo
from spconv.pytorch import SparseConv3d, SparseConvTensor
from spconv.pytorch.conv import SparseConvolution

# ----------------------------------------------------------------------------
# Global test configuration (kept deliberately small so sample_data stays tiny)
# ----------------------------------------------------------------------------
SEED = 42
SPATIAL_SHAPE = [10, 10, 10]
BATCH_SIZE = 1
NUM_VOXELS = 64
C_IN = 4
C_OUT = 8
KSIZE = 3

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "sample_data"


def make_indices(seed: int, num_voxels: int = NUM_VOXELS) -> torch.Tensor:
    """Generate `num_voxels` unique coordinates in SPATIAL_SHAPE as int32 [N, 4]."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    volume = int(np.prod(SPATIAL_SHAPE))
    assert num_voxels <= volume
    linear = torch.randperm(volume, generator=generator)[:num_voxels]
    z = (linear // (SPATIAL_SHAPE[1] * SPATIAL_SHAPE[2])).to(torch.int32)
    y = ((linear // SPATIAL_SHAPE[2]) % SPATIAL_SHAPE[1]).to(torch.int32)
    x = (linear % SPATIAL_SHAPE[2]).to(torch.int32)
    batch = torch.zeros(num_voxels, dtype=torch.int32)
    return torch.stack([batch, z, y, x], dim=1).contiguous()


def make_features(seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(NUM_VOXELS, C_IN, generator=generator, dtype=torch.float32)


def build_conv(seed: int, *, subm: bool, stride: int, padding: int,
               bias: bool, act_type: tv.gemm.Activation) -> SparseConvolution:
    """Build a Native-algo spconv module on CPU, seeded deterministically."""
    torch.manual_seed(seed)
    if subm:
        conv = SparseConvolution(
            ndim=3,
            in_channels=C_IN,
            out_channels=C_OUT,
            kernel_size=KSIZE,
            stride=stride,
            padding=padding,
            dilation=1,
            groups=1,
            bias=bias,
            subm=True,
            algo=ConvAlgo.Native,
            act_type=act_type,
        )
    else:
        conv = SparseConv3d(
            C_IN,
            C_OUT,
            KSIZE,
            stride=stride,
            padding=padding,
            bias=bias,
            algo=ConvAlgo.Native,
        )
    conv.eval()
    return conv


def export_case(name: str, seed: int, *, subm: bool, stride: int, padding: int,
                bias: bool, act_type: tv.gemm.Activation) -> dict:
    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)

    conv = build_conv(seed, subm=subm, stride=stride, padding=padding,
                      bias=bias, act_type=act_type)
    indices = make_indices(seed + 1000)
    features = make_features(seed + 2000)

    # Sanity check the KRSC weight layout expected by the C++ Native path.
    weight_krsc = conv.weight.detach().cpu().contiguous()
    expected_weight_shape = (C_OUT, KSIZE, KSIZE, KSIZE, C_IN)
    assert tuple(weight_krsc.shape) == expected_weight_shape, (
        f"unexpected weight shape {tuple(weight_krsc.shape)}, "
        f"expected {expected_weight_shape}")

    conv_cuda = conv.cuda()
    features_cuda = features.cuda()
    indices_cuda = indices.cuda()

    with torch.no_grad():
        x = SparseConvTensor(features_cuda, indices_cuda, SPATIAL_SHAPE,
                             BATCH_SIZE)
        out = conv_cuda(x)
        torch.cuda.synchronize()

    out_feat = out.features.detach().cpu().contiguous().float().numpy()
    out_idx = out.indices.detach().cpu().contiguous().to(torch.int32).numpy()
    assert out_feat.dtype == np.float32 and out_idx.dtype == np.int32

    in_feat_np = features.numpy().astype(np.float32, copy=False)
    in_idx_np = indices.numpy().astype(np.int32, copy=False)
    weight_np = weight_krsc.numpy().astype(np.float32, copy=False)

    in_feat_np.tofile(out_dir / "in_feat.bin")
    in_idx_np.tofile(out_dir / "in_idx.bin")
    weight_np.tofile(out_dir / "weight.bin")
    out_feat.tofile(out_dir / "ref_out.bin")
    out_idx.tofile(out_dir / "ref_out_idx.bin")

    bias_np = None
    if bias:
        bias_np = conv.bias.detach().cpu().contiguous().numpy().astype(
            np.float32, copy=False)
        bias_np.tofile(out_dir / "bias.bin")

    first4 = out_feat.reshape(-1)[:4].tolist()
    meta = {
        "name": name,
        "seed": seed,
        "subm": subm,
        "stride": stride,
        "padding": padding,
        "bias": bias,
        "activation": str(act_type),
        "spatial_shape": SPATIAL_SHAPE,
        "batch_size": BATCH_SIZE,
        "num_voxels": NUM_VOXELS,
        "in_channels": C_IN,
        "out_channels": C_OUT,
        "kernel_size": KSIZE,
        "weight_layout": "KRSC",
        "weight_shape": list(weight_np.shape),
        "out_shape": list(out_feat.shape),
        "out_indices_shape": list(out_idx.shape),
        "first4": first4,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== case: {name} ===")
    print(f"  subm={subm} stride={stride} padding={padding} bias={bias} "
          f"act={act_type}")
    print(f"  weight shape (KRSC): {list(weight_np.shape)}")
    print(f"  output shape:        {list(out_feat.shape)}")
    print(f"  output indices shape:{list(out_idx.shape)}")
    print(f"  first 4 elements:    {first4}")
    return meta


def main() -> None:
    print("PyTorch :", torch.__version__, "(CUDA", torch.version.cuda + ")")
    print("spconv  :", spconv.__version__)
    print("device  :", torch.cuda.get_device_name(0)
          if torch.cuda.is_available() else "CUDA NOT AVAILABLE")
    print("SPCONV_ALLOW_TF32 =", spconv_constants.SPCONV_ALLOW_TF32)
    assert torch.cuda.is_available(), "CUDA is required to export test data"

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "spconv": spconv.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "seed": SEED,
        "cases": {},
    }

    manifest["cases"]["subm"] = export_case(
        "subm", seed=SEED,
        subm=True, stride=1, padding=1, bias=False,
        act_type=tv.gemm.Activation.None_)

    manifest["cases"]["spconv_s2"] = export_case(
        "spconv_s2", seed=SEED + 1,
        subm=False, stride=2, padding=1, bias=False,
        act_type=tv.gemm.Activation.None_)

    manifest["cases"]["bias_relu"] = export_case(
        "bias_relu", seed=SEED + 2,
        subm=True, stride=1, padding=1, bias=True,
        act_type=tv.gemm.Activation.ReLU)

    (OUT_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nAll test data exported to: {OUT_ROOT}")


if __name__ == "__main__":
    main()
