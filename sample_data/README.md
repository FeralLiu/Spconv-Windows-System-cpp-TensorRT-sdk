# sample_data/

Deterministic FP32 test fixtures exported by `python/export_test_data.py`
(`torch.manual_seed(42)`; per-case seeds 42 / 43 / 44). They let users run the
C++ tests **without** installing PyTorch or spconv.

## Cases

| Folder | Operator | Config | Output shape |
| :--- | :--- | :--- | :--- |
| `subm/` | `SubMConv3d` | C_in=4, C_out=8, k=3, s=1, p=1, bias=False | `[64, 8]` |
| `spconv_s2/` | `SparseConv3d` | C_in=4, C_out=8, k=3, s=2, p=1, bias=False | `[92, 8]` |
| `bias_relu/` | `SubMConv3d` | C_in=4, C_out=8, k=3, s=1, p=1, bias=True, ReLU | `[64, 8]` |

Shared setup: spatial shape `[10, 10, 10]`, batch size 1, 64 unique input
voxels, Native algorithm (`ConvAlgo.Native`, `algo = 0`), KRSC weight layout
`[C_out, K, K, K, C_in]`, `SPCONV_ALLOW_TF32 = False`.

## File format

All files are raw little-endian C-contiguous binary (no header):

| File | Type | Shape |
| :--- | :--- | :--- |
| `in_feat.bin` | float32 | `[N, C_in]` |
| `in_idx.bin` | int32 | `[N, 4]` — `(batch, z, y, x)` |
| `weight.bin` | float32 | `[C_out, K, K, K, C_in]` (KRSC) |
| `bias.bin` | float32 | `[C_out]` (only `bias_relu/`) |
| `ref_out.bin` | float32 | `[N_out, C_out]` PyTorch + spconv reference |
| `ref_out_idx.bin` | int32 | `[N_out, 4]` reference output coordinates |
| `meta.json` | JSON | parameters, shapes, first 4 output values |

`manifest.json` summarizes all three cases and the reference environment.

## Regenerating

```cmd
conda run -n spconv_test python python\export_test_data.py
```

Requires a CUDA-enabled PyTorch + spconv 2.3.8 environment (`spconv_test` in
the reference setup).
