# Changelog

## v0.1.0 (unreleased)

- FP32 ONNX graphs of `sscd_disc_mixup`: dynamic batch and fixed batch 8, with license, source and preprocessing
  metadata; FP16 graph under `experimental/`.
- `preprocess` / `load_image` / `reference_loader`: the one preprocessing contract.
- `Embedder`: provider presets, fallback detection, input and output guards.
- `SSCD`: the high-level API (`embed` on paths, bytes or PIL images, `similarity`, `is_copy`); the model downloads on
  first use and `runtime="auto"` picks CoreML, TensorRT FP32, CUDA or CPU.
- CLI: `embed`, `compare` (exit 0 copy, 1 not), `verify`; advanced `reference fetch|build|path`, `export`,
  `eval cd10k`. Every command has examples in `--help`, `--quiet`, and an install hint when an extra is missing.
- Parity reference: Meta's original arithmetic in float64 (`sscd-onnx reference build`, reproducible to within 1e-12). FP32 bound max
  |Δ| ≤ 4e-5, twice the worst correct FP32 runtime (PyTorch CPU 2.1e-5, CoreML 2.0e-5, ONNX Runtime CPU 7.4e-6).
- Verification and evaluation data live in the Hugging Face dataset repo `chadloder/sscd-onnx-data` and download on first use with
  pyhaul, checked against their size and SHA-256; the wheel carries only their manifest. Inference needs only the ONNX model.
