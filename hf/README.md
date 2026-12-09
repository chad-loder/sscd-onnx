---
license: mit
library_name: onnx
pipeline_tag: image-feature-extraction
tags:
  - copy-detection
  - image-similarity
  - near-duplicate-detection
  - sscd
  - onnx
base_model: facebookresearch/sscd-copy-detection
---

# SSCD `sscd_disc_mixup` (ONNX)

ONNX exports of Meta's [SSCD](https://github.com/facebookresearch/sscd-copy-detection) image copy-detection model. It
turns each image into a vector of 512 numbers, and two images are copies when their vectors are close.
Architecture: [ResNet-50](https://arxiv.org/abs/1512.03385) with [GeM pooling](https://arxiv.org/abs/1711.02512) and a
512-d L2-normalized output, trained self-supervised on [DISC2021](https://arxiv.org/abs/2106.09672) with
[mixup](https://arxiv.org/abs/1710.09412). Paper: [Pizzi et al., CVPR 2022](https://arxiv.org/abs/2202.10261).
Weights are Meta's, unchanged. Code, exporter and verifier: [sscd-onnx](https://github.com/chad-loder/sscd-onnx).

## Quickstart

```bash
pip install "sscd-onnx[cpu] @ git+https://github.com/chad-loder/sscd-onnx"
sscd-onnx compare original.jpg repost.jpg     # cosine 0.8723: copy (threshold 0.37)
sscd-onnx embed photos/ -o photos.npz          # names + [N, 512] vectors
```

```python
from sscd_onnx import SSCD

model = SSCD()  # downloads + caches this model, picks the runtime
emb = model.embed(["a.jpg", "b.jpg"])  # paths, PIL images, or bytes -> [N, 512] unit vectors
model.similarity(emb[0], emb[1])  # cosine
model.is_copy(emb[0], emb[1], threshold=0.37)
```

Inference needs only the ONNX model; the package handles preprocessing, the runtime choice and the guards below.

## Files

| file | batch | use |
|---|---|---|
| `sscd_disc_mixup_fp32.onnx` | dynamic | CPU, CUDA, TensorRT |
| `sscd_disc_mixup_fp32_b8.onnx` | 8 | CoreML execution provider |
| `experimental/sscd_disc_mixup_fp16_b8.onnx` | 8 | does not match Meta's model on low-detail images; not recommended |

`SHA256SUMS` lists the file hashes; `sscd-onnx export` reproduces them from Meta's weights on Apple silicon. Input `image`
[N, 3, 320, 320] float32; output `embedding` [N, 512]. Opset 17.

## Where the model comes from

This repo is the primary source. Each GitHub Release of
[`chad-loder/sscd-onnx`](https://github.com/chad-loder/sscd-onnx/releases) carries the same FP32 files byte for byte,
built by CI from Meta's weights, checked against `SHA256SUMS` and attested. The package tries this repo first, then the
release for its version, and accepts a file from either only if its SHA-256 matches. Verify a file's provenance with
`gh attestation verify sscd_disc_mixup_fp32.onnx --repo chad-loder/sscd-onnx`. For offline use, point
`SSCD_ONNX_MODELS` at a directory holding the files.

## Intended use and limitations

Near-duplicate and copy detection: finding edited, cropped, recompressed or overlaid copies of an image. Compare
vectors by cosine similarity (dot product).

Out of scope: identity or face matching, text-heavy images, telling apart different photos of the same landmark or
scene, and copies of a small region of a larger image. Blank frames, solid colors and other low-detail images match
each other; filter them before matching.

Guides for thresholds, vector databases and GPU deployment:
[sscd-onnx documentation](https://github.com/chad-loder/sscd-onnx#documentation).

## Preprocessing (required)

1. Decode with Pillow, apply EXIF orientation, take the first frame, convert to RGB.
2. Resize to 320 × 320 with Pillow bilinear (antialiased), ignoring aspect ratio: width first, then height.
3. Scale to [0, 1]; normalize with mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225). NCHW float32.

OpenCV `cv2.resize(..., INTER_LINEAR)` is not equivalent: it moves vectors by up to 0.25 cosine and costs
1.2–1.9 mAP points. `sscd_onnx.preprocess` implements the contract exactly.

## Guards

- Reject inputs containing NaN or infinity before inference. CoreML and TensorRT FP16 return normal-looking unit
  vectors for such inputs.
- Accept an output only if it is finite with |‖e‖ − 1| ≤ 1e-5 (FP32).

## Precision and runtimes

Use FP32. On 470 public images
([`chadloder/sscd-onnx-data`](https://huggingface.co/datasets/chadloder/sscd-onnx-data)), the FP32 graphs on CPU,
CoreML, CUDA and TensorRT all stay within 4e-5 per element of Meta's model computed in float64. That is closer than
Meta's own model in PyTorch FP32 (2.1e-5 off). FP16 inference falls to cosine 0.965–0.976 on low-detail images (solid colors,
blank frames, placeholders) on every runtime.

- CoreML: `{"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}` with the `_b8` graph. Default options (NeuralNetwork)
  drift to cosine 0.9745 on low-detail images.
- CUDA: `{"use_tf32": "0"}`.
- TensorRT: FP32 layers run as TF32 unless the process sets `NVIDIA_TF32_OVERRIDE=0` before CUDA initializes.

## Thresholds

There is no universal threshold. Upstream's 0.75 targets 90% precision on DISC2021 and catches under 10% of CD10K
strong copies. About 0.37 gave 99% precision on CD10K strong copies against 10,000 distractors, fitted in-sample.
False positives grow with database size: calibrate on labeled pairs from your own data. Low-detail images (solid colors,
blank frames) score high against each other at any precision; filter them first.

## Evaluation

CD10K strong-subset mAP (Copydays + 30,000 YFCC100M distractors from the public multimedia-commons mirror, not Meta's
set; PCA codecs fitted on 20,000 whitening images):

| system | Flat | PCA512 | PCAW512 |
|---|---|---|---|
| Meta TorchScript reference | 85.94 | 86.03 | 84.49 |
| FP32, CoreML / CUDA / TensorRT | 85.94 | 86.03 | 84.49 |
| FP16, CUDA / TensorRT | 85.94 | 85.71 | 84.45 |

Measured with ONNX Runtime 1.24.4 (CoreML, Apple M2) and ONNX Runtime 1.31.0 with TensorRT 10.16.1 (NVIDIA A10,
driver 620.70.10).
Details: [EVALUATION.md](https://github.com/chad-loder/sscd-onnx/blob/main/docs/EVALUATION.md).

## Changes from upstream

- GeM pooling divides each channel by its spatial max before cubing and multiplies back, so it cannot overflow FP16.
- The L2 normalization divides by max |e| before squaring; an all-zero vector comes out as zeros, which the output guard
  rejects.
- Ops the CoreML execution provider declines (Flatten, Gather, Expand, Neg, ReduceL2, Abs) are rewritten.

## License and citation

MIT. Copyright (c) Meta Platforms, Inc. and affiliates for the SSCD weights and code; the maintainers confirm the
weights are MIT in [issue #12](https://github.com/facebookresearch/sscd-copy-detection/issues/12).

```bibtex
@article{pizzi2022self,
  title={A Self-Supervised Descriptor for Image Copy Detection},
  author={Pizzi, Ed and Roy, Sreya Dutta and Ravindra, Sugosh Nagavara and Goyal, Priya and Douze, Matthijs},
  journal={Proc. CVPR},
  year={2022}
}
```
