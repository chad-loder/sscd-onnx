# Evaluation

SSCD turns each image into a vector of 512 numbers and finds copies by comparing vectors. Two questions decide
whether these graphs can stand in for Meta's model: do they produce the same vectors on your hardware, and does
search quality stay the same? Both are measured on public data, and every number below can be
rerun with the commands at the end.

## Vectors match Meta's model

The reference is Meta's `sscd_disc_mixup`, with its original arithmetic, computed in float64. `sscd-onnx reference
build` rebuilds it from Meta's weights to within 1e-12 on any machine. Float64 shows each runtime's own rounding error: Meta's model run
in PyTorch FP32 is itself 2.1e-5 away from it. A runtime passes if no vector element differs from the reference by
more than 4e-5, twice that.

The parity set is 470 public images: 300 random photos and 170 images with almost no detail, such as solid colors,
blank or black frames and placeholder graphics. The network amplifies rounding error far more on low-detail images
than on photos, so they are where reduced precision shows up first.

| runtime | hardware | result | largest error | ms per image |
|---|---|---|---|---|
| `cpu` | Apple M2 | pass | 7.4e-6 | 35 |
| `coreml` | Apple M2 | pass | 2.0e-5 | 7.1 |
| `cuda` | NVIDIA A10 | pass | 7.0e-6 | 2.9 |
| `trt-fp32` | NVIDIA A10 | pass | 7.6e-6 | 1.8 |
| Meta's model, PyTorch FP32 on CPU, for comparison | | | 2.1e-5 | |

On every passing runtime, no pair of parity images changes its copy or not-copy verdict at thresholds between 0.30
and 0.45. The dynamic-batch and fixed-batch graphs give the same results. Versions: ONNX Runtime 1.24.4 on macOS 26;
ONNX Runtime 1.31.0, TensorRT 10.16.1 and driver 620.70.10 on the A10.

The following configurations compute in reduced precision. On photos the difference is negligible, but on low-detail
images their vectors no longer match Meta's model, so the package does not use them:

| configuration | cosine to the reference on low-detail images | what the package does instead |
|---|---|---|
| FP16 inference, any runtime | 0.965–0.976 | runs FP32; the FP16 graph is in `experimental/` and `auto` never picks it |
| TensorRT with its default TF32 math | about 0.99 | `auto` sets `NVIDIA_TF32_OVERRIDE=0`; an explicit `trt-fp32` refuses to start without it |
| CoreML with its default NeuralNetwork format | 0.9745 | uses the MLProgram format |

CoreML also splits the dynamic-batch graph and runs part of it on the CPU, so `coreml` uses the fixed-batch `_b8`
graph.

## Search quality matches

CD10K follows SSCD's `copydays_eval.py`: the 157 [Copydays](https://thoth.inrialpes.fr/~jegou/data.php.html) originals and their 229 strong copies are searched among the
originals plus 30,000 distractor photos. Strong-copy mAP:

| vectors | cosine | PCA-whitened |
|---|---|---|
| Meta's model in PyTorch | 85.94 | 84.49 |
| FP32 graph on CoreML, CUDA and TensorRT | 85.94 | 84.49 |
| FP16 graph on CUDA and TensorRT (experimental) | 85.94 | 84.45 |

These runs used an earlier build of the fixed-batch graph with the same arithmetic and the same parity results. FP16
barely moves retrieval; it stays experimental because of the vector errors above, which matter when a decision
rests on one score.

The distractors are a seeded sample of the public [YFCC100M](https://arxiv.org/abs/1503.01817)
[mirror](https://registry.opendata.aws/multimedia-commons/), not Meta's set, so the absolute numbers differ from
the paper's. With Meta's model and 10,000 distractors this setup gives 87.3 ± 0.6 (PCA-whitened), against 87.4 in the
paper. Compare systems only on the same images.

## Known limits

- SSCD itself, at any precision, sees low-detail images as copies of each other: 29–35% of pairs of blank frames score
  above 0.75. Filter them before matching.
- Out of scope for SSCD: identity or face matching, text-heavy images, telling landmarks apart, copies of a small
  region.

## Reproduce

```bash
sscd-onnx verify --runtime cuda --report cuda.json   # parity on this machine and runtime
just export                                          # rebuild the graphs and compare them with SHA256SUMS
just reference                                       # rebuild the float64 reference from Meta's weights
sscd-onnx eval cd10k --draws 1,2,3                   # CD10K with all three distractor draws
```
