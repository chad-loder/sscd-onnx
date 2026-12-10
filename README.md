# sscd-onnx

[![CI](https://github.com/chad-loder/sscd-onnx/actions/workflows/ci.yml/badge.svg?event=push)](https://github.com/chad-loder/sscd-onnx/actions/workflows/ci.yml)
[![Model](https://img.shields.io/badge/model-Hugging%20Face-yellow.svg)](https://huggingface.co/chadloder/sscd-onnx)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/chad-loder/sscd-onnx/blob/main/LICENSE)

Detect duplicate images: crops, rescales, recompressions, filters, mirrored and edited reposts.

**Try it in your browser:** [chad-loder.github.io/sscd-onnx-web](https://chad-loder.github.io/sscd-onnx-web/) compares
two images side by side with the same model, through
[`sscd-onnx-web`](https://github.com/chad-loder/sscd-onnx-web). Images never leave the device.

Meta built [SSCD](https://arxiv.org/abs/2202.10261) ([code](https://github.com/facebookresearch/sscd-copy-detection))
to catch the copies that perceptual hashes such as [pHash](https://www.phash.org/) and
[PDQ](https://github.com/facebook/ThreatExchange/tree/main/pdq) miss. It turns each image into a vector, a list of 512
numbers, and two images are copies when their vectors are close. Meta released it for PyTorch only.

`sscd-onnx` is the [ONNX](https://onnx.ai/) port of Meta's model, built to reference quality. It carries Meta's weights
unchanged and runs wherever [ONNX Runtime](https://onnxruntime.ai/) does: the CPU, Apple CoreML, NVIDIA CUDA and
TensorRT, and web browsers through [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) on WebGPU or
WebAssembly. It is tested against Meta's model computed at double precision, and on the CPU,
CoreML, CUDA and TensorRT its results are as close to it as Meta's own PyTorch code
([evaluation](https://github.com/chad-loder/sscd-onnx/blob/main/docs/EVALUATION.md)).

```bash
pip install "sscd-onnx[cpu] @ git+https://github.com/chad-loder/sscd-onnx"    # CPU, and CoreML on macOS
pip install "sscd-onnx[gpu] @ git+https://github.com/chad-loder/sscd-onnx"    # NVIDIA CUDA and TensorRT

# or run it once with uv, without installing
uvx --from "sscd-onnx[cpu] @ git+https://github.com/chad-loder/sscd-onnx" sscd-onnx compare original.jpg repost.jpg
```

It installs from this repository; it is not on PyPI yet.

```bash
sscd-onnx compare original.jpg repost.jpg     # cosine 0.8723: copy (threshold 0.37)
sscd-onnx embed photos/ -o photos.npz          # names + [N, 512] vectors
```

```python
from sscd_onnx import SSCD

model = SSCD()  # downloads and caches the model, picks the fastest accurate runtime
emb = model.embed(["a.jpg", "b.jpg"])  # a list runs in batches -> [N, 512] unit vectors
model.similarity(emb[0], emb[1])  # cosine
model.is_copy(emb[0], emb[1])  # cosine >= 0.37
```

## Is SSCD right for your images?

SSCD is a neural network trained to tell whether two images are copies of each other. Compared with perceptual hashes
such as pHash and PDQ:

| | perceptual hashes | SSCD |
|---|---|---|
| recompression, resizing, color changes | match | match |
| mirroring, rotation, crops, borders | mostly fail | match 98–100% |
| captions and meme text added to an image | fail | usually match |
| heavy overlays covering much of the image, screenshots | fail | partly |
| compute | 5–30 ms per image on one CPU core | about 3 ms per image on a GPU |

SSCD was trained on images with text pasted over them, so a meme still matches its source photo, and two memes made
from the same photo with different captions match each other.

It is not a semantic model like [CLIP](https://arxiv.org/abs/2103.00020): it finds copies of an image, not other images of the same subject. It is not
built for different photos of the same scene or product (they can score as copies anyway), finding a small piece of
one image inside another, images that are mostly text, or face and identity matching. Blank frames and solid colors
look alike to it and match each other, so filter them out. Details:
[ways to find duplicate images](https://github.com/chad-loder/sscd-onnx/blob/main/docs/explanation.md#ways-to-find-duplicate-images),
from exact hashes to SSCD.

## Finding copies in a collection

Comparing two vectors gives a cosine similarity, from 1.0 for identical images down to about 0.0 for unrelated ones.
Higher means more alike. (Some databases report cosine distance instead, which is 1.0 minus the similarity.) Where to draw the line depends on what "copy" means for your application:

| application | starting threshold |
|---|---|
| group reposts, crops and memes of an image for a person to review | about 0.37, the package default |
| act on a match automatically, where a false match is costly | 0.5 or higher |
| match only near-identical copies, such as re-saves and resizes | 0.75 or higher |

These are starting points. Check them against pairs from your own images:
[choose a threshold](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#choose-a-threshold).

To find copies among many images, compute each image's vector once and store it in a vector database or index,
such as PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), or
[FAISS](https://github.com/facebookresearch/faiss). Checking a new image is then a nearest-neighbor query that returns the
stored images scoring above your threshold, without comparing against every image one by one.

The model computes each vector as 512 32-bit floats (2 KiB). You can store them as 16-bit floats instead, at 1 KiB per
image, without changing which images match. A 16-bit float keeps about three significant digits, so rounding moves
each of the 512 numbers by at most 0.05% of its value. The similarity score adds up 512 products of those numbers, and
their rounding errors, as likely up as down, mostly cancel: in practice a score moves by less than 0.0001. Copies and
unrelated images differ by tenths, so a shift that small only matters for a pair already within 0.0001 of your
threshold. On the CD10K benchmark, the best match stayed the same for all 386 queries.

Only the storage can be 16-bit. The model has to run at 32 bits, because inside the network rounding errors are
amplified layer after layer; round its output once, when you store it:
[store vectors in pgvector or FAISS](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#store-vectors-in-pgvector-or-faiss).

## Documentation

- **[Guides](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md):**
  [choose a threshold](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#choose-a-threshold),
  [embed many images](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#embed-many-images),
  [store vectors in pgvector or FAISS](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#store-vectors-in-pgvector-or-faiss),
  [filter blank and low-detail images](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#filter-blank-and-low-detail-images),
  [run on an NVIDIA GPU](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#run-on-an-nvidia-gpu),
  [run offline](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#run-offline),
  [use your own image pipeline](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#use-your-own-image-pipeline),
  [verify a deployment](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#verify-a-deployment),
  [reproduce the graphs and results](https://github.com/chad-loder/sscd-onnx/blob/main/docs/guides.md#reproduce-the-graphs-and-results).
- **[Reference](https://github.com/chad-loder/sscd-onnx/blob/main/docs/reference.md):** commands, Python API, runtimes,
  environment variables, model files, preprocessing.
- **[Explanation](https://github.com/chad-loder/sscd-onnx/blob/main/docs/explanation.md):** ways to find duplicate
  images, from exact hashes to SSCD, why inference runs in FP32 while storage can use FP16, how the graphs differ from Meta's.
- **[Evaluation](https://github.com/chad-loder/sscd-onnx/blob/main/docs/EVALUATION.md):** parity with Meta's model on
  each runtime, and search quality on CD10K.
- **In the browser:** [sscd-onnx-web](https://github.com/chad-loder/sscd-onnx-web) computes the same vectors on WebGPU
  or WebAssembly.

## Citation

SSCD is the work of Meta AI. If you use it, cite the paper:

```bibtex
@article{pizzi2022self,
  title={A Self-Supervised Descriptor for Image Copy Detection},
  author={Pizzi, Ed and Roy, Sreya Dutta and Ravindra, Sugosh Nagavara and Goyal, Priya and Douze, Matthijs},
  journal={Proc. CVPR},
  year={2022}
}
```

## Development and license

See [CONTRIBUTING.md](https://github.com/chad-loder/sscd-onnx/blob/main/CONTRIBUTING.md). MIT for this package; the
SSCD code and weights are MIT, Copyright (c) Meta Platforms, Inc. and affiliates. See
[LICENSE](https://github.com/chad-loder/sscd-onnx/blob/main/LICENSE) and
[NOTICE](https://github.com/chad-loder/sscd-onnx/blob/main/NOTICE).
