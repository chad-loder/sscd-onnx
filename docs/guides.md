# Guides

## Choose a threshold

SSCD turns each image into a vector of 512 numbers. Comparing two vectors gives a cosine similarity,
from 1.0 for identical images down to about 0.0 for unrelated ones, and two images are copies when it reaches the
threshold. Some databases report cosine distance instead, which is 1.0 minus the similarity: a similarity threshold of
0.37 is a distance threshold of 0.63. `SSCD.similarity` computes it, and
`SSCD.is_copy` and `sscd-onnx compare` apply it. There is no universal value:

- The default, 0.37, gave 99% precision on the CD10K benchmark's strong copies against 10,000 distractor photos. It
  was fitted on that one benchmark, so treat it as a starting point.
- Meta's suggested 0.75 targets 90% precision on DISC2021, but catches under 10% of CD10K's strong copies.
- False matches grow with the size of your collection: the more images you compare against, the more unrelated pairs
  land above any threshold.

To calibrate, collect pairs you have labeled as copies and as not copies, at your real collection size, and pick the
lowest threshold whose false-match rate you can accept. If a match triggers action without human review, start nearer
0.5.

## Embed many images

Pass a list to `SSCD.embed` and it runs the model in batches of up to 64 images. CoreML's graph takes exactly 8, so
there a final batch of fewer than 8 is padded with blank images, whose results are discarded. The batch size changes the results only by rounding, less than 1e-6.

`SSCD.embed` decodes one batch, runs it, then decodes the next, so memory stays flat however long the list is: about
80 MB of resized images per batch of 64. It keeps decoding simple, though: the images are decoded one after another on
one CPU core. That is fine for a few images. For a large collection, and above all on a GPU, which runs the model in a
few milliseconds per image, one decoding core becomes the limit. Fast parallel decoding is left to your pipeline. One
way to do it is to decode in a process pool and feed the model a slice at a time:

```python
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sscd_onnx import SSCD, load_image, preprocess


def prepare(path):
    return preprocess(load_image(path))  # [3, 320, 320] float32


if __name__ == "__main__":
    model = SSCD()
    with ProcessPoolExecutor() as pool:
        for i in range(0, len(paths), 512):
            x = np.stack(list(pool.map(prepare, paths[i : i + 512], chunksize=32)))
            vectors = model.embedder.embed(x)  # [n, 512], run in batches of 64
            ...  # store vectors for paths[i : i + 512]
```

`load_image` raises `ImageDecodeError` for a file that is not an image; catch it in `prepare` to skip such files.
`sscd-onnx embed DIR -o out.npz` does all of this for a directory, with `--workers` decode processes, and skips
undecodable files with a warning.

On TensorRT, the dynamic-batch graph is optimized for batches of 8 and accepts up to 64. To use larger batches, create
`Embedder(model_path, "trt-fp32", max_batch=N)` directly.

## Store vectors in pgvector or FAISS

[pgvector](https://github.com/pgvector/pgvector) adds vector search to PostgreSQL;
[FAISS](https://github.com/facebookresearch/faiss) is a vector search library.

Vectors are 512 float32 values of unit length, so the cosine is a plain dot product. To halve memory, store them
as 16-bit floats: 1 KiB per image, about 5 GB per 10 million images. That moves a score by less than 1e-4 in practice,
and on CD10K it changed the top match for none of the 386 queries.

1. Keep vectors unit length. The model's outputs already are; renormalize after any PCA whitening.
2. Convert only when writing to the index: `emb.astype(np.float16)`, or a pgvector `halfvec(512)` column.
3. Search with arithmetic in FP32. pgvector's `halfvec` and FAISS's `SQfp16` scalar quantizer both do this.

```sql
CREATE TABLE images (id bigint PRIMARY KEY, sscd halfvec(512));
CREATE INDEX ON images USING hnsw (sscd halfvec_ip_ops);
-- copies of a query: inner product >= 0.37 (pgvector's <#> returns the negated inner product)
SELECT id, -(sscd <#> $1) AS cosine FROM images WHERE -(sscd <#> $1) >= 0.37 ORDER BY sscd <#> $1 LIMIT 20;
```

Run the model itself in FP32. FP16 inference changes the vectors of low-detail images; see
[the explanation](explanation.md#why-inference-runs-in-fp32-and-storage-can-use-fp16).

## Filter blank and low-detail images

Solid colors, blank or black frames and placeholder graphics carry almost no signal, and SSCD sees them as copies of
each other: 29–35% of pairs of blank frames score above 0.75. This is a property of the model, at any precision.
Filter or tag such images before matching, for example when every color channel's pixel standard deviation is below 2
on the 0–255 scale:

```python
import numpy as np
from sscd_onnx import load_image


def low_detail(path) -> bool:
    return bool((np.asarray(load_image(path), dtype=np.float32).std(axis=(0, 1)) < 2).all())
```

## Run on an NVIDIA GPU

```bash
pip install "sscd-onnx[gpu] @ git+https://github.com/chad-loder/sscd-onnx"
sscd-onnx verify --runtime auto
```

`runtime="auto"` tries TensorRT first, then CUDA. TensorRT is about 1.6 times faster on an A10 (1.8 against 2.9 ms per
image). Both run with TF32 math off, because TF32 changes the vectors of low-detail images:

- CUDA runs with `use_tf32=0`.
- TensorRT has no such option in ONNX Runtime, so it needs `NVIDIA_TF32_OVERRIDE=0` in the environment before CUDA
  initializes. `auto` sets it; an explicit `runtime="trt-fp32"` refuses to start without it. Set it yourself if
  anything else in the process initializes CUDA first.

TensorRT builds an engine on the first batch, which takes a while. If you cache engines, key the cache by GPU model,
driver, TensorRT and ONNX Runtime versions, and the TF32 setting.

## Run offline

On first use the package downloads the model and caches it in `<user cache>/sscd-onnx/models/`. To run without
network access, put `sscd_disc_mixup_fp32.onnx` (and `sscd_disc_mixup_fp32_b8.onnx` for CoreML) in a directory and set
`SSCD_ONNX_MODELS` to it. Files there are used if their SHA-256 matches. To load a graph from any other path, pass
`SSCD(model=path)` or `--model PATH`.

The files are on [Hugging Face](https://huggingface.co/chadloder/sscd-onnx) and in each
[GitHub release](https://github.com/chad-loder/sscd-onnx/releases). To check a downloaded file's build provenance:

```bash
gh attestation verify sscd_disc_mixup_fp32.onnx --repo chad-loder/sscd-onnx
```

## Use your own image pipeline

`SSCD.embed` decodes and preprocesses for you. If you decode images yourself, keep the resize: SSCD's vectors
depend on it.

- Decoding with OpenCV or another library is fine. Convert BGR to RGB.
- Resize by calling `preprocess`, which gives the same pixels on every Pillow version; a plain Pillow
  `resize((320, 320))` differs by one level on Pillow 13 for some portrait images. OpenCV's `cv2.resize` with `INTER_LINEAR` does not antialias, moves
  vectors by up to 0.25 in cosine and loses 1.2–1.9 points of retrieval accuracy on CD10K.
- Apply the EXIF orientation for photos from phones and cameras. `load_image` does; SSCD's original loader does not.

```python
from PIL import Image
from sscd_onnx import Embedder, preprocess

emb = Embedder("sscd_disc_mixup_fp32.onnx", runtime="cpu")
x = preprocess(Image.fromarray(rgb_array))[None]  # [1, 3, 320, 320] float32
vector = emb.embed(x)[0]
```

`Embedder.embed` applies the same input and output checks as `SSCD.embed`. Keep them if you call ONNX Runtime
directly: some runtimes turn a NaN pixel into a normal-looking vector. The exact preprocessing is in the
[reference](reference.md#preprocessing).

## Verify a deployment

```bash
sscd-onnx verify                                   # the published graph on the runtime auto picks
sscd-onnx verify --runtime cuda --report cuda.json
```

`verify` compares this machine's results with Meta's model computed in float64, on 470 public images, and exits
non-zero on any failure. It also checks the model's SHA-256, that the requested runtime is the one actually running,
the TF32 setting, and the input guard. Two deliberately wrong inputs (BGR channel order, missing normalization) must
fail, which shows the check can catch an error. Run it after changing GPU, driver or ONNX Runtime version.

## Reproduce the graphs and results

Everything published can be rebuilt from Meta's weights:

```bash
pip install "sscd-onnx[export] @ git+https://github.com/chad-loder/sscd-onnx"
sscd-onnx export out/                      # rebuilds the graphs and writes out/SHA256SUMS
sscd-onnx reference build --out ref/       # rebuilds the float64 reference
sscd-onnx eval cd10k --draws 1,2,3         # retrieval accuracy on CD10K
```

On Apple silicon, `out/SHA256SUMS` equals the published [`SHA256SUMS`](../SHA256SUMS): the graphs come out byte for
byte, and CI checks that on every change. On other platforms the exported bytes differ, because the exporter folds
weights with platform-specific arithmetic; check such a graph with `sscd-onnx verify`.

The reference data comes from the
[`chadloder/sscd-onnx-data`](https://huggingface.co/datasets/chadloder/sscd-onnx-data) dataset and downloads on first
use. Set `SSCD_ONNX_DATA` to use a local copy.
