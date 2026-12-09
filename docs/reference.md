# Reference

## Commands

Every command takes `--runtime`, `--model PATH` (a local graph instead of the published one) and `-q/--quiet`, and
`--help` lists the rest with examples. Results go to stdout and progress to stderr.

| command | does |
|---|---|
| `sscd-onnx embed IMAGE_OR_DIR... [-o out.npz]` | writes `names`, `embeddings` (float32 [N, 512]), `model_sha256` and `runtime` to a `.npz`; skips undecodable files with a warning. `--no-exif` ignores EXIF orientation; `--workers N` sets the decode processes |
| `sscd-onnx compare A B [--threshold T]` | prints the cosine and a verdict; exits 0 for a copy, 1 for not a copy, 2 on error |
| `sscd-onnx verify [--report FILE]` | checks this machine's runtime against Meta's model computed in float64; see [verify a deployment](guides.md#verify-a-deployment) |
| `sscd-onnx reference fetch \| path \| build` | downloads, locates or rebuilds the float64 reference data |
| `sscd-onnx export OUT` | rebuilds the graphs from Meta's weights (needs the `export` extra) |
| `sscd-onnx eval cd10k [--draws 1,2,3]` | measures retrieval accuracy on CD10K; downloads and caches about 30,000 images |

## Python API

```python
from sscd_onnx import SSCD, Embedder, load_image, preprocess
```

`SSCD(runtime="auto", model=None, *, threshold=0.37, log=...)` loads the model, downloading it on first use. `log` is a
callable that receives progress messages; by default there are none.

- `embed(images)` takes a path, bytes, a file object or a PIL image, or a list of them, and returns float32 [N, 512]
  unit vectors; an empty list returns [0, 512]. It applies EXIF orientation and decodes and runs one batch at a time.
  Raises `ImageDecodeError` for an input that is not an image. See
  [embed many images](guides.md#embed-many-images).
- `embedder` is the underlying `Embedder`.
- `similarity(a, b)` returns the cosine: a float for two vectors, an [N, M] matrix for two stacks.
- `is_copy(a, b, threshold=None)` is `similarity(a, b) >= threshold` for two single vectors, using the instance's
  threshold by default. It raises `ValueError` for stacks; compare those with `similarity`.
- `runtime`, `model_path` and `model_sha256()` report what is running.

`Embedder(model, runtime="cpu", *, max_batch=64)` runs preprocessed float32 tensors of shape [N, 3, 320, 320].
`embed(x)` returns [N, 512] with the same checks as `SSCD.embed`. It runs the model on `max_batch` images at a time
(always 8 for the fixed-batch graph, padding a final batch of fewer than 8); on TensorRT, `max_batch` is also the largest batch the
engine accepts. `session` is the ONNX
Runtime session.

`load_image(source, *, exif=True, max_pixels=50_000_000)` decodes to an RGB PIL image. `preprocess(image)` returns the
[3, 320, 320] float32 model input. `reference_loader(source)` decodes as SSCD's original code does, without EXIF
orientation.

Errors:

| exception | raised when |
|---|---|
| `ImageDecodeError` | an input cannot be decoded, or has more than `max_pixels` pixels |
| `GuardError` | an input contains NaN or infinite values or has the wrong shape, or an output is not finite and unit length |
| `RuntimeMismatchError` | ONNX Runtime would run on a different provider than requested, or the environment would change the arithmetic (TensorRT without `NVIDIA_TF32_OVERRIDE=0`) |

## Runtimes

| runtime | runs on | settings |
|---|---|---|
| `auto` | the first that works of `coreml` (macOS), `trt-fp32`, `cuda`, `cpu` | never picks FP16 |
| `cpu` | CPU | |
| `coreml` | Apple CoreML | MLProgram format, all compute units, the fixed-batch `_b8` graph |
| `cuda` | NVIDIA CUDA | TF32 off (`use_tf32=0`) |
| `trt-fp32` | NVIDIA TensorRT, CUDA for unsupported layers | FP16 off; needs `NVIDIA_TF32_OVERRIDE=0`, which `auto` sets |
| `trt-fp16` | NVIDIA TensorRT in FP16 | experimental: vectors of low-detail images differ from Meta's model |

`sscd_onnx.runtime.providers(runtime, dynamic=True, max_batch=N)` returns the ONNX Runtime provider settings, including
the TensorRT optimization profile for the dynamic-batch graph.

## Environment variables

| variable | effect |
|---|---|
| `SSCD_ONNX_MODELS` | model directory, instead of `<user cache>/sscd-onnx/models/<revision>`; files there with the right SHA-256 are used without downloading |
| `SSCD_ONNX_MODEL_SOURCE` | `hf` or `github`: download from only Hugging Face or only the GitHub release (default: Hugging Face, then GitHub) |
| `SSCD_ONNX_DATA` | reference data directory, instead of `<user cache>/sscd-onnx/data/<revision>` |
| `NVIDIA_TF32_OVERRIDE` | must be `0` for `trt-fp32`; `auto` sets it when unset and TensorRT is installed |

`NVIDIA_TF32_OVERRIDE=0` applies to the whole process: it also turns TF32 off for anything else that uses CUDA there,
such as a PyTorch model, which can slow that code down. To leave other code alone, pass `runtime="cuda"`, whose TF32
setting covers only this model's session.

## Model files

| file | batch | use |
|---|---|---|
| `sscd_disc_mixup_fp32.onnx` | any | CPU, CUDA, TensorRT |
| `sscd_disc_mixup_fp32_b8.onnx` | 8 | CoreML, which cannot run the dynamic-batch graph in one piece |
| `experimental/sscd_disc_mixup_fp16_b8.onnx` | 8 | FP16; not recommended |

Input `image`: float32 [N, 3, 320, 320]. Output `embedding`: float32 [N, 512], unit length. Hashes are in
[`SHA256SUMS`](../SHA256SUMS).

## Preprocessing

1. Decode with Pillow, apply the EXIF orientation, take the first frame, convert to RGB. Transparency is dropped, not
   blended onto a background, so the colors stored under transparent pixels count. 16-bit samples keep their high
   byte.
2. Resize to 320 × 320 with Pillow's bilinear filter (antialiased), ignoring the aspect ratio: the width first, then
   the height.
3. Scale to [0, 1], subtract the mean (0.485, 0.456, 0.406) and divide by the standard deviation (0.229, 0.224, 0.225).
   Layout RGB, channels first, float32.

This matches torchvision's `Resize([320, 320])`, `ToTensor` and `Normalize`, which SSCD was evaluated with, bit for
bit on Pillow before 13.

### Pillow versions and builds

The model is sensitive to the last bit of its input on low-detail images (solid colors, blank frames): a resized pixel
that differs by one level out of 255 can move such an image's vector by up to 0.015, far outside the parity bound,
while ordinary photos barely change. In that test no copy decision changed at thresholds from 0.30 to 0.45, but a
parity check against Meta's model fails. Pillow builds differ at that level:

- **Pillow 13** resizes the height first for some portrait images, where earlier versions resize the width first.
  `preprocess` fixes the order, so it gives the same pixels on Pillow 12 and 13; the parity results use both.
- **Pillow-SIMD** rounds its resize coefficients to 15 bits where Pillow keeps 22, so its resized pixels can differ by
  one level. It is not tested here.
- **JPEG decoding** depends on the libjpeg build that Pillow links. The Pillow wheels from PyPI bundle libjpeg-turbo
  and are what the parity results use.

If your results must match Meta's model to the parity bound, use a Pillow wheel from PyPI and run
`sscd-onnx verify --runtime cpu` in your environment.
