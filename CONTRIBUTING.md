# Contributing

## Setup

```bash
just setup                   # every dependency group, signed commits, git hooks
just test
just lint                    # pyright and mypy need torch: uv sync --all-groups --extra export
just lint-ci                 # workflow, Renovate and config checks, as the pre-push hooks run them
```

Commits are signed and their messages follow Conventional Commits on one line; the hooks check both.

## Dependencies

- `uv.lock` ignores PyPI uploads newer than 72 hours (`exclude-newer` in `pyproject.toml`). Renovate waits 7 days
  before proposing an update, and 14 days for anything on the build and publish path.
- GitHub Actions are pinned by commit SHA. The build backend is hash-locked in `.github/build-constraints.txt`;
  regenerate it with `just lock-build`.
- CI runs `uv audit` and zizmor on every change and fails on any finding. The two accepted torch advisories are
  listed, with the reason, in the scan gate in `.github/workflows/ci.yml`.

## Rules

- A change to `model.py` or `export.py` changes the graphs. Run `just export-verify`, then update `SHA256SUMS`,
  `docs/EVALUATION.md` and the model card in the same change.
- The `export` extra pins torch, torchvision, onnx and onnxruntime to the versions that reproduce `SHA256SUMS`. Bump them
  only together with new hashes.
- No images, tensors or derived image data in the repository. Evaluation data ships as keys and SHA-256 hashes only.
- Compare descriptors with renormalized float64 cosines (`verify.cosines`), never a float32 dot product of unnormalized
  outputs.
- Commit messages follow Conventional Commits: `type(scope): summary`.

## Releases

A `v*` tag on `main` runs `.github/workflows/release.yml`: it re-exports the graphs, fails unless they match
`SHA256SUMS`, builds the package with the hash-locked backend, attests the provenance of both and attaches the FP32
graphs, `SHA256SUMS`, the wheel and the sdist to the GitHub Release. It publishes to PyPI by Trusted Publishing when
the repository variable `PYPI_PUBLISH` is `true`. The tag must equal `v` + `__version__`, because the package's
fallback download URL is keyed to it. Immutable releases must be enabled in
the repository settings so release assets cannot be replaced after publishing. The Hugging Face upload is a separate
step and must carry byte-identical files.
