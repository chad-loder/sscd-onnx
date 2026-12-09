set shell := ["bash", "-euo", "pipefail", "-c"]
set no-exit-message

[private]
default:
    @just --list

[group('dev')]
[doc('Install every group, require signed commits, install the git hooks')]
setup:
    uv sync --all-groups --extra cpu
    git config commit.gpgsign true
    uv run prek install --install-hooks
    install -m 755 .githooks/commit-msg .git/hooks/commit-msg

[group('quality')]
[doc('Workflow, Renovate and config checks (the pre-push hooks)')]
lint-ci:
    uv run prek run --hook-stage pre-push --all-files

[group('quality')]
[doc('Regenerate the hash-locked build constraints from build-constraints.in')]
lock-build:
    uv pip compile --universal --generate-hashes --output-file=.github/build-constraints.txt .github/build-constraints.in

[group('quality')]
[doc('Lint, format check, type check, spelling')]
lint:
    uv run ruff check
    uv run ruff format --check
    uv run pyright
    uv run mypy
    uv run codespell

[group('quality')]
[doc('Apply ruff fixes and formatting')]
fix:
    uv run ruff check --fix
    uv run ruff format

[group('quality')]
[doc('Unit tests (artifact tests run when SSCD_ONNX_DIR and SSCD_PARITY_IMAGES are set)')]
test *args:
    uv run pytest {{ args }}

[group('model')]
[doc('Export the graphs into OUT and compare with SHA256SUMS')]
export out='out':
    uv run --extra export sscd-onnx export {{ out }} --fp16
    diff SHA256SUMS {{ out }}/SHA256SUMS && echo "SHA256SUMS reproduced"

[group('model')]
[doc('Verify one graph on one runtime against the float64 reference (fetches the parity set)')]
verify model runtime='cpu':
    uv run sscd-onnx verify --model {{ model }} --runtime {{ runtime }} \
        --sha256 "$(awk -v m="$(basename {{ model }})" '$2 ~ m"$" {print $1}' SHA256SUMS)"

[group('model')]
[doc('Rebuild the float64 parity reference into OUT and compare it with the published file')]
reference out='out/reference':
    uv run --extra export sscd-onnx reference build --out {{ out }}
    uv run python -c 'import sys, numpy as np; from sscd_onnx.data import ensure; \
        a, b = np.load(sys.argv[1])["emb"], np.load(ensure("parity/reference.npz"))["emb"]; \
        d = float(np.abs(a - b).max()); print(f"max |delta| {d:.1e}"); sys.exit(d > 1e-12)' {{ out }}/reference.npz

[group('model')]
[doc('Export, then verify both FP32 graphs on CPU')]
export-verify out='out': (export out)
    just verify {{ out }}/sscd_disc_mixup_fp32.onnx cpu
    just verify {{ out }}/sscd_disc_mixup_fp32_b8.onnx cpu

[group('meta')]
[doc('Remove build and cache artifacts')]
clean:
    rm -rf dist build .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage*
    find . -name __pycache__ -type d -prune -exec rm -rf {} +
