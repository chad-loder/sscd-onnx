# Security

Report vulnerabilities privately through GitHub's "Report a vulnerability" on this repository. Please do not open a
public issue.

Scope notes:

- `load_image` decodes untrusted images with Pillow. It refuses images above `max_pixels` (50 megapixels by default)
  before decoding pixel data. Keep Pillow current.
- Every download (the models, reference data, evaluation images and Meta's weights) goes over HTTPS and is checked
  against a size and SHA-256 pinned in the package before use; a mismatching file is deleted.
- ONNX files are data, but ONNX Runtime parses them natively: load graphs only from sources whose hash you have checked.
