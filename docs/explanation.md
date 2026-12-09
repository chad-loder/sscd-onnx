# Explanation

## Ways to find duplicate images

Each generation of duplicate detection was built to catch a kind of copy the one before it missed.

| method | how it works | built to | survives | misses |
|---|---|---|---|---|
| **Exact hash** ([MD5](https://www.rfc-editor.org/rfc/rfc1321), [SHA-256](https://doi.org/10.6028/NIST.FIPS.180-4)) | hashes the file's bytes | find byte-identical files | nothing: any change gives a new hash | every re-save, resize or edit |
| **Average and difference hash** ([aHash](https://www.hackerfactor.com/blog/index.php?/archives/432-Looks-Like-It.html), [dHash](https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html)) | shrinks the image to 8 × 8 gray pixels and records which are brighter than the mean or than their neighbor, as 64 bits | find the same picture saved at another size or quality, cheaply | resizing, recompression, small color changes | crops, rotation, mirroring; simple images collide |
| **[pHash](https://www.phash.org/)** ([Zauner, 2010](https://www.phash.org/docs/pubs/thesis_zauner.pdf)) | keeps the low frequencies of the image's cosine transform, as 64 bits | the same, with fewer false misses | the above, plus brightness and contrast changes | crops, rotation, mirroring |
| **[PhotoDNA](https://www.microsoft.com/en-us/photodna)** (Microsoft, 2009) | a proprietary signature of image gradients | let organizations match known abuse imagery without sharing the images | resizing, recompression, color changes, small marks | crops (43% found at a 70% crop), rotation; licensed only to vetted organizations |
| **[PDQ](https://github.com/facebook/ThreatExchange/tree/main/pdq)** (Meta, 2019, [paper](https://github.com/facebook/ThreatExchange/blob/main/hashing/hashing.pdf)) | an open 256-bit hash from the cosine transform, with a quality score | share hashes of harmful content across companies, openly | the above; mirrors and 90° turns if all eight orientations are hashed | crops (0% found at a 70% crop), small rotations, overlays |
| **[SSCD](https://github.com/facebookresearch/sscd-copy-detection)** (Meta, 2022, [paper](https://arxiv.org/abs/2202.10261)) | a neural network maps the image to 512 numbers; copies point the same way | find copies after the edits people actually make | all of the above, plus crops, rotations, mirrors, borders, padding; overlays and screenshots partly | different photos of the same scene, small pasted regions, text-heavy and blank images |

The hashes are small and fast: 64 to 256 bits, a few milliseconds per image on a CPU, and compared by counting
differing bits. SSCD costs a neural network, about 3 ms per image on a GPU, and 1 to 2 KiB per image. In return it
finds the most copies: at one false match per 10 million pairs, about 71% of a broad mix of edited copies, against
about 50% for PDQ, the strongest hash.

Exact hashes still have a place: they are nearly free to compute and never match two different files, so they make a good first pass
before SSCD.

## How SSCD compares to perceptual hashes

SSCD is a neural network trained to recognize one thing: whether two images are copies of each other. Meta trained it
on a million images, each shown alongside heavily edited versions of itself (cropped, recolored, overlaid with text,
blended with other images), until the edited versions landed near the original. It turns an image into a vector of
512 numbers, and two images are copies when their vectors point the same way, measured by the cosine.

Perceptual hashes (pHash, [Marr-Hildreth](https://doi.org/10.1098/rspb.1980.0020), PDQ, PhotoDNA) are designed by hand instead: each shrinks the image, takes a
fixed summary of its brightness pattern and stores it as a short string of bits. They are cheap and need no GPU, but
they only know what their designers built in, and anything that moves the pattern around breaks them.

| modification | perceptual hashes | SSCD at threshold 0.37 |
|---|---|---|
| recompression, resizing, color and brightness changes | match | match |
| mirror image | fail; PDQ matches only if all eight flips and rotations are hashed | 100% match |
| 90° turn, upside-down flip | fail, with the same PDQ exception | 100% match |
| rotation by 5° or 15° | fail | 99% match |
| black border or 25% white padding | mostly fail | 98–99% match |
| crop to the central 70% or 50% | fail (PDQ 0%, PhotoDNA 43% at 70%) | 100% match |
| caption bar or meme text added to the image | fail | usually match |
| heavy text, emoji or sticker overlays, screenshot of the image | fail (0%) | partly; the best learned models find 18–58% |
| deliberate evasion by someone testing against it | evaded | harder, still possible |

At the same strict false-match rate, one false match per 10 million image pairs, SSCD finds about 71% of a broad mix
of edited copies. PDQ, the strongest hash, finds about 50%, and pHash and Marr-Hildreth fewer.

SSCD's weaknesses:

- It needs more compute: about 3 ms per image on a datacenter GPU, against 5–30 ms per image on one CPU core for a
  hash.
- Blank and low-detail images look alike to it and match each other. Filter them first; see
  [the guide](guides.md#filter-blank-and-low-detail-images).
- Different photos of the same scene or product can score as copies, since that is close to what it was trained to
  ignore.
- It compares whole images, so a small piece of one image pasted into another is hard to find.
- Images that are mostly text match each other too easily.

The detection rates and the crop, rotation and overlay results come from Kazempourradi et al. (2026), PhotoDNA on
crops from Prokos et al. (2021), and the stated limitations from the SSCD paper. The SSCD match rates for flips,
rotations, borders, padding and crops were measured with this package on 300 ordinary photos from the public parity
set.

## Why inference runs in FP32 and storage can use FP16

Half precision (FP16) rounds every number to 11 significant bits, an error of at most about 0.05%. Where that rounding
happens decides whether it matters.

Inside the network, every layer rounds its output, and the layers after it amplify that error. How much depends on the
image: on low-detail images such as solid colors and blank frames, a single rounding early in the network moves the
vector hundreds of times more than on a typical photo. FP16 inference therefore reaches only cosine 0.965–0.976
against the true vector on those images, on TensorRT, CUDA and CoreML alike. TensorRT's default TF32 mode and
CoreML's default NeuralNetwork format show the same effect, more weakly. The package runs the network in FP32, with
those modes off.

Storing a finished vector in FP16 rounds it once, after the network, so nothing amplifies the error. A score
between two unit vectors can then move by at most about 1e-3, and in practice by much less, because the rounding errors
of 512 components mostly cancel: on CD10K no score moved by more than 8.3e-5. That is far below any useful threshold,
so FP16 storage halves memory without changing results.

## How the graphs differ from Meta's model

The graphs carry Meta's published `sscd_disc_mixup` weights unchanged: a [ResNet-50](https://arxiv.org/abs/1512.03385), then
[GeM pooling](https://arxiv.org/abs/1711.02512), then a linear
layer to 512 values, then L2 normalization. Two steps are rewritten into mathematically equivalent forms:

- **GeM pooling** cubes each activation, averages, and takes the cube root. The cube can exceed FP16's largest value,
  so the graph divides each channel by its maximum first and multiplies back after, which gives the same result.
- **L2 normalization** is rewritten the same way, and in operations the CoreML runtime can run in one piece.

In float64, the rewritten graph and Meta's arithmetic differ by about 1e-6, and in FP32 the rewrite adds no
measurable error. `sscd-onnx export` rebuilds the graphs from Meta's weights, byte for byte on Apple silicon; see
[reproduce the graphs and results](guides.md#reproduce-the-graphs-and-results).

## References

- Ed Pizzi, Sreya Dutta Roy, Sugosh Nagavara Ravindra, Priya Goyal, Matthijs Douze,
  [A Self-Supervised Descriptor for Image Copy Detection](https://arxiv.org/abs/2202.10261), CVPR 2022. Code and
  weights: [facebookresearch/sscd-copy-detection](https://github.com/facebookresearch/sscd-copy-detection).
- Kazempourradi, Mojtahedi, Mohseni,
  [Watermarks and Fingerprints as Soft Bindings for Content Provenance](https://arxiv.org/abs/2610.04151), 2026.
- Prokos et al., [Squint Hard Enough](https://eprint.iacr.org/2021/1531), 2021.
- McKeown and Buchanan,
  [Hamming Distributions of Popular Perceptual Hashing Techniques](https://arxiv.org/abs/2212.08035), 2023.
- [PDQ](https://github.com/facebook/ThreatExchange/tree/main/pdq).
- Datasets: [Copydays](https://thoth.inrialpes.fr/~jegou/data.php.html),
  [DISC21](https://ai.meta.com/datasets/disc21-dataset/) (the model's training data),
  [YFCC100M / Multimedia Commons](https://registry.opendata.aws/multimedia-commons/) (CD10K distractors).
