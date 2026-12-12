# Five real CNN proposal traces

Each CSV contains all 8,400 decoded proposals in network order for one 640 × 640 input. The five public examples span a crowded scene, sports, a pair, a street scene and a still-life negative control. Each row gives integer top-left coordinates, width, height and an unrounded binary32 score represented with nine significant digits. Negative positions are retained. No image, names, landmarks or recognition features are included.

These inputs test how Soft-NMS behaves on detector outputs with different levels of crowding and score sparsity. They are a small convenience sample from one detector. Different cutoffs or NMS methods on a single image do not represent additional independent images. There is no labeled accuracy or end-to-end inference measurement here.

| File | Source | Scores ≥ 0.01 | Scores ≥ 0.05 | Scores ≥ 0.20 |
|---|---|---:|---:|---:|
| basketball.csv | [OpenCV basketball sample](https://github.com/opencv/opencv/blob/4071f770472f2157f69f6f67fc3b27c5389c8647/samples/data/basketball1.png) | 395 | 46 | 22 |
| group.csv | [NMS SIMD benchmark crowd photo](https://github.com/Thelta/nms-simd-benchmark/blob/cb2ba03570341c947d1cfc3959d584462d7e8fd4/images/selfie.jpg) | 2,189 | 1,148 | 637 |
| pair.csv | [Two-person sample](https://github.com/ageitgey/face_recognition/blob/9f3061aaeed9a8756d2c970f5dfe066617a8281d/examples/two_people.jpg) | 362 | 83 | 24 |
| still.csv | [OpenCV fruit sample](https://github.com/opencv/opencv/blob/4071f770472f2157f69f6f67fc3b27c5389c8647/samples/data/fruits.jpg) | 206 | 16 | 0 |
| street.csv | [YOLOv5 bus sample](https://github.com/ultralytics/yolov5/blob/2e701cb1bb6e2d5d3f2a9bb1cca08588e860b2eb/data/images/bus.jpg) | 482 | 56 | 24 |

## Capture and verification

[Shiqi Yu's libfacedetection](https://github.com/ShiqiYu/libfacedetection/tree/acf7b254121927e7dced30e233a2e03119f28ea2) supplies the native C++ CNN and trained weights. Pillow bilinearly resizes each image to a maximum side of 640 while preserving aspect ratio, rounds dimensions to the nearest integer, centers on a gray (114) square, and emits BGR bytes. The capture function takes the decoded model tensors before candidate filtering, sorting, or suppression. It computes the detector's confidence as the square root of class probability times object probability, then converts the decoded left, top and corner differences to integers by truncation toward zero, following the native FaceRect conversion.

The native detector normally runs hard NMS on floating boxes at confidence 0.2, IoU 0.45, with a cap of 1,000 proposals before suppression and 512 afterward. The CSVs retain every candidate so that experiments can vary cutoffs and test the separate OpenCV integer Soft-NMS operation. Input counts above are before suppression.

Each capture verifies the decoded boxes and round-tripped scores by calling the original model postprocessor with a zero confidence floor, overlap threshold 1 and both caps disabled, then comparing its output with a stable score sort of the trace. All 42,000 records passed. Two local captures from the same pinned inputs produced byte-identical CSV files. The stored traces enable replay independently of the model build.

## Reproduction

Run from this directory. The generated CSV files were verified using the offline input option with Git blob checks for every file. The optional network download route was not exercised. Reference versions were Linux x86-64, GCC 14.2.0, Python 3.12.16 and Pillow 13.0.0. Image decoding and floating point differences across environments may change regenerated scores. The detector is compiled with C++17, -O3 and -ffp-contract=off, with no explicit SIMD or OpenMP modes.

```sh
sha256sum -c checksums.sha256
python3 regenerate.py --out regenerated
for file in traces/*.csv; do cmp "$file" "regenerated/${file#traces/}" || exit 1; done
```

For offline regeneration add `--input-dir /path/to/inputs` with files named by the top-level keys of `sources.json`. The manifest records each repository, pinned commit, source path and expected Git blob hash. The script builds a temporary executable and writes the five CSVs to the chosen output directory. The upstream model license is reproduced in `LICENSE.libfacedetection`. Source photographs remain with their original hosts and are subject to their own usage terms.
