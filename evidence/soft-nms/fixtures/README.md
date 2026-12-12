# Pre-suppression detector inputs

Each CSV has integer `x,y,w,h` columns in image pixels, followed by a float32
`score` column. The batched fixture adds `class_id`. CSV rows retain source order.
Use one image per call to preserve the spatial relationships of detections.

## YuNet inference

The three YuNet CSVs come from the published 2023mar weights, run with OpenCV
4.10.0's DNN CPU backend and one OpenCV thread. The exporter decodes every head
position at strides 8, 16 and 32. It pads the bottom and right edges to a multiple
of 32 and computes each score as the square root of the product of the
classification and objectness values, clamped individually to [0, 1]. It
truncates the decoded coordinates and sizes to integer rectangles, following
`FaceDetectorYN`'s preparation of its `NMSBoxes` input. The CSV records all
candidates before confidence filtering, top-k selection, clipping or
suppression. The source image, weights and landmark predictions are omitted.
[OpenCV 4.10.0 decoding implementation](https://github.com/opencv/opencv/blob/71d3237a093b60a27601c20e9ee6c3e52154e8b1/modules/objdetect/src/face_detect.cpp)

| File | Image dimensions | All rows | Score > 0.60 | Score > 0.25 | Score > 0.05 | Score > 0.01 | Score > 0.001 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `yunet_astronaut.csv` | 512 × 512 | 5,376 | 8 | 8 | 13 | 276 | 2,355 |
| `yunet_basketball1.csv` | 640 × 480 | 6,300 | 8 | 19 | 49 | 335 | 2,187 |
| `yunet_group.csv` | 1200 × 901 | 23,142 | 512 | 715 | 1,236 | 3,246 | 10,355 |

The group photo supplies hundreds of high-confidence candidates from a crowded
scene. The other two images yield few high-confidence candidates. Lower score
thresholds exercise a greater proportion of the raw head predictions, many of
which have low model confidence. This set covers one face detector and three
images.

All rows have finite values and positive integer widths and heights. Across the
three exports, feeding the CSV into OpenCV 4.10.0 `NMSBoxes` reproduced
`FaceDetectorYN`'s ordered output at score thresholds 0.60, 0.05, 0.01, 0.001
and 0.0, with IoU threshold 0.3, `eta=1` and `top_k=0`. The selected integer
boxes agreed exactly and scores agreed within 1e-6.

### Source assets

| Asset | Provenance and license | SHA-256 |
| --- | --- | --- |
| `face_detection_yunet_2023mar.onnx` | [OpenCV Zoo model](https://github.com/opencv/opencv_zoo/blob/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx), [MIT](https://github.com/opencv/opencv_zoo/blob/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/LICENSE). The retrieved [vendored copy](https://github.com/leblancfg/autocrop/blob/0cdc398f4d608f6746d5ea4b5fafb961049a8559/autocrop/face_detection_yunet_2023mar.onnx) matched the upstream LFS SHA-256. | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `astronaut.png` | [scikit-image 0.19.3 sample](https://github.com/scikit-image/scikit-image/blob/c1af2bf80d2c8845bbbf06222f87e8b58a8e5c1e/skimage/data/astronaut.png), NASA photograph of Eileen Collins. scikit-image [documents public-domain status](https://github.com/scikit-image/scikit-image/blob/c1af2bf80d2c8845bbbf06222f87e8b58a8e5c1e/skimage/data/_fetchers.py). | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |
| `basketball1.png` | [OpenCV 4.10.0 sample](https://github.com/opencv/opencv/blob/71d3237a093b60a27601c20e9ee6c3e52154e8b1/samples/data/basketball1.png), distributed in the [Apache-2.0 OpenCV source tree](https://github.com/opencv/opencv/blob/71d3237a093b60a27601c20e9ee6c3e52154e8b1/LICENSE). The image's original license was not established. | `ba06f6701f7260998b430c39b6557f775497e6ce7b1a74f0b7ea6af371bf54a6` |
| `selfie.jpg` | [Thelta/nms-simd-benchmark image](https://github.com/Thelta/nms-simd-benchmark/blob/cb2ba03570341c947d1cfc3959d584462d7e8fd4/images/selfie.jpg). The image's original license was not established. | `ecbe95e69253296e65a90a01883d4a5eb14fd01335ca651e3df11c5ac6599d8d` |

### Regeneration

Run from this directory with C++17, the OpenCV 4.10.0 development libraries and
`pkg-config` installed.

```sh
curl -fL -o face_detection_yunet_2023mar.onnx https://raw.githubusercontent.com/leblancfg/autocrop/0cdc398f4d608f6746d5ea4b5fafb961049a8559/autocrop/face_detection_yunet_2023mar.onnx
curl -fL -o astronaut.png https://raw.githubusercontent.com/scikit-image/scikit-image/c1af2bf80d2c8845bbbf06222f87e8b58a8e5c1e/skimage/data/astronaut.png
curl -fL -o basketball1.png https://raw.githubusercontent.com/opencv/opencv/71d3237a093b60a27601c20e9ee6c3e52154e8b1/samples/data/basketball1.png
curl -fL -o selfie.jpg https://raw.githubusercontent.com/Thelta/nms-simd-benchmark/cb2ba03570341c947d1cfc3959d584462d7e8fd4/images/selfie.jpg
c++ -std=c++17 -O2 export_yunet.cpp $(pkg-config --cflags --libs opencv4) -o export_yunet
./export_yunet face_detection_yunet_2023mar.onnx astronaut.png > yunet_astronaut.csv
./export_yunet face_detection_yunet_2023mar.onnx basketball1.png > yunet_basketball1.csv
./export_yunet face_detection_yunet_2023mar.onnx selfie.jpg > yunet_group.csv
```

Floating-point rounding can differ between OpenCV builds or CPU paths. The
bundled CSV files freeze the recorded inputs benchmarked here.

## OpenCV regression fixtures

These files are byte-for-byte snapshots from `opencv_extra` commit
`0727b96905fadb9a4dc586d0b31124738c0956fa`. In the companion CSVs, `boxes` is
grouped into consecutive groups of four, the same-index `probs` entry is used
as the score, and batched `idxs` provide class IDs. The YAML keeps the original
expected indices and updated scores. The fixture PRs do not identify the
upstream image or detector. Treat them as regression data.
[OpenCV test implementation](https://github.com/opencv/opencv/blob/4.x/modules/dnn/test/test_nms.cpp)

| Upstream file | Inputs | Reference retained | Contribution |
| --- | ---: | ---: | --- |
| [`soft_nms_reference.yml`](https://github.com/opencv/opencv_extra/blob/0727b96905fadb9a4dc586d0b31124738c0956fa/testdata/dnn/soft_nms_reference.yml) | 38 | 28 | [opencv_extra #918](https://github.com/opencv/opencv_extra/pull/918), [Apache-2.0 OpenCV #20813](https://github.com/opencv/opencv/pull/20813) |
| [`nms_reference.yml`](https://github.com/opencv/opencv_extra/blob/0727b96905fadb9a4dc586d0b31124738c0956fa/testdata/dnn/nms_reference.yml) | 38 | 21 | [opencv_extra #396](https://github.com/opencv/opencv_extra/pull/396), [OpenCV #9862](https://github.com/opencv/opencv/pull/9862) from the [BSD-3-Clause era](https://github.com/opencv/opencv/blob/3.3.1/LICENSE) |
| [`batched_nms_reference.yml`](https://github.com/opencv/opencv_extra/blob/0727b96905fadb9a4dc586d0b31124738c0956fa/testdata/dnn/batched_nms_reference.yml) | 26 | 3 | [opencv_extra #1020](https://github.com/opencv/opencv_extra/pull/1020), [Apache-2.0 OpenCV #22857](https://github.com/opencv/opencv/pull/22857) |

The hard and soft fixtures share all 38 input rows. OpenCV's Gaussian Soft-NMS
regression uses `score_threshold=0.01`, `nms_threshold=0.5`, `sigma=1` and
`top_k=0`. Upstream obtained the Gaussian reference with TensorFlow 2.7.
