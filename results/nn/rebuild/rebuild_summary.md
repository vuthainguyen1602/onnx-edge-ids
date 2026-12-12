# TensorRT rebuild study: 810 builds, 18 models

| arm | precision | models | builds | models with >1 distinct output | models with >1 engine | builds with non-finite | models with any non-finite build | flips per build (median / max) | rerun identical |
|---|---|---|---|---|---|---|---|---|---|
| A baseline (fresh build) | fp16 | 18 | 180 | 9 | 18 | 11 | 3 | 0 / 59280 | True |
| A baseline (fresh build) | int8 | 18 | 90 | 3 | 12 | 0 | 0 | 820 / 53593 | True |
| A baseline (fresh build) | tf32 | 18 | 180 | 5 | 16 | 0 | 0 | 1 / 8 | True |
| B shared timing cache | fp16 | 18 | 90 | 5 | 14 | 8 | 5 | 0 / 60646 | True |
| B shared timing cache | tf32 | 18 | 90 | 0 | 8 | 0 | 0 | 1 / 8 | True |
| C scaler pinned FP32 (constraints) | fp16 | 18 | 90 | 6 | 18 | 45 | 9 | 32 / 60646 | True |
| D typed FP16 ONNX, STRONGLY_TYPED | fp16 | 18 | 90 | 0 | 9 | 0 | 0 | 3 / 13 | True |

## Baseline per model: distinct outputs across builds (flips:count)

### fp16
- cicids2017_cnn_s0: 5 flips/0 nonfinite x7, 9 flips/0 nonfinite x3
- cicids2017_cnn_s1: 4 flips/0 nonfinite x8, 6 flips/0 nonfinite x2
- cicids2017_cnn_s2: 6 flips/0 nonfinite x2, 10 flips/0 nonfinite x1, 11 flips/0 nonfinite x7
- cicids2017_mlp_s0: 0 flips/0 nonfinite x7, 59280 flips/325349 nonfinite x3
- cicids2017_mlp_s1: 0 flips/0 nonfinite x6, 58213 flips/325349 nonfinite x4
- ton_iot_mlp_s2: 0 flips/0 nonfinite x6, 53572 flips/75 nonfinite x4
- unsw_nb15_cnn_s0: 11 flips/0 nonfinite x3, 13 flips/0 nonfinite x5, 14 flips/0 nonfinite x2
- unsw_nb15_cnn_s1: 12 flips/0 nonfinite x7, 13 flips/0 nonfinite x2, 16 flips/0 nonfinite x1
- unsw_nb15_cnn_s2: 11 flips/0 nonfinite x2, 12 flips/0 nonfinite x1, 13 flips/0 nonfinite x7

### tf32
- cicids2017_cnn_s0: 1 flips/0 nonfinite x6, 4 flips/0 nonfinite x4
- unsw_nb15_cnn_s0: 1 flips/0 nonfinite x8, 6 flips/0 nonfinite x2
- unsw_nb15_cnn_s1: 0 flips/0 nonfinite x7, 3 flips/0 nonfinite x3
- unsw_nb15_cnn_s2: 0 flips/0 nonfinite x7, 8 flips/0 nonfinite x3

### int8
- cicids2017_cnn_s2: 15843 flips/0 nonfinite x1, 16258 flips/0 nonfinite x4
- ton_iot_cnn_s1: 2298 flips/0 nonfinite x4, 53593 flips/0 nonfinite x1
- unsw_nb15_cnn_s2: 578 flips/0 nonfinite x1, 683 flips/0 nonfinite x4

## Scaler kernel output type in baseline FP16 engines vs non-finite

| scaler kernel output | builds | builds with non-finite |
|---|---|---|
| Float | 79 | 0 |
| Half | 11 | 11 |
| scale + ONNXTRT_Broadcast_1 -> N/A due to dynamic shapes | 90 | 0 |
