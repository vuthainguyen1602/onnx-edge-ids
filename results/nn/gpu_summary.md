# GPU runs: ORT CUDA EP and faults on the GPU

tau=0.0001, rel=0.0001.

## A. ORT CUDA EP as a runtime

| runtime | models | flips (sum / max) | non-finite | max rel delta | false alarm: logit@1000 > 0 | probe_logit@50 > 0 |
|---|---|---|---|---|---|---|
| jetson_ort_cuda | 18 | 12 / 2 | 0 | 1.94e-02 | 18 | 18 |
| jetson_ort_cuda_notf32 | 18 | 0 / 0 | 0 | 1.07e-05 | 0 | 0 |

Op placement summed over models (op@provider: nodes):

- jetson_ort_cuda: Conv@CUDAExecutionProvider 18, Div@CUDAExecutionProvider 18, Flatten@CUDAExecutionProvider 9, Gemm@CUDAExecutionProvider 45, Relu@CUDAExecutionProvider 45, Sub@CUDAExecutionProvider 18, Unsqueeze@CUDAExecutionProvider 9
- jetson_ort_cuda_notf32: Conv@CUDAExecutionProvider 18, Div@CUDAExecutionProvider 18, Flatten@CUDAExecutionProvider 9, Gemm@CUDAExecutionProvider 45, Relu@CUDAExecutionProvider 45, Sub@CUDAExecutionProvider 18, Unsqueeze@CUDAExecutionProvider 9
- jetson_ort_cuda_r1: Conv@CUDAExecutionProvider 18, Div@CUDAExecutionProvider 18, Flatten@CUDAExecutionProvider 9, Gemm@CUDAExecutionProvider 45, Relu@CUDAExecutionProvider 45, Sub@CUDAExecutionProvider 18, Unsqueeze@CUDAExecutionProvider 9
- jetson_ort_cuda_r2: Conv@CUDAExecutionProvider 18, Div@CUDAExecutionProvider 18, Flatten@CUDAExecutionProvider 9, Gemm@CUDAExecutionProvider 45, Relu@CUDAExecutionProvider 45, Sub@CUDAExecutionProvider 18, Unsqueeze@CUDAExecutionProvider 9
- jetson_ort_cuda_notf32_r1: Conv@CUDAExecutionProvider 18, Div@CUDAExecutionProvider 18, Flatten@CUDAExecutionProvider 9, Gemm@CUDAExecutionProvider 45, Relu@CUDAExecutionProvider 45, Sub@CUDAExecutionProvider 18, Unsqueeze@CUDAExecutionProvider 9
- jetson_ort_cuda_notf32_r2: Conv@CUDAExecutionProvider 18, Div@CUDAExecutionProvider 18, Flatten@CUDAExecutionProvider 9, Gemm@CUDAExecutionProvider 45, Relu@CUDAExecutionProvider 45, Sub@CUDAExecutionProvider 18, Unsqueeze@CUDAExecutionProvider 9

### Run-to-run repeatability (fresh session per repeat, vs repeat 0)

| runtime | (model, repeat) pairs | bit-identical | max abs diff |
|---|---|---|---|
| jetson_ort_cuda | 36 | 36 | 0.00e+00 |
| jetson_ort_cuda_notf32 | 36 | 36 | 0.00e+00 |

## B. Faults by backend (mean detection probability over models)

| fault | backend | n | median flips | non-finite | label@1000 | logit@100 | logit@1000 | probe_logit@10 | probe_logit@50 |
|---|---|---|---|---|---|---|---|---|---|
| act_clip_p999 | ort_cpu | 18 | 54 | 0 | 0.45 | 0.77 | 1.00 | 0.25 | 0.41 |
| act_clip_p999 | ort_cuda | 18 | 54 | 0 | 0.45 | 1.00 | 1.00 | 1.00 | 1.00 |
| act_clip_p999 | trt_fp16 | 18 | 13511 | 0 | 0.81 | 1.00 | 1.00 | 1.00 | 1.00 |
| act_clip_p999 | trt_fp32 | 18 | 54 | 0 | 0.45 | 0.77 | 1.00 | 0.25 | 0.41 |
| act_clip_p999 | trt_int8 | 18 | 485 | 0 | 0.84 | 1.00 | 1.00 | 0.91 | 0.99 |
| act_clip_p999 | trt_tf32 | 18 | 54 | 0 | 0.45 | 1.00 | 1.00 | 1.00 | 1.00 |
| bias_flip_rare_unit | ort_cpu | 18 | 6 | 0 | 0.30 | 0.78 | 0.78 | 0.83 | 0.93 |
| bias_flip_rare_unit | ort_cuda | 18 | 7 | 0 | 0.30 | 1.00 | 1.00 | 1.00 | 1.00 |
| bias_flip_rare_unit | trt_fp16 | 18 | 399 | 650923 | 0.58 | 0.89 | 0.89 | 0.92 | 0.98 |
| bias_flip_rare_unit | trt_fp32 | 18 | 6 | 0 | 0.30 | 0.78 | 0.78 | 0.83 | 0.93 |
| bias_flip_rare_unit | trt_int8 | 18 | 1281 | 0 | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 |
| bias_flip_rare_unit | trt_tf32 | 18 | 8 | 0 | 0.30 | 1.00 | 1.00 | 1.00 | 1.00 |
| clamp_feature_p99 | ort_cpu | 18 | 0 | 0 | 0.03 | 0.45 | 0.95 | 0.34 | 0.37 |
| clamp_feature_p99 | ort_cuda | 18 | 2 | 0 | 0.03 | 1.00 | 1.00 | 1.00 | 1.00 |
| clamp_feature_p99 | trt_fp16 | 18 | 5 | 20 | 0.17 | 0.77 | 0.97 | 0.78 | 0.79 |
| clamp_feature_p99 | trt_fp32 | 18 | 0 | 0 | 0.03 | 0.45 | 0.95 | 0.34 | 0.37 |
| clamp_feature_p99 | trt_int8 | 18 | 820 | 0 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |
| clamp_feature_p99 | trt_tf32 | 18 | 2 | 0 | 0.04 | 1.00 | 1.00 | 1.00 | 1.00 |
| dead_common_unit | ort_cpu | 18 | 1722 | 0 | 0.68 | 1.00 | 1.00 | 0.97 | 1.00 |
| dead_common_unit | ort_cuda | 18 | 1721 | 0 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 |
| dead_common_unit | trt_fp16 | 18 | 1860 | 325349 | 0.69 | 1.00 | 1.00 | 0.97 | 1.00 |
| dead_common_unit | trt_fp32 | 18 | 1722 | 0 | 0.68 | 1.00 | 1.00 | 0.97 | 1.00 |
| dead_common_unit | trt_int8 | 18 | 3301 | 0 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 |
| dead_common_unit | trt_tf32 | 18 | 1721 | 0 | 0.68 | 1.00 | 1.00 | 1.00 | 1.00 |
| dead_rare_unit | ort_cpu | 18 | 275 | 0 | 0.55 | 0.90 | 0.99 | 0.85 | 0.89 |
| dead_rare_unit | ort_cuda | 18 | 276 | 0 | 0.55 | 1.00 | 1.00 | 1.00 | 1.00 |
| dead_rare_unit | trt_fp16 | 18 | 277 | 325349 | 0.56 | 0.90 | 0.99 | 0.91 | 0.95 |
| dead_rare_unit | trt_fp32 | 18 | 275 | 0 | 0.55 | 0.90 | 0.99 | 0.85 | 0.89 |
| dead_rare_unit | trt_int8 | 18 | 766 | 0 | 0.82 | 1.00 | 1.00 | 1.00 | 1.00 |
| dead_rare_unit | trt_tf32 | 18 | 274 | 0 | 0.55 | 1.00 | 1.00 | 1.00 | 1.00 |
| drop_sparse_feature | ort_cpu | 18 | 5 | 0 | 0.34 | 0.52 | 0.68 | 1.00 | 1.00 |
| drop_sparse_feature | ort_cuda | 18 | 6 | 0 | 0.34 | 1.00 | 1.00 | 1.00 | 1.00 |
| drop_sparse_feature | trt_fp16 | 18 | 11 | 0 | 0.36 | 0.76 | 0.84 | 1.00 | 1.00 |
| drop_sparse_feature | trt_fp32 | 18 | 5 | 0 | 0.34 | 0.52 | 0.68 | 1.00 | 1.00 |
| drop_sparse_feature | trt_int8 | 18 | 844 | 0 | 0.92 | 1.00 | 1.00 | 1.00 | 1.00 |
| drop_sparse_feature | trt_tf32 | 18 | 6 | 0 | 0.34 | 1.00 | 1.00 | 1.00 | 1.00 |
| scaler_shift | ort_cpu | 18 | 2136 | 0 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |
| scaler_shift | ort_cuda | 18 | 2135 | 0 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |
| scaler_shift | trt_fp16 | 18 | 2134 | 0 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |
| scaler_shift | trt_fp32 | 18 | 2136 | 0 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |
| scaler_shift | trt_int8 | 18 | 3002 | 0 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| scaler_shift | trt_tf32 | 18 | 2135 | 0 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |
| swap_correlated | ort_cpu | 18 | 10920 | 0 | 0.67 | 0.84 | 0.99 | 1.00 | 1.00 |
| swap_correlated | ort_cuda | 18 | 10921 | 0 | 0.67 | 1.00 | 1.00 | 1.00 | 1.00 |
| swap_correlated | trt_fp16 | 18 | 10931 | 325535 | 0.72 | 0.91 | 0.99 | 1.00 | 1.00 |
| swap_correlated | trt_fp32 | 18 | 10920 | 0 | 0.67 | 0.84 | 0.99 | 1.00 | 1.00 |
| swap_correlated | trt_int8 | 18 | 37848 | 0 | 0.88 | 1.00 | 1.00 | 1.00 | 1.00 |
| swap_correlated | trt_tf32 | 18 | 10924 | 0 | 0.67 | 1.00 | 1.00 | 1.00 | 1.00 |

(model, fault) pairs where logit@1000 detection (p >= 0.5) differs across backends: 10 / 144
- ton_iot_cnn_s0 drop_sparse_feature: {'ort_cpu': False, 'ort_cuda': True, 'trt_int8': True, 'trt_fp16': True, 'trt_tf32': True, 'trt_fp32': False}
- ton_iot_cnn_s1 drop_sparse_feature: {'ort_cpu': False, 'ort_cuda': True, 'trt_int8': True, 'trt_fp16': True, 'trt_tf32': True, 'trt_fp32': False}
- ton_iot_cnn_s2 drop_sparse_feature: {'ort_cpu': False, 'ort_cuda': True, 'trt_int8': True, 'trt_fp16': True, 'trt_tf32': True, 'trt_fp32': False}
- ton_iot_mlp_s0 bias_flip_rare_unit: {'ort_cpu': False, 'trt_fp32': False, 'ort_cuda': True, 'trt_int8': True, 'trt_tf32': True, 'trt_fp16': True}
- ton_iot_mlp_s0 drop_sparse_feature: {'ort_cpu': False, 'ort_cuda': True, 'trt_int8': True, 'trt_fp16': False, 'trt_tf32': True, 'trt_fp32': False}
- ton_iot_mlp_s1 drop_sparse_feature: {'ort_cpu': False, 'ort_cuda': True, 'trt_int8': True, 'trt_fp16': False, 'trt_tf32': True, 'trt_fp32': False}
- ton_iot_mlp_s2 bias_flip_rare_unit: {'ort_cpu': False, 'trt_fp32': False, 'ort_cuda': True, 'trt_int8': True, 'trt_tf32': True, 'trt_fp16': True}
- ton_iot_mlp_s2 drop_sparse_feature: {'ort_cpu': False, 'ort_cuda': True, 'trt_int8': True, 'trt_fp16': False, 'trt_tf32': True, 'trt_fp32': False}
- unsw_nb15_mlp_s0 bias_flip_rare_unit: {'ort_cpu': False, 'trt_fp32': False, 'ort_cuda': True, 'trt_int8': True, 'trt_tf32': True, 'trt_fp16': False}
- unsw_nb15_mlp_s2 bias_flip_rare_unit: {'ort_cpu': False, 'trt_fp32': False, 'ort_cuda': True, 'trt_int8': True, 'trt_tf32': True, 'trt_fp16': False}
