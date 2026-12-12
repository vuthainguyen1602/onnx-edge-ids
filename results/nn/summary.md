# NN release-gate study: 18 models

tau=0.0001, rel=0.0001. Cells: mean detection probability over models (and engine repeats).

## RQ1 runtime divergence on recorded test rows

| dataset | arch | runtime | n | verdict flips (mean) | flips max | non-finite (mean) | max rel delta | dF1 (mean) |
|---|---|---|---|---|---|---|---|---|
| cicids2017 | cnn | jetson_ort_cpu | 3 | 0.0 | 0 | 0 | 1.50e-05 | +0.0000 |
| cicids2017 | cnn | jetson_ort_cuda | 3 | 1.7 | 2 | 0 | 1.94e-02 | +0.0000 |
| cicids2017 | cnn | jetson_ort_cuda_notf32 | 3 | 0.0 | 0 | 0 | 7.01e-06 | +0.0000 |
| cicids2017 | cnn | jetson_trt_fp16 | 9 | 5.8 | 11 | 0 | 4.45e-02 | -0.0000 |
| cicids2017 | cnn | jetson_trt_fp32 | 9 | 0.0 | 0 | 0 | 2.36e-05 | +0.0000 |
| cicids2017 | cnn | jetson_trt_int8 | 9 | 7284.8 | 16258 | 0 | 1.45e+01 | -0.0395 |
| cicids2017 | cnn | jetson_trt_tf32 | 9 | 1.7 | 2 | 0 | 1.93e-02 | +0.0000 |
| cicids2017 | cnn | mac_ort_coreml | 3 | 0.0 | 0 | 0 | 2.35e-05 | +0.0000 |
| cicids2017 | cnn | mac_ort_cpu | 3 | 0.0 | 0 | 0 | 1.50e-05 | +0.0000 |
| cicids2017 | mlp | jetson_ort_cpu | 3 | 0.0 | 0 | 0 | 8.99e-06 | +0.0000 |
| cicids2017 | mlp | jetson_ort_cuda | 3 | 1.3 | 2 | 0 | 1.27e-02 | -0.0000 |
| cicids2017 | mlp | jetson_ort_cuda_notf32 | 3 | 0.0 | 0 | 0 | 9.08e-06 | +0.0000 |
| cicids2017 | mlp | jetson_trt_fp16 | 9 | 32966.6 | 60646 | 180749 | 8.37e+00 | -0.5155 |
| cicids2017 | mlp | jetson_trt_fp32 | 9 | 0.0 | 0 | 0 | 9.74e-06 | +0.0000 |
| cicids2017 | mlp | jetson_trt_int8 | 9 | 6187.0 | 12370 | 0 | 9.04e+00 | -0.0324 |
| cicids2017 | mlp | jetson_trt_tf32 | 9 | 2.0 | 3 | 0 | 1.72e-02 | +0.0000 |
| cicids2017 | mlp | mac_ort_coreml | 3 | 0.0 | 0 | 0 | 8.13e-06 | +0.0000 |
| cicids2017 | mlp | mac_ort_cpu | 3 | 0.0 | 0 | 0 | 8.99e-06 | +0.0000 |
| ton_iot | cnn | jetson_ort_cpu | 3 | 0.0 | 0 | 0 | 6.08e-06 | +0.0000 |
| ton_iot | cnn | jetson_ort_cuda | 3 | 0.0 | 0 | 0 | 6.13e-03 | +0.0000 |
| ton_iot | cnn | jetson_ort_cuda_notf32 | 3 | 0.0 | 0 | 0 | 2.16e-06 | +0.0000 |
| ton_iot | cnn | jetson_trt_fp16 | 9 | 0.0 | 0 | 0 | 3.20e-02 | +0.0000 |
| ton_iot | cnn | jetson_trt_fp32 | 9 | 0.0 | 0 | 0 | 5.33e-06 | +0.0000 |
| ton_iot | cnn | jetson_trt_int8 | 9 | 2069.0 | 3897 | 0 | 2.32e+00 | +0.0054 |
| ton_iot | cnn | jetson_trt_tf32 | 9 | 0.0 | 0 | 0 | 6.13e-03 | +0.0000 |
| ton_iot | cnn | mac_ort_coreml | 3 | 0.0 | 0 | 0 | 4.18e-06 | +0.0000 |
| ton_iot | cnn | mac_ort_cpu | 3 | 0.0 | 0 | 0 | 6.08e-06 | +0.0000 |
| ton_iot | mlp | jetson_ort_cpu | 3 | 0.0 | 0 | 0 | 1.30e-06 | +0.0000 |
| ton_iot | mlp | jetson_ort_cuda | 3 | 0.0 | 0 | 0 | 3.32e-03 | +0.0000 |
| ton_iot | mlp | jetson_ort_cuda_notf32 | 3 | 0.0 | 0 | 0 | 1.30e-06 | +0.0000 |
| ton_iot | mlp | jetson_trt_fp16 | 9 | 0.0 | 0 | 0 | 1.87e-06 | +0.0000 |
| ton_iot | mlp | jetson_trt_fp32 | 9 | 0.0 | 0 | 0 | 1.87e-06 | +0.0000 |
| ton_iot | mlp | jetson_trt_int8 | 9 | 30.3 | 43 | 0 | 2.38e+00 | -0.0000 |
| ton_iot | mlp | jetson_trt_tf32 | 9 | 0.0 | 0 | 0 | 6.71e-03 | +0.0000 |
| ton_iot | mlp | mac_ort_coreml | 3 | 0.0 | 0 | 0 | 1.14e-06 | +0.0000 |
| ton_iot | mlp | mac_ort_cpu | 3 | 0.0 | 0 | 0 | 1.30e-06 | +0.0000 |
| unsw_nb15 | cnn | jetson_ort_cpu | 3 | 0.0 | 0 | 0 | 2.26e-06 | +0.0000 |
| unsw_nb15 | cnn | jetson_ort_cuda | 3 | 0.3 | 1 | 0 | 6.13e-03 | -0.0000 |
| unsw_nb15 | cnn | jetson_ort_cuda_notf32 | 3 | 0.0 | 0 | 0 | 2.71e-06 | +0.0000 |
| unsw_nb15 | cnn | jetson_trt_fp16 | 9 | 12.3 | 16 | 0 | 3.87e-02 | -0.0000 |
| unsw_nb15 | cnn | jetson_trt_fp32 | 9 | 0.0 | 0 | 0 | 1.29e-05 | +0.0000 |
| unsw_nb15 | cnn | jetson_trt_int8 | 9 | 774.7 | 895 | 0 | 7.33e+00 | +0.0013 |
| unsw_nb15 | cnn | jetson_trt_tf32 | 9 | 2.4 | 8 | 0 | 1.11e-02 | -0.0000 |
| unsw_nb15 | cnn | mac_ort_coreml | 3 | 0.0 | 0 | 0 | 1.60e-05 | +0.0000 |
| unsw_nb15 | cnn | mac_ort_cpu | 3 | 0.0 | 0 | 0 | 2.26e-06 | +0.0000 |
| unsw_nb15 | mlp | jetson_ort_cpu | 3 | 0.0 | 0 | 0 | 1.09e-05 | +0.0000 |
| unsw_nb15 | mlp | jetson_ort_cuda | 3 | 0.7 | 1 | 0 | 1.64e-02 | +0.0000 |
| unsw_nb15 | mlp | jetson_ort_cuda_notf32 | 3 | 0.0 | 0 | 0 | 1.07e-05 | +0.0000 |
| unsw_nb15 | mlp | jetson_trt_fp16 | 9 | 0.0 | 0 | 0 | 1.04e-05 | +0.0000 |
| unsw_nb15 | mlp | jetson_trt_fp32 | 9 | 0.0 | 0 | 0 | 1.04e-05 | +0.0000 |
| unsw_nb15 | mlp | jetson_trt_int8 | 9 | 530.3 | 641 | 0 | 4.60e+00 | +0.0004 |
| unsw_nb15 | mlp | jetson_trt_tf32 | 9 | 0.7 | 1 | 0 | 1.64e-02 | +0.0000 |
| unsw_nb15 | mlp | mac_ort_coreml | 3 | 0.0 | 0 | 0 | 1.34e-05 | +0.0000 |
| unsw_nb15 | mlp | mac_ort_cpu | 3 | 0.0 | 0 | 0 | 1.09e-05 | +0.0000 |

## Gate detection by deviation (all models)

| deviation | kind | n | median test flips | label replay 100/1000/5000 | logit replay 100/1000/5000 | probe label K=1/5/10/50 | probe logit K=1/5/10/50 |
|---|---|---|---|---|---|---|---|
| jetson_ort_cpu | runtime | 18 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| jetson_ort_cuda | runtime | 18 | 0 | 0.00 / 0.00 / 0.01 | 1.00 / 1.00 / 1.00 | 0.36 / 0.87 / 0.97 / 1.00 | 0.99 / 1.00 / 1.00 / 1.00 |
| jetson_ort_cuda_notf32 | runtime | 18 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| jetson_trt_fp16 | runtime | 54 | 0 | 0.10 / 0.12 / 0.19 | 0.59 / 0.59 / 0.59 | 0.47 / 0.59 / 0.59 / 0.59 | 0.59 / 0.59 / 0.59 / 0.59 |
| jetson_trt_fp32 | runtime | 54 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| jetson_trt_int8 | runtime | 54 | 820 | 0.51 / 0.85 / 0.94 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| jetson_trt_tf32 | runtime | 54 | 1 | 0.00 / 0.01 / 0.03 | 1.00 / 1.00 / 1.00 | 0.44 / 0.92 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| mac_ort_coreml | runtime | 18 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| mac_ort_cpu | runtime | 18 | 0 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 / 0.00 |
| dead_common_unit | fault_global | 18 | 1722 | 0.48 / 0.68 / 0.76 | 1.00 / 1.00 / 1.00 | 0.75 / 0.93 / 0.97 / 1.00 | 0.76 / 0.94 / 0.97 / 1.00 |
| scaler_shift | fault_global | 18 | 2136 | 0.68 / 0.88 / 0.95 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| act_clip_p999 | fault_localized | 18 | 54 | 0.07 / 0.45 / 0.82 | 0.77 / 1.00 / 1.00 | 0.04 / 0.15 / 0.23 / 0.40 | 0.05 / 0.17 / 0.25 / 0.41 |
| bias_flip_rare_unit | fault_localized | 18 | 6 | 0.15 / 0.30 / 0.40 | 0.78 / 0.78 / 0.80 | 0.55 / 0.74 / 0.80 / 0.90 | 0.59 / 0.76 / 0.83 / 0.93 |
| clamp_feature_p99 | fault_localized | 18 | 0 | 0.00 / 0.03 / 0.13 | 0.45 / 0.95 / 1.00 | 0.12 / 0.30 / 0.34 / 0.37 | 0.13 / 0.31 / 0.34 / 0.37 |
| dead_rare_unit | fault_localized | 18 | 276 | 0.25 / 0.55 / 0.70 | 0.90 / 0.99 / 1.00 | 0.61 / 0.83 / 0.85 / 0.89 | 0.63 / 0.83 / 0.85 / 0.89 |
| drop_sparse_feature | fault_localized | 18 | 6 | 0.11 / 0.34 / 0.42 | 0.52 / 0.68 / 0.74 | 0.79 / 1.00 / 1.00 / 1.00 | 0.79 / 1.00 / 1.00 / 1.00 |
| swap_correlated | fault_localized | 18 | 10920 | 0.67 / 0.67 / 0.67 | 0.84 / 0.99 / 1.00 | 0.94 / 1.00 / 1.00 / 1.00 | 0.94 / 1.00 / 1.00 / 1.00 |

## Misses: deviations with >=1 verdict flip on test that a gate misses (p<0.5)

| gate @ budget | missed / subjects with flips |
|---|---|
| replay_label @ 1000 | 111 / 227 |
| replay_logit @ 100 | 9 / 227 |
| replay_logit @ 1000 | 0 / 227 |
| probe_label @ 10 | 18 / 227 |
| probe_logit @ 10 | 16 / 227 |
| probe_logit @ 50 | 13 / 227 |
| logit replay @ 100 + probe logit @ 10 | 0 / 227 |
| logit replay @ 1000 + probe logit @ 50 | 0 / 227 |

Deviations with no effect on recorded rows (logit replay @5000 < 0.5) that still flip probe verdicts (probe label @50 >= 0.5): 9
- ton_iot_cnn_s0 drop_sparse_feature
- ton_iot_cnn_s1 drop_sparse_feature
- ton_iot_cnn_s2 drop_sparse_feature
- ton_iot_mlp_s0 drop_sparse_feature
- ton_iot_mlp_s1 drop_sparse_feature
- ton_iot_mlp_s2 bias_flip_rare_unit
- ton_iot_mlp_s2 drop_sparse_feature
- unsw_nb15_mlp_s0 bias_flip_rare_unit
- unsw_nb15_mlp_s2 bias_flip_rare_unit

## Probe flip rate by |reference margin| (mean over models)

| runtime | 1e-06 | 1e-05 | 1e-04 | 1e-03 | 1e-02 | 1e-01 |
|---|---|---|---|---|---|---|
| jetson_ort_cpu | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| jetson_ort_cuda | 0.498 | 0.484 | 0.348 | 0.025 | 0.000 | 0.000 |
| jetson_ort_cuda_notf32 | 0.013 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| jetson_trt_fp16 | 0.343 | 0.342 | 0.331 | 0.239 | 0.095 | 0.093 |
| jetson_trt_fp32 | 0.046 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| jetson_trt_int8 | 0.500 | 0.500 | 0.500 | 0.497 | 0.477 | 0.298 |
| jetson_trt_tf32 | 0.499 | 0.489 | 0.391 | 0.058 | 0.000 | 0.000 |
| mac_ort_coreml | 0.047 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mac_ort_cpu | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
