# Per-precision tolerance for the logit gates

Gates: logit replay on 1000 rows, probe logit on 50 pairs. False alarm = mean P(gate fires) on clean engines (all repeats); 'models alarmed' counts models where any repeat fires with p >= 0.5. Detection = mean P(gate fires) over (model, fault) on the same backend and precision. S2 cells use the held-out half only.

| precision | backend | strategy | rel test (median / max) | false alarm replay | false alarm probe | models alarmed | faults n | detection replay | detection probe | faults missed (replay p<0.5) |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | trt | S0 fixed | 1.0e-04 / 1.0e-04 | 0.00 | 0.00 | 0 / 18 | 144 | 0.92 | 0.83 | 10 |
| fp32 | trt | S1 global | 2.4e-05 / 2.4e-05 | 0.00 | 0.00 | 0 / 18 | 144 | 0.93 | 0.83 | 10 |
| fp32 | trt | S2 per-model | 3.9e-06 / 2.2e-05 | 0.03 | 0.02 | 0 / 18 | 144 | 0.93 | 0.83 | 10 |
| fp32 | trt | S3 rebaseline | 1.0e-04 / 1.0e-04 | 0.00 | 0.00 | 0 / 18 | 144 | 0.92 | 0.83 | 10 |
| tf32 | trt | S0 fixed | 1.0e-04 / 1.0e-04 | 1.00 | 1.00 | 18 / 18 | 144 | 1.00 | 1.00 | 0 |
| tf32 | trt | S1 global | 1.9e-02 / 1.9e-02 | 0.00 | 0.00 | 0 / 18 | 144 | 0.76 | 0.79 | 34 |
| tf32 | trt | S2 per-model | 6.4e-03 / 1.9e-02 | 0.03 | 0.07 | 1 / 18 | 144 | 0.81 | 0.83 | 28 |
| tf32 | trt | S3 rebaseline | 1.0e-04 / 1.0e-04 | 0.07 | 0.07 | 3 / 18 | 144 | 0.93 | 0.85 | 10 |
| tf32 | ort_cuda | S0 fixed | 1.0e-04 / 1.0e-04 | 1.00 | 1.00 | 18 / 18 | 144 | 1.00 | 1.00 | 0 |
| tf32 | ort_cuda | S1 global | 1.9e-02 / 1.9e-02 | 0.00 | 0.00 | 0 / 18 | 144 | 0.76 | 0.79 | 34 |
| tf32 | ort_cuda | S2 per-model | 4.2e-03 / 1.9e-02 | 0.01 | 0.06 | 0 / 18 | 144 | 0.82 | 0.82 | 27 |
| tf32 | ort_cuda | S3 rebaseline | 1.0e-04 / 1.0e-04 | 0.00 | 0.00 | 0 / 18 | 144 | 0.93 | 0.83 | 10 |
| fp16 | trt | S0 fixed | 1.0e-04 / 1.0e-04 | 0.59 | 0.59 | 12 / 18 | 144 | 0.96 | 0.97 | 5 |
| fp16 | trt | S1 global | 8.4e+00 / 8.4e+00 | 0.09 | 0.10 | 3 / 18 | 144 | 0.19 | 0.84 | 118 |
| fp16 | trt | S2 per-model | 8.8e-03 / 8.4e+00 | 0.11 | 0.18 | 3 / 18 | 144 | 0.81 | 0.88 | 27 |
| fp16 | trt | S3 rebaseline | 1.0e-04 / 1.0e-04 | 0.26 | 0.22 | 7 / 18 | 144 | 0.92 | 0.85 | 11 |
| int8 | trt | S0 fixed | 1.0e-04 / 1.0e-04 | 1.00 | 1.00 | 18 / 18 | 144 | 1.00 | 1.00 | 0 |
| int8 | trt | S1 global | 1.5e+01 / 1.5e+01 | 0.00 | 0.04 | 1 / 18 | 144 | 0.08 | 0.13 | 132 |
| int8 | trt | S2 per-model | 4.1e+00 / 1.5e+01 | 0.01 | 0.04 | 0 / 18 | 144 | 0.15 | 0.41 | 125 |
| int8 | trt | S3 rebaseline | 1.0e-04 / 1.0e-04 | 0.04 | 0.04 | 1 / 18 | 144 | 0.95 | 0.91 | 7 |

Clean engines with non-finite outputs (any repeat; these fail every strategy):

- cicids2017_mlp_s0 fp16: 976047 non-finite values
- cicids2017_mlp_s1 fp16: 325349 non-finite values
- cicids2017_mlp_s2 fp16: 325349 non-finite values

## Detection by fault (logit replay, mean over models)

| precision | backend | fault | S0 fixed | S1 global | S2 per-model | S3 rebaseline |
|---|---|---|---|---|---|---|
| fp16 | trt | act_clip_p999 | 1.00 | 0.34 | 1.00 | 0.89 |
| fp16 | trt | bias_flip_rare_unit | 0.89 | 0.23 | 0.77 | 0.89 |
| fp16 | trt | clamp_feature_p99 | 0.97 | 0.01 | 0.51 | 0.90 |
| fp16 | trt | dead_common_unit | 1.00 | 0.06 | 0.89 | 1.00 |
| fp16 | trt | dead_rare_unit | 0.99 | 0.13 | 0.93 | 0.99 |
| fp16 | trt | drop_sparse_feature | 0.84 | 0.02 | 0.60 | 0.68 |
| fp16 | trt | scaler_shift | 1.00 | 0.00 | 0.89 | 1.00 |
| fp16 | trt | swap_correlated | 0.99 | 0.70 | 0.91 | 0.99 |
| fp32 | trt | act_clip_p999 | 1.00 | 1.00 | 1.00 | 1.00 |
| fp32 | trt | bias_flip_rare_unit | 0.78 | 0.78 | 0.79 | 0.78 |
| fp32 | trt | clamp_feature_p99 | 0.95 | 0.98 | 0.97 | 0.95 |
| fp32 | trt | dead_common_unit | 1.00 | 1.00 | 1.00 | 1.00 |
| fp32 | trt | dead_rare_unit | 0.99 | 0.99 | 0.99 | 0.99 |
| fp32 | trt | drop_sparse_feature | 0.68 | 0.68 | 0.70 | 0.68 |
| fp32 | trt | scaler_shift | 1.00 | 1.00 | 1.00 | 1.00 |
| fp32 | trt | swap_correlated | 0.99 | 1.00 | 1.00 | 0.99 |
| int8 | trt | act_clip_p999 | 1.00 | 0.00 | 0.14 | 1.00 |
| int8 | trt | bias_flip_rare_unit | 1.00 | 0.00 | 0.01 | 0.78 |
| int8 | trt | clamp_feature_p99 | 1.00 | 0.00 | 0.04 | 0.84 |
| int8 | trt | dead_common_unit | 1.00 | 0.00 | 0.04 | 1.00 |
| int8 | trt | dead_rare_unit | 1.00 | 0.00 | 0.09 | 1.00 |
| int8 | trt | drop_sparse_feature | 1.00 | 0.01 | 0.04 | 1.00 |
| int8 | trt | scaler_shift | 1.00 | 0.00 | 0.11 | 1.00 |
| int8 | trt | swap_correlated | 1.00 | 0.65 | 0.72 | 0.95 |
| tf32 | ort_cuda | act_clip_p999 | 1.00 | 0.98 | 0.99 | 1.00 |
| tf32 | ort_cuda | bias_flip_rare_unit | 1.00 | 0.51 | 0.68 | 0.78 |
| tf32 | ort_cuda | clamp_feature_p99 | 1.00 | 0.26 | 0.45 | 0.96 |
| tf32 | ort_cuda | dead_common_unit | 1.00 | 1.00 | 1.00 | 1.00 |
| tf32 | ort_cuda | dead_rare_unit | 1.00 | 0.95 | 0.99 | 0.99 |
| tf32 | ort_cuda | drop_sparse_feature | 1.00 | 0.68 | 0.69 | 0.68 |
| tf32 | ort_cuda | scaler_shift | 1.00 | 1.00 | 1.00 | 1.00 |
| tf32 | ort_cuda | swap_correlated | 1.00 | 0.69 | 0.77 | 1.00 |
| tf32 | trt | act_clip_p999 | 1.00 | 0.98 | 0.99 | 1.00 |
| tf32 | trt | bias_flip_rare_unit | 1.00 | 0.51 | 0.65 | 0.78 |
| tf32 | trt | clamp_feature_p99 | 1.00 | 0.25 | 0.42 | 0.96 |
| tf32 | trt | dead_common_unit | 1.00 | 1.00 | 1.00 | 1.00 |
| tf32 | trt | dead_rare_unit | 1.00 | 0.95 | 0.98 | 0.99 |
| tf32 | trt | drop_sparse_feature | 1.00 | 0.68 | 0.69 | 0.68 |
| tf32 | trt | scaler_shift | 1.00 | 1.00 | 1.00 | 1.00 |
| tf32 | trt | swap_correlated | 1.00 | 0.69 | 0.77 | 1.00 |
