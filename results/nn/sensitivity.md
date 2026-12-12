# Gate sensitivity and impact (NN study)

450 subjects; 227 change at least one test verdict or emit a non-finite value; 126 are clean FP32 runtimes (false-alarm check). TAU (label gates) = REL (logit gates) = t.

## False alarms on clean FP32 runtimes

Clean subjects that some gate fails with probability > 0 at its largest budget.

| t | label replay @5000 | logit replay @5000 | probe label @50 | probe logit @50 |
|---|---|---|---|---|
| 1e-05 | 0 / 126 | 23 / 126 | 0 / 126 | 0 / 126 |
| 3e-05 | 0 / 126 | 0 / 126 | 0 / 126 | 0 / 126 |
| 0.0001 | 0 / 126 | 0 / 126 | 0 / 126 | 0 / 126 |
| 0.0003 | 0 / 126 | 0 / 126 | 0 / 126 | 0 / 126 |
| 0.001 | 0 / 126 | 0 / 126 | 0 / 126 | 0 / 126 |

## Misses among subjects that change a verdict

Missed = detection probability below the level.

### Detection probability >= 0.5

| gate | t=1e-05 | t=3e-05 | t=0.0001 | t=0.0003 | t=0.001 |
|---|---|---|---|---|---|
| label replay @1000 | 111 / 227 | 111 / 227 | 111 / 227 | 111 / 227 | 111 / 227 |
| logit replay @100 | 6 / 227 | 7 / 227 | 9 / 227 | 10 / 227 | 33 / 227 |
| logit replay @1000 | 0 / 227 | 0 / 227 | 0 / 227 | 0 / 227 | 0 / 227 |
| probe logit @10 pairs | 16 / 227 | 16 / 227 | 16 / 227 | 17 / 227 | 28 / 227 |
| probe logit @50 pairs | 13 / 227 | 13 / 227 | 13 / 227 | 13 / 227 | 13 / 227 |
| logit @100 + probe @10 | 0 / 227 | 0 / 227 | 0 / 227 | 1 / 227 | 5 / 227 |
| logit @1000 + probe @50 | 0 / 227 | 0 / 227 | 0 / 227 | 0 / 227 | 0 / 227 |

### Detection probability >= 0.95

| gate | t=1e-05 | t=3e-05 | t=0.0001 | t=0.0003 | t=0.001 |
|---|---|---|---|---|---|
| label replay @1000 | 129 / 227 | 129 / 227 | 129 / 227 | 129 / 227 | 129 / 227 |
| logit replay @100 | 26 / 227 | 26 / 227 | 26 / 227 | 26 / 227 | 55 / 227 |
| logit replay @1000 | 6 / 227 | 6 / 227 | 6 / 227 | 6 / 227 | 14 / 227 |
| probe logit @10 pairs | 23 / 227 | 23 / 227 | 23 / 227 | 23 / 227 | 37 / 227 |
| probe logit @50 pairs | 15 / 227 | 15 / 227 | 15 / 227 | 15 / 227 | 22 / 227 |
| logit @100 + probe @10 | 12 / 227 | 13 / 227 | 13 / 227 | 13 / 227 | 26 / 227 |
| logit @1000 + probe @50 | 0 / 227 | 0 / 227 | 0 / 227 | 0 / 227 | 0 / 227 |

Subjects whose every test flip lies at |reference margin| < 0.0001 (no label gate at that tau can fail them on recorded rows): 8 / 227.

## Misses by impact (t = 1e-4)

| impact | n | median |dF1| | label replay @1000 (p<0.5 / p<0.95) | logit replay @100 (p<0.5 / p<0.95) | logit replay @1000 (p<0.5 / p<0.95) | probe logit @10 pairs (p<0.5 / p<0.95) | probe logit @50 pairs (p<0.5 / p<0.95) | logit @100 + probe @10 (p<0.5 / p<0.95) | logit @1000 + probe @50 (p<0.5 / p<0.95) |
|---|---|---|---|---|---|---|---|---|---|
| 1-9 flips | 72 | 0.0000 | 72 / 72 | 5 / 12 | 0 / 5 | 5 / 5 | 5 / 5 | 0 / 4 | 0 / 0 |
| 10-999 flips | 82 | 0.0003 | 39 / 55 | 4 / 14 | 0 / 1 | 10 / 16 | 7 / 9 | 0 / 9 | 0 / 0 |
| >=1000 flips or non-finite | 73 | 0.0172 | 0 / 2 | 0 / 0 | 0 / 0 | 1 / 2 | 1 / 1 | 0 / 0 | 0 / 0 |

Operationally visible (|dF1| >= 0.001 or non-finite): 92 / 227; label replay @1000 misses 2 of them (p<0.5).

## drop_sparse_feature: is the zeroed feature ever nonzero in recorded traffic?

| model | feature | nonzero benign | nonzero attack | test rows |
|---|---|---|---|---|
| cicids2017_cnn_s0 | fwd_psh_flags | 16089 | 824 | 447275 |
| cicids2017_cnn_s1 | fwd_psh_flags | 16089 | 824 | 447275 |
| cicids2017_cnn_s2 | fwd_psh_flags | 16089 | 824 | 447275 |
| cicids2017_mlp_s0 | fwd_psh_flags | 16089 | 824 | 447275 |
| cicids2017_mlp_s1 | fwd_psh_flags | 16089 | 824 | 447275 |
| cicids2017_mlp_s2 | fwd_psh_flags | 16089 | 824 | 447275 |
| ton_iot_cnn_s0 | http_request_body_len | 3 | 0 | 63313 |
| ton_iot_cnn_s1 | http_request_body_len | 3 | 0 | 63313 |
| ton_iot_cnn_s2 | http_request_body_len | 3 | 0 | 63313 |
| ton_iot_mlp_s0 | http_request_body_len | 3 | 0 | 63313 |
| ton_iot_mlp_s1 | http_request_body_len | 3 | 0 | 63313 |
| ton_iot_mlp_s2 | http_request_body_len | 3 | 0 | 63313 |
| unsw_nb15_cnn_s0 | is_ftp_login | 367 | 311 | 82332 |
| unsw_nb15_cnn_s1 | is_ftp_login | 367 | 311 | 82332 |
| unsw_nb15_cnn_s2 | is_ftp_login | 367 | 311 | 82332 |
| unsw_nb15_mlp_s0 | is_ftp_login | 367 | 311 | 82332 |
| unsw_nb15_mlp_s1 | is_ftp_login | 367 | 311 | 82332 |
| unsw_nb15_mlp_s2 | is_ftp_login | 367 | 311 | 82332 |
