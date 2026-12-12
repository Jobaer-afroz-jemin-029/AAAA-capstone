# NIS3D Federated Learning Report (SMOKE_TEST)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                          | volume      | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |     W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:-----------------------------|:------------|:---------|---------:|---------:|-----------:|---------:|----------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Centralized_ResUNet3D        | Zebrafish_2 | in-image | 0.472312 | 0.949102 |   0.31438  | 0.554454 | 0.133251  |     792 |              21 |           2533 |         737 |   34 |     16.5 |
| LocalOnly_Client_Zebrafish   | Zebrafish_2 | in-image | 0.61514  | 0.981528 |   0.447934 | 0.563431 | 0.200884  |    1079 |              27 |           2533 |        1035 |   17 |     15.1 |
| LocalOnly_Client_Drosophila  | Zebrafish_2 | in-image | 0.215389 | 0.97992  |   0.120992 | 0.485564 | 0.0333719 |     289 |               2 |           2533 |         282 |    5 |     14.8 |
| LocalOnly_Client_MusMusculus | Zebrafish_2 | in-image | 0.16898  | 0.968858 |   0.092562 | 0.532947 | 0.0269096 |     222 |               1 |           2533 |         215 |    6 |     14.7 |
| Federated_FEDPROX            | Zebrafish_2 | in-image | 0.555121 | 0.978706 |   0.387438 | 0.615567 | 0.18207   |     954 |              28 |           2533 |         909 |   17 |     14.2 |