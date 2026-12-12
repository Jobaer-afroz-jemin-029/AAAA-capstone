# NIS3D Federated Learning Report (ENSEMBLE_FAST)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag               | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Ensemble_Fast_TTA | Drosophila_1  | in-image | 0.789434 | 0.664792 |   0.971599 | 0.833454 | 0.449867 |    1318 |               0 |            911 |         881 |  437 |     80.1 |
| Ensemble_Fast_TTA | Drosophila_2  | in-image | 0.839958 | 0.744208 |   0.963986 | 0.796381 | 0.518023 |     360 |               0 |            278 |         268 |   92 |     81.2 |
| Ensemble_Fast_TTA | MusMusculus_1 | in-image | 0.77449  | 0.686781 |   0.887881 | 0.669987 | 0.338085 |    1957 |             715 |            997 |         870 |  372 |     96.1 |
| Ensemble_Fast_TTA | MusMusculus_2 | in-image | 0.789197 | 0.862295 |   0.727524 | 0.515765 | 0.326074 |     549 |             108 |            542 |         385 |   56 |     40.3 |
| Ensemble_Fast_TTA | Zebrafish_1   | in-image | 0.940998 | 0.909891 |   0.974306 | 0.62784  | 0.559018 |   10402 |              78 |           9887 |        9444 |  880 |    219.7 |
| Ensemble_Fast_TTA | Zebrafish_2   | in-image | 0.840807 | 0.866386 |   0.816694 | 0.626076 | 0.388184 |    2286 |              95 |           2533 |        1937 |  254 |     13.2 |