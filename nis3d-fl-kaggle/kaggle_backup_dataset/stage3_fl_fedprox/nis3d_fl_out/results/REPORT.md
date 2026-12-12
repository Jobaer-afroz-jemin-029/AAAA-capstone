# NIS3D Federated Learning Report (FL_ONLY)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag               | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |     W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|----------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Federated_FEDPROX | Drosophila_1  | in-image | 0.497581 | 0.333418 |   0.980194 | 0.649633 | 0.135303  |    2638 |               0 |            911 |         890 | 1748 |     42   |
| Federated_FEDPROX | Drosophila_2  | in-image | 0.192375 | 0.106465 |   0.996399 | 0.506338 | 0.0352647 |    2599 |               0 |            278 |         277 | 2322 |     43.8 |
| Federated_FEDPROX | MusMusculus_1 | in-image | 0.548909 | 0.385314 |   0.953919 | 0.711343 | 0.171259  |    3742 |            1400 |            997 |         944 | 1398 |     55.9 |
| Federated_FEDPROX | MusMusculus_2 | in-image | 0.485121 | 0.332564 |   0.896266 | 0.548205 | 0.138493  |    1588 |             243 |            542 |         478 |  867 |     25   |
| Federated_FEDPROX | Zebrafish_1   | in-image | 0.920183 | 0.920553 |   0.919813 | 0.608937 | 0.541181  |    9609 |              70 |           9887 |        8815 |  724 |    142.7 |
| Federated_FEDPROX | Zebrafish_2   | in-image | 0.601578 | 0.975528 |   0.434876 | 0.531165 | 0.225492  |    1076 |              42 |           2533 |        1012 |   22 |     12.6 |