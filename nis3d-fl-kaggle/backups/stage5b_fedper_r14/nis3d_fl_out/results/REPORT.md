# NIS3D Federated Learning Report (FEDPER_WARMSTART)

- Split scheme: `in-image`
- FL strategy: `fedper` (mu=0.005), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                      | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:-------------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Federated_FEDPER_R14_Cal | Zebrafish_1   | in-image | 0.925632 | 0.876359 |   0.980776 | 0.589351 | 0.506294 |   10893 |              87 |           9887 |        9544 | 1262 |    163.1 |
| Federated_FEDPER_R14_Cal | Zebrafish_2   | in-image | 0.860552 | 0.902121 |   0.822645 | 0.675446 | 0.435879 |    2220 |              89 |           2533 |        1951 |  180 |      8.8 |
| Federated_FEDPER_R14_Cal | Drosophila_1  | in-image | 0.776961 | 0.64896  |   0.967862 | 0.819123 | 0.427674 |    1345 |               0 |            911 |         878 |  467 |     56.2 |
| Federated_FEDPER_R14_Cal | Drosophila_2  | in-image | 0.70104  | 0.548475 |   0.971188 | 0.760362 | 0.342774 |     492 |               0 |            278 |         270 |  222 |     53.2 |
| Federated_FEDPER_R14_Cal | MusMusculus_1 | in-image | 0.781542 | 0.703661 |   0.87881  | 0.699791 | 0.364464 |    1889 |             686 |            997 |         863 |  340 |     65   |
| Federated_FEDPER_R14_Cal | MusMusculus_2 | in-image | 0.751177 | 0.731021 |   0.772476 | 0.576133 | 0.311292 |     649 |             102 |            542 |         410 |  137 |     29.2 |