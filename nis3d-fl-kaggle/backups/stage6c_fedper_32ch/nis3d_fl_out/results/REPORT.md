# NIS3D Federated Learning Report (FEDPER_32CH)

- Split scheme: `in-image`
- FL strategy: `fedper` (mu=0.005), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=32, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                           | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:------------------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Federated_FEDPER_32ch_TTA_Cal | Zebrafish_1   | in-image | 0.930952 | 0.891996 |   0.973466 | 0.658441 | 0.570572 |   10598 |              88 |           9887 |        9435 | 1075 |    216.6 |
| Federated_FEDPER_32ch_TTA_Cal | Zebrafish_2   | in-image | 0.855208 | 0.83475  |   0.876694 | 0.692125 | 0.437275 |    2561 |             117 |           2533 |        2094 |  350 |     14   |
| Federated_FEDPER_32ch_TTA_Cal | Drosophila_1  | in-image | 0.838869 | 0.748972 |   0.953288 | 0.689159 | 0.438715 |    1149 |               0 |            911 |         864 |  285 |     75.7 |
| Federated_FEDPER_32ch_TTA_Cal | Drosophila_2  | in-image | 0.770554 | 0.640191 |   0.967587 | 0.689103 | 0.420214 |     420 |               0 |            278 |         269 |  151 |     80.8 |
| Federated_FEDPER_32ch_TTA_Cal | MusMusculus_1 | in-image | 0.806046 | 0.757663 |   0.86103  | 0.684991 | 0.389001 |    1766 |             671 |            997 |         842 |  253 |     93   |
| Federated_FEDPER_32ch_TTA_Cal | MusMusculus_2 | in-image | 0.787306 | 0.86761  |   0.720609 | 0.484607 | 0.33113  |     509 |              77 |            542 |         379 |   53 |     42.1 |