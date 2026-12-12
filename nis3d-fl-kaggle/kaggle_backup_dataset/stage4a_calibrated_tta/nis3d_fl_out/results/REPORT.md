# NIS3D Federated Learning Report (CALIBRATE_SAVED)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                 | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:--------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Centralized_TTA_Cal | Drosophila_1  | in-image | 0.696352 | 0.543096 |   0.970105 | 0.837755 | 0.33856  |    1608 |               0 |            911 |         880 |  728 |     78.7 |
| Centralized_TTA_Cal | Drosophila_2  | in-image | 0.796232 | 0.678209 |   0.963986 | 0.812664 | 0.464423 |     395 |               0 |            278 |         268 |  127 |     78.9 |
| Centralized_TTA_Cal | MusMusculus_1 | in-image | 0.765094 | 0.663469 |   0.903483 | 0.707047 | 0.350783 |    2072 |             763 |            997 |         888 |  421 |     91.9 |
| Centralized_TTA_Cal | MusMusculus_2 | in-image | 0.790514 | 0.822737 |   0.760719 | 0.587446 | 0.356042 |     598 |             116 |            542 |         403 |   79 |     40.7 |
| Centralized_TTA_Cal | Zebrafish_1   | in-image | 0.929179 | 0.887986 |   0.97438  | 0.633104 | 0.545622 |   10658 |              86 |           9887 |        9451 | 1121 |    216.5 |
| Centralized_TTA_Cal | Zebrafish_2   | in-image | 0.843182 | 0.931614 |   0.770083 | 0.625962 | 0.397824 |    2001 |              77 |           2533 |        1810 |  114 |     20.6 |
| LocalOnly_TTA_Cal   | Zebrafish_1   | in-image | 0.939679 | 0.907809 |   0.973868 | 0.626907 | 0.557389 |   10424 |              75 |           9887 |        9447 |  902 |    207.3 |
| LocalOnly_TTA_Cal   | Zebrafish_2   | in-image | 0.876352 | 0.927464 |   0.830579 | 0.638404 | 0.439967 |    2173 |              85 |           2533 |        1957 |  131 |     19.5 |
| LocalOnly_TTA_Cal   | Drosophila_1  | in-image | 0.886152 | 0.837379 |   0.940957 | 0.8188   | 0.583425 |    1015 |               0 |            911 |         852 |  163 |     76.3 |
| LocalOnly_TTA_Cal   | Drosophila_2  | in-image | 0.728004 | 0.579659 |   0.978391 | 0.77249  | 0.369151 |     469 |               0 |            278 |         272 |  197 |     77.3 |
| LocalOnly_TTA_Cal   | MusMusculus_1 | in-image | 0.645566 | 0.49901  |   0.914006 | 0.657085 | 0.219892 |    2644 |             900 |            997 |         901 |  843 |     89.2 |
| LocalOnly_TTA_Cal   | MusMusculus_2 | in-image | 0.758412 | 0.738532 |   0.779391 | 0.463394 | 0.266624 |     681 |             133 |            542 |         415 |  133 |     39.9 |