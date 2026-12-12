# NIS3D Federated Learning Report (FEDPER_EQUAL)

- Split scheme: `in-image`
- FL strategy: `fedper` (mu=0.005), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                        | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:---------------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Federated_FEDPER_Equal_Cal | Zebrafish_1   | in-image | 0.929144 | 0.886169 |   0.976499 | 0.581849 | 0.508453 |   10706 |              86 |           9887 |        9476 | 1144 |    203.8 |
| Federated_FEDPER_Equal_Cal | Zebrafish_2   | in-image | 0.858041 | 0.939257 |   0.789752 | 0.670737 | 0.432798 |    2036 |              77 |           2533 |        1856 |  103 |     19.3 |
| Federated_FEDPER_Equal_Cal | Drosophila_1  | in-image | 0.708644 | 0.556361 |   0.97571  | 0.809391 | 0.341445 |    1579 |               0 |            911 |         885 |  694 |     72.6 |
| Federated_FEDPER_Equal_Cal | Drosophila_2  | in-image | 0.767018 | 0.638468 |   0.960384 | 0.66414  | 0.366377 |     418 |               0 |            278 |         267 |  151 |     74.5 |
| Federated_FEDPER_Equal_Cal | MusMusculus_1 | in-image | 0.695567 | 0.564735 |   0.905298 | 0.688141 | 0.269764 |    2406 |             874 |            997 |         891 |  641 |     86.9 |
| Federated_FEDPER_Equal_Cal | MusMusculus_2 | in-image | 0.709407 | 0.625793 |   0.818811 | 0.558276 | 0.267193 |     823 |             151 |            542 |         436 |  236 |     39.3 |