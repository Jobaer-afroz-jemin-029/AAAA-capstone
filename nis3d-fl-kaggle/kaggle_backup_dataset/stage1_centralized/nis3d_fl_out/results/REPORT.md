# NIS3D Federated Learning Report (CENTRALIZED_ONLY)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                   | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:----------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Centralized_ResUNet3D | Drosophila_1  | in-image | 0.66244  | 0.501344 |   0.976084 | 0.84157  | 0.302727 |    1752 |               0 |            911 |         886 |  866 |     43.8 |
| Centralized_ResUNet3D | Drosophila_2  | in-image | 0.54789  | 0.379935 |   0.981993 | 0.821116 | 0.205654 |     718 |               0 |            278 |         273 |  445 |     42   |
| Centralized_ResUNet3D | MusMusculus_1 | in-image | 0.583937 | 0.421315 |   0.951016 | 0.711581 | 0.194348 |    3382 |            1241 |            997 |         941 | 1200 |     54.8 |
| Centralized_ResUNet3D | MusMusculus_2 | in-image | 0.654594 | 0.532265 |   0.849931 | 0.588877 | 0.239524 |    1029 |             215 |            542 |         454 |  360 |     23.8 |
| Centralized_ResUNet3D | Zebrafish_1   | in-image | 0.925146 | 0.878836 |   0.976609 | 0.63597  | 0.541221 |   10799 |              87 |           9887 |        9484 | 1228 |    140.6 |
| Centralized_ResUNet3D | Zebrafish_2   | in-image | 0.839367 | 0.933252 |   0.762645 | 0.631104 | 0.396427 |    1990 |              83 |           2533 |        1797 |  110 |     13   |