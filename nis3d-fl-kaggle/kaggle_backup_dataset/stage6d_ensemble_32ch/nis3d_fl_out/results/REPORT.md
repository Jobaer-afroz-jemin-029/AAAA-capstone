# NIS3D Federated Learning Report (ENSEMBLE_V2_32CH)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=32, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                  | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:---------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Ensemble_V2_32ch_TTA | Drosophila_1  | in-image | 0.899063 | 0.838835 |   0.96861  | 0.844805 | 0.635894 |    1045 |               0 |            911 |         879 |  166 |     81.4 |
| Ensemble_V2_32ch_TTA | Drosophila_2  | in-image | 0.896552 | 0.835233 |   0.967587 | 0.735894 | 0.566055 |     322 |               0 |            278 |         269 |   53 |    143   |
| Ensemble_V2_32ch_TTA | MusMusculus_1 | in-image | 0.795972 | 0.730164 |   0.874819 | 0.682198 | 0.371509 |    1841 |             687 |            997 |         857 |  297 |    159.9 |
| Ensemble_V2_32ch_TTA | MusMusculus_2 | in-image | 0.837386 | 0.929174 |   0.762102 | 0.54289  | 0.388395 |     533 |             102 |            542 |         403 |   28 |     45.6 |
| Ensemble_V2_32ch_TTA | Zebrafish_1   | in-image | 0.938608 | 0.910867 |   0.968093 | 0.637221 | 0.566948 |   10301 |              79 |           9887 |        9358 |  864 |    450.6 |
| Ensemble_V2_32ch_TTA | Zebrafish_2   | in-image | 0.849093 | 0.825375 |   0.874215 | 0.654694 | 0.414437 |    2566 |             111 |           2533 |        2082 |  373 |     27   |