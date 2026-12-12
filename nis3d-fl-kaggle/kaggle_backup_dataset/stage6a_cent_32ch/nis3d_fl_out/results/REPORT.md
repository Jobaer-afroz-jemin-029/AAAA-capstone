# NIS3D Federated Learning Report (UPGRADED_CENT_32CH)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=32, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                      | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:-------------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| Centralized_32ch_TTA_Cal | Drosophila_1  | in-image | 0.899063 | 0.838835 |   0.96861  | 0.844805 | 0.635894 |    1045 |               0 |            911 |         879 |  166 |     77.7 |
| Centralized_32ch_TTA_Cal | Drosophila_2  | in-image | 0.911765 | 0.862032 |   0.967587 | 0.719863 | 0.582904 |     312 |               0 |            278 |         269 |   43 |     79   |
| Centralized_32ch_TTA_Cal | MusMusculus_1 | in-image | 0.791687 | 0.707631 |   0.898403 | 0.719689 | 0.39378  |    2026 |             802 |            997 |         883 |  341 |     92.3 |
| Centralized_32ch_TTA_Cal | MusMusculus_2 | in-image | 0.837386 | 0.929174 |   0.762102 | 0.54289  | 0.388395 |     533 |             102 |            542 |         403 |   28 |     41.2 |
| Centralized_32ch_TTA_Cal | Zebrafish_1   | in-image | 0.935645 | 0.911853 |   0.960711 | 0.615018 | 0.546253 |   10207 |              75 |           9887 |        9285 |  847 |    212.2 |
| Centralized_32ch_TTA_Cal | Zebrafish_2   | in-image | 0.841037 | 0.820038 |   0.86314  | 0.619571 | 0.389842 |    2539 |             106 |           2533 |        2051 |  382 |     14.2 |