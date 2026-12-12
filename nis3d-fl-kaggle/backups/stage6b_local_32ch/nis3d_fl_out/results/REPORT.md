# NIS3D Federated Learning Report (UPGRADED_LOCAL_32CH)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=32, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                    | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:-----------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| LocalOnly_32ch_TTA_Cal | Zebrafish_1   | in-image | 0.93931  | 0.913915 |   0.966156 | 0.644264 | 0.575013 |   10244 |              77 |           9887 |        9337 |  830 |    235.2 |
| LocalOnly_32ch_TTA_Cal | Zebrafish_2   | in-image | 0.841397 | 0.799227 |   0.888264 | 0.65973  | 0.406493 |    2693 |             118 |           2533 |        2125 |  450 |     15.4 |
| LocalOnly_32ch_TTA_Cal | Drosophila_1  | in-image | 0.856669 | 0.769574 |   0.965994 | 0.703864 | 0.466955 |    1134 |               0 |            911 |         876 |  258 |     82.3 |
| LocalOnly_32ch_TTA_Cal | Drosophila_2  | in-image | 0.868578 | 0.790354 |   0.963986 | 0.729205 | 0.524578 |     339 |               0 |            278 |         268 |   71 |     83.2 |
| LocalOnly_32ch_TTA_Cal | MusMusculus_1 | in-image | 0.771104 | 0.690278 |   0.873367 | 0.67978  | 0.342406 |    1966 |             751 |            997 |         855 |  360 |     97.9 |
| LocalOnly_32ch_TTA_Cal | MusMusculus_2 | in-image | 0.79802  | 0.763258 |   0.8361   | 0.583087 | 0.347545 |     699 |             129 |            542 |         445 |  125 |     43.1 |