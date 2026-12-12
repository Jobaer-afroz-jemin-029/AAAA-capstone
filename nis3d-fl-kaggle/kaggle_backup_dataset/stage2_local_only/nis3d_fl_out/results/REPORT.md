# NIS3D Federated Learning Report (LOCAL_ONLY)

- Split scheme: `in-image`
- FL strategy: `fedprox` (mu=0.01), Partition: `by_species`
- Architecture: `NIS3D_ResUNet3D` (base_c=24, InstanceNorm3d, Foreground+Boundary+Distance)
- Integrity checks: `conf==0` background kept (`weight=1.0`), `conf==1` excluded (`weight=0.0`), zero test-time GT/conf masking, `Zebrafish_1` resampled to `1.0 um` isotropic, exact `nis3d_metrics.py` Eq. 1-5.

## Results
| tag                   | volume        | split    |     W_F1 |   W_Prec |   W_Recall |    W_IoU |    W_SEG |   n_det |   n_det_ignored |   n_gt_defined |   n_matched |   FP |   time_s |
|:----------------------|:--------------|:---------|---------:|---------:|-----------:|---------:|---------:|--------:|----------------:|---------------:|------------:|-----:|---------:|
| LocalOnly_SameSpecies | Zebrafish_1   | in-image | 0.925687 | 0.877657 |   0.979277 | 0.629381 | 0.538948 |   10854 |              87 |           9887 |        9522 | 1245 |    144.7 |
| LocalOnly_SameSpecies | Zebrafish_2   | in-image | 0.87113  | 0.919083 |   0.827934 | 0.643008 | 0.433417 |    2189 |              87 |           2533 |        1955 |  147 |     13.5 |
| LocalOnly_SameSpecies | Drosophila_1  | in-image | 0.838394 | 0.744348 |   0.959641 | 0.819851 | 0.504314 |    1164 |               0 |            911 |         870 |  294 |     44   |
| LocalOnly_SameSpecies | Drosophila_2  | in-image | 0.682294 | 0.523779 |   0.978391 | 0.785588 | 0.324949 |     519 |               0 |            278 |         272 |  247 |     42.1 |
| LocalOnly_SameSpecies | MusMusculus_1 | in-image | 0.624065 | 0.471373 |   0.923077 | 0.657654 | 0.207017 |    2847 |             986 |            997 |         910 |  951 |     54.2 |
| LocalOnly_SameSpecies | MusMusculus_2 | in-image | 0.658658 | 0.529165 |   0.872061 | 0.557075 | 0.227882 |    1064 |             225 |            542 |         465 |  374 |     23.7 |