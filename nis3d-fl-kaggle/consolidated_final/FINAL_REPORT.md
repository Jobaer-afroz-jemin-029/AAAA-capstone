# NIS3D Final Consolidated Benchmark Report (Stages 1-6D, Zero-Leakage)

## Setup & Scientific Integrity
- **Dataset**: NIS3D (`in-image` official split: train on `in-image/train`, evaluate on unseen `in-image/test`).
- **Preprocessing**: `Zebrafish_1` (`2.5 x 0.43 x 0.43 um`) resampled to `1.0 um` isotropic; volume-level `1-99` percentile normalization.
- **Masking Integrity**: Background (`conf==0`) kept in training (`weight=1.0`); undefined masks (`conf==1`) excluded in loss (`weight=0.0`) and evaluation (`>50%` overlap rule). Zero test-time GT/conf masking.
- **Base Models (Stages 1-5B)**: `NIS3D_ResUNet3D` (`base_c=24`, `InstanceNorm3d`, 3 heads: Foreground + Boundary + Padded EDT Center Distance) + Gaussian sliding window + Watershed.
- **Stage 4A Upgrade (`CALIBRATE_SAVED`)**: 4-flip Test-Time Augmentation (`TTA`) + zero-leakage `in-image/train`-calibrated Watershed post-processing.
- **Stage 4B Upgrade (`FEDPER_EQUAL`)**: 3 Non-IID species clients with Equal `1/3` Weighting + Personalized Species Decoder (`FedPer`), `mu=0.005`, Rounds 1-10.
- **Stage 5A Upgrade (`ENSEMBLE_FAST`)**: Zero-retrain per-volume `in-image/train`-selected `Local + Centralized` probability ensemble (`alpha_local`) + TTA.
- **Stage 5B Upgrade (`FEDPER_WARMSTART`)**: Warm-started from Stage 4B R10 for Rounds 11-14 (`lr=3e-4` cosine decay) + TTA + Train-Calibrated Watershed.
- **Stage 6A (`UPGRADED_CENT_32CH`)**: Higher-capacity `base_c=32` + `BALANCED_SAMPLING` across species + `BND_LOSS_W=1.5 / DIST_LOSS_W=2.5` + `4-Flip TTA` + train-calibrated Watershed.
- **Stage 6B (`UPGRADED_LOCAL_32CH`)**: Higher-capacity `base_c=32` per-species specialists + `4-Flip TTA` + train-calibrated Watershed.
- **Stage 6C (`FEDPER_32CH`)**: Shared `32ch` Encoder + Personalized Species Decoder (`FedPer` Equal `1/3` weight, `12R x 2E`) + `4-Flip TTA` + train-calibrated Watershed.
- **Stage 6D (`ENSEMBLE_V2_32CH`)**: Train-calibrated 3-way simplex ensemble `(w_cent32, w_loc32, w_fed32)` + `4-Flip TTA` on unseen `in-image/test`.

## Mean Metrics Across All 6 Volumes
```
                       Method  Mean_W_F1  Mean_W_Prec  Mean_W_Recall  Mean_W_IoU  Mean_W_SEG
         Ensemble_V2_32ch_TTA     0.8694       0.8449         0.9026      0.6830      0.4905
     Centralized_32ch_TTA_Cal     0.8694       0.8449         0.9034      0.6770      0.4895
       LocalOnly_32ch_TTA_Cal     0.8458       0.7878         0.9156      0.6667      0.4438
Federated_FEDPER_32ch_TTA_Cal     0.8315       0.7902         0.8921      0.6497      0.4312
            Ensemble_Fast_TTA     0.8291       0.7891         0.8903      0.6783      0.4299
            LocalOnly_TTA_Cal     0.8057       0.7483         0.9029      0.6628      0.4061
          Centralized_TTA_Cal     0.8034       0.7545         0.8905      0.7007      0.4089
     Federated_FEDPER_R14_Cal     0.7995       0.7351         0.8990      0.6867      0.3981
   Federated_FEDPER_Equal_Cal     0.7780       0.7018         0.9044      0.6621      0.3643
        LocalOnly_SameSpecies     0.7667       0.6776         0.9234      0.6821      0.3728
  Paper_Table3_BestPretrained     0.6648       0.7440         0.6563      0.4293      0.2815
        Centralized_ResUNet3D     0.7022       0.6078         0.9164      0.7050      0.3133
            Federated_FEDPROX     0.5410       0.5090         0.8636      0.5926      0.2078
```

## Per-Volume W-F1 Comparison
```
tag            Ensemble_V2_32ch_TTA  Centralized_32ch_TTA_Cal  LocalOnly_32ch_TTA_Cal  Federated_FEDPER_32ch_TTA_Cal  Ensemble_Fast_TTA  LocalOnly_TTA_Cal  Centralized_TTA_Cal  Federated_FEDPER_R14_Cal  Federated_FEDPER_Equal_Cal  LocalOnly_SameSpecies  Paper_Table3_BestPretrained  Centralized_ResUNet3D  Federated_FEDPROX
volume                                                                                                                                                                                                                                                                                                                             
Zebrafish_1                  0.9386                    0.9356                  0.9393                         0.9310             0.9410             0.9397               0.9292                    0.9256                      0.9291                 0.9257                        0.586                 0.9251             0.9202
Zebrafish_2                  0.8491                    0.8410                  0.8414                         0.8552             0.8408             0.8764               0.8432                    0.8606                      0.8580                 0.8711                        0.661                 0.8394             0.6016
Drosophila_1                 0.8991                    0.8991                  0.8567                         0.8389             0.7894             0.8862               0.6964                    0.7770                      0.7086                 0.8384                        0.924                 0.6624             0.4976
Drosophila_2                 0.8966                    0.9118                  0.8686                         0.7706             0.8400             0.7280               0.7962                    0.7010                      0.7670                 0.6823                        0.684                 0.5479             0.1924
MusMusculus_1                0.7960                    0.7917                  0.7711                         0.8060             0.7745             0.6456               0.7651                    0.7815                      0.6956                 0.6241                        0.594                 0.5839             0.5489
MusMusculus_2                0.8374                    0.8374                  0.7980                         0.7873             0.7892             0.7584               0.7905                    0.7512                      0.7094                 0.6587                        0.540                 0.6546             0.4851
```

## Per-Volume W-SEG Comparison
```
tag            Ensemble_V2_32ch_TTA  Centralized_32ch_TTA_Cal  LocalOnly_32ch_TTA_Cal  Federated_FEDPER_32ch_TTA_Cal  Ensemble_Fast_TTA  LocalOnly_TTA_Cal  Centralized_TTA_Cal  Federated_FEDPER_R14_Cal  Federated_FEDPER_Equal_Cal  LocalOnly_SameSpecies  Paper_Table3_BestPretrained  Centralized_ResUNet3D  Federated_FEDPROX
volume                                                                                                                                                                                                                                                                                                                             
Zebrafish_1                  0.5669                    0.5463                  0.5750                         0.5706             0.5590             0.5574               0.5456                    0.5063                      0.5085                 0.5389                        0.192                 0.5412             0.5412
Zebrafish_2                  0.4144                    0.3898                  0.4065                         0.4373             0.3882             0.4400               0.3978                    0.4359                      0.4328                 0.4334                        0.237                 0.3964             0.2255
Drosophila_1                 0.6359                    0.6359                  0.4670                         0.4387             0.4499             0.5834               0.3386                    0.4277                      0.3414                 0.5043                        0.586                 0.3027             0.1353
Drosophila_2                 0.5661                    0.5829                  0.5246                         0.4202             0.5180             0.3692               0.4644                    0.3428                      0.3664                 0.3249                        0.325                 0.2057             0.0353
MusMusculus_1                0.3715                    0.3938                  0.3424                         0.3890             0.3381             0.2199               0.3508                    0.3645                      0.2698                 0.2070                        0.191                 0.1943             0.1713
MusMusculus_2                0.3884                    0.3884                  0.3475                         0.3311             0.3261             0.2666               0.3560                    0.3113                      0.2672                 0.2279                        0.158                 0.2395             0.1385
```