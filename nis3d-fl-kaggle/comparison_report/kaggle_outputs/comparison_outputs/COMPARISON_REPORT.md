# NIS3D Complete Comparison Report
Paper Table 3 vs `consolidated-master-notebook-for-nis3d-benchmark` vs Our Clean `NIS3D_ResUNet3D` (Stages 1-6D)

## 1. Grand Mean Leaderboard (All 6 Volumes)
```
        source                      method                                                               Role / Protocol   W_F1  W_Prec  W_Recall  W_IoU  W_SEG
  Paper_Table3                 Paper_Human                                                Upper Bound (Human Annotation) 0.9633  0.9692    0.9577 0.9027 0.8383
Ours_ResUNet3D       Ours_Ensemble_V2_32ch Ours Stage 6D: Train-Cal 3-Way Simplex Ens (32ch Cent+Loc+FedPer, 4-Flip TTA) 0.8694  0.8449    0.9026 0.6830 0.4905
Ours_ResUNet3D       Ours_Centralized_32ch  Ours Stage 6A: 32ch Balanced-Sampling Centralized (Bnd/EDT + 4-Flip TTA+Cal) 0.8694  0.8449    0.9034 0.6770 0.4895
Ours_ResUNet3D         Ours_LocalOnly_32ch         Ours Stage 6B: 32ch Local-Only Specialists (Bnd/EDT + 4-Flip TTA+Cal) 0.8458  0.7878    0.9156 0.6667 0.4438
Ours_ResUNet3D  Ours_Federated_FedPer_32ch  Ours Stage 6C: 32ch FedPer Equal-Wt FL (12R x 2E, Shared Enc + Species Head) 0.8315  0.7902    0.8921 0.6497 0.4312
Ours_ResUNet3D Ours_Ensemble_CentLocal_Cal                Ours Stage 5A: 24ch Zero-Retrain Local+Cent Ensemble + TTA+Cal 0.8291  0.7891    0.8903 0.6783 0.4299
Ours_ResUNet3D      Ours_LocalOnly_TTA_Cal             Ours Stage 4A: 24ch Local-Only + 4-Flip TTA + Train-Cal Watershed 0.8057  0.7483    0.9029 0.6628 0.4061
Ours_ResUNet3D    Ours_Centralized_TTA_Cal                      Ours Stage 4A: 24ch Centralized + 4-Flip TTA + Train-Cal 0.8034  0.7545    0.8905 0.7007 0.4089
Ours_ResUNet3D   Ours_Federated_FedPer_R14                  Ours Stage 5B: 24ch FedPer Equal-Wt R14 Warm-Start + TTA+Cal 0.7995  0.7351    0.8990 0.6867 0.3981
Ours_ResUNet3D       Ours_Federated_FedPer            Ours Stage 4B: 24ch Equal-Wt FedPer R10 (Shared Enc, Species Head) 0.7780  0.7018    0.9044 0.6621 0.3643
Ours_ResUNet3D  Ours_LocalOnly_SameSpecies           Ours Stage 2: 24ch 3D ResUNet Specialist Base (train->test, 0-leak) 0.7667  0.6776    0.9234 0.6821 0.3728
      MasterNB         MasterNB_BestPerVol                       MasterNB: Best-of-4 Pretrained Cherry-Pick (test-tuned) 0.7595  0.7517    0.7778 0.4514 0.2960
  Paper_Table3       Paper_BestAnyBaseline                                  Paper T3: Best Overall (StarDist + 3D Suite) 0.7182  0.8358    0.6623 0.3613 0.2615
      MasterNB           MasterNB_stardist                            MasterNB: StarDist Tuned (in-image/test best-of-N) 0.7076  0.6492    0.7941 0.3846 0.2277
Ours_ResUNet3D  Ours_Centralized_ResUNet3D                    Ours Stage 1: 24ch 1 Universal 3D ResUNet Base (0-leakage) 0.7022  0.6078    0.9164 0.7050 0.3133
  Paper_Table3     Paper_BestPretrainedSup                      Paper T3: Best Pretrained Supervised (StarDist/Cellpose) 0.6648  0.7440    0.6563 0.4293 0.2815
      MasterNB      MasterNB_cellpose_cyto                       MasterNB: Cellpose-cyto Tuned (in-image/test best-of-N) 0.6594  0.6808    0.7889 0.5230 0.2862
  Paper_Table3              Paper_StarDist                                                 Paper T3: StarDist Pretrained 0.6428  0.7487    0.6323 0.4107 0.2725
  Paper_Table3              Paper_3D Suite                                               Paper T3: 3D Suite Unsupervised 0.6375  0.8820    0.5638 0.1863 0.1357
      MasterNB    MasterNB_cellpose_nuclei                     MasterNB: Cellpose-nuclei Tuned (in-image/test best-of-N) 0.6071  0.5764    0.7638 0.3638 0.1664
Ours_ResUNet3D      Ours_Federated_FedProx              Ours Stage 3: 24ch Weighted FedProx Baseline (mu=0.01, 10R x 2E) 0.5410  0.5090    0.8636 0.5926 0.2078
  Paper_Table3       Paper_Cellpose_nuclei                                          Paper T3: Cellpose-nuclei Pretrained 0.4608  0.4130    0.7325 0.3402 0.0930
  Paper_Table3         Paper_Cellpose_cyto                                            Paper T3: Cellpose-cyto Pretrained 0.3847  0.5140    0.5567 0.3940 0.1193
  Paper_Table3                Paper_QCAnet                                                   Paper T3: QCAnet Pretrained 0.3283  0.7365    0.2265 0.4263 0.0898
      MasterNB             MasterNB_qcanet                                        MasterNB: QCAnet Chainer->PyTorch Port 0.2368  0.5424    0.1620 0.3130 0.0569
  Paper_Table3                 Paper_Vaa3D                                                  Paper T3: Vaa3D Unsupervised 0.2208  0.9322    0.1392 0.5060 0.0297
```

## 2. Per-Volume 3-Way Head-to-Head
```
       Volume  Human W-F1  Paper BestSup F1  MasterNB Best F1  Ours EnsV2(6D) F1  Ours Cent32(6A) F1  Ours Loc32(6B) F1  Ours FedPer32(6C) F1  Delta(6D-Master) F1  Paper BestSup SEG  MasterNB Best SEG  Ours EnsV2(6D) SEG  Ours Cent32(6A) SEG  Ours Loc32(6B) SEG  Ours FedPer32(6C) SEG  Delta(6D-Master) SEG
  Zebrafish_1      0.9670            0.5860            0.9230             0.9386              0.9356             0.9393                0.9310               0.0156             0.1920             0.4875              0.5669               0.5463              0.5750                 0.5706                0.0794
  Zebrafish_2      0.8800            0.6610            0.7885             0.8491              0.8410             0.8414                0.8552               0.0606             0.2370             0.2741              0.4144               0.3898              0.4065                 0.4373                0.1404
 Drosophila_1      0.9970            0.9240            0.7747             0.8991              0.8991             0.8567                0.8389               0.1243             0.5860             0.4532              0.6359               0.6359              0.4670                 0.4387                0.1827
 Drosophila_2      0.9960            0.6840            0.6928             0.8966              0.9118             0.8686                0.7706               0.2038             0.3250             0.1523              0.5661               0.5829              0.5246                 0.4202                0.4138
MusMusculus_1      0.9810            0.5940            0.7202             0.7960              0.7917             0.7711                0.8060               0.0758             0.1910             0.2659              0.3715               0.3938              0.3424                 0.3890                0.1056
MusMusculus_2      0.9590            0.5400            0.6580             0.8374              0.8374             0.7980                0.7873               0.1793             0.1580             0.1432              0.3884               0.3884              0.3475                 0.3311                0.2452
MEAN (6 Vols)      0.9633            0.6648            0.7595             0.8694              0.8694             0.8458                0.8315               0.1099             0.2815             0.2960              0.4905               0.4895              0.4438                 0.4312                0.1945
```

## 3. Win / Tie / Loss Scorecards (+/- 0.02)
```
                                   Comparison Metric  Mean_A  Mean_B  Mean_Delta  BEAT (>+0.02)  TIE (|d|<=0.02)  LOSE (<-0.02)
         Ours EnsV2(6D,32ch) vs Paper BestSup   W-F1  0.8694  0.6648      0.2046              5                0              1
         Ours EnsV2(6D,32ch) vs Paper BestSup  W-IoU  0.6830  0.4293      0.2536              6                0              0
         Ours EnsV2(6D,32ch) vs Paper BestSup  W-SEG  0.4905  0.2815      0.2090              6                0              0
        Ours Cent32(6A,32ch) vs Paper BestSup   W-F1  0.8694  0.6648      0.2046              5                0              1
        Ours Cent32(6A,32ch) vs Paper BestSup  W-IoU  0.6770  0.4293      0.2476              6                0              0
        Ours Cent32(6A,32ch) vs Paper BestSup  W-SEG  0.4895  0.2815      0.2080              6                0              0
       Ours Local32(6B,32ch) vs Paper BestSup   W-F1  0.8458  0.6648      0.1810              5                0              1
       Ours Local32(6B,32ch) vs Paper BestSup  W-IoU  0.6667  0.4293      0.2373              5                1              0
       Ours Local32(6B,32ch) vs Paper BestSup  W-SEG  0.4438  0.2815      0.1623              5                0              1
      Ours FedPer32(6C,32ch) vs Paper BestSup   W-F1  0.8315  0.6648      0.1667              5                0              1
      Ours FedPer32(6C,32ch) vs Paper BestSup  W-IoU  0.6497  0.4293      0.2204              5                1              0
      Ours FedPer32(6C,32ch) vs Paper BestSup  W-SEG  0.4312  0.2815      0.1497              5                0              1
   Ours EnsV2(6D,32ch) vs MasterNB BestPerVol   W-F1  0.8694  0.7595      0.1099              5                1              0
   Ours EnsV2(6D,32ch) vs MasterNB BestPerVol  W-IoU  0.6830  0.4514      0.2316              6                0              0
   Ours EnsV2(6D,32ch) vs MasterNB BestPerVol  W-SEG  0.4905  0.2960      0.1945              6                0              0
  Ours Cent32(6A,32ch) vs MasterNB BestPerVol   W-F1  0.8694  0.7595      0.1099              5                1              0
  Ours Cent32(6A,32ch) vs MasterNB BestPerVol  W-IoU  0.6770  0.4514      0.2256              6                0              0
  Ours Cent32(6A,32ch) vs MasterNB BestPerVol  W-SEG  0.4895  0.2960      0.1935              6                0              0
 Ours Local32(6B,32ch) vs MasterNB BestPerVol   W-F1  0.8458  0.7595      0.0863              5                1              0
 Ours Local32(6B,32ch) vs MasterNB BestPerVol  W-IoU  0.6667  0.4514      0.2153              5                0              1
 Ours Local32(6B,32ch) vs MasterNB BestPerVol  W-SEG  0.4438  0.2960      0.1478              5                1              0
Ours FedPer32(6C,32ch) vs MasterNB BestPerVol   W-F1  0.8315  0.7595      0.0720              5                1              0
Ours FedPer32(6C,32ch) vs MasterNB BestPerVol  W-IoU  0.6497  0.4514      0.1983              5                0              1
Ours FedPer32(6C,32ch) vs MasterNB BestPerVol  W-SEG  0.4312  0.2960      0.1351              5                1              0
        ABLAT: Cent 32ch(6A) vs Cent 24ch(4A)   W-F1  0.8694  0.8034      0.0660              4                2              0
        ABLAT: Cent 32ch(6A) vs Cent 24ch(4A)  W-IoU  0.6770  0.7007     -0.0237              0                4              2
        ABLAT: Cent 32ch(6A) vs Cent 24ch(4A)  W-SEG  0.4895  0.4089      0.0806              4                2              0
ABLAT: FedPer 32ch(6C) vs FedPer 24ch R14(5B)   W-F1  0.8315  0.7995      0.0320              4                2              0
ABLAT: FedPer 32ch(6C) vs FedPer 24ch R14(5B)  W-IoU  0.6497  0.6867     -0.0370              1                2              3
ABLAT: FedPer 32ch(6C) vs FedPer 24ch R14(5B)  W-SEG  0.4312  0.3981      0.0331              3                3              0
   ABLAT: FedPer 32ch(6C) vs FedProx(Stage 3)   W-F1  0.8315  0.5410      0.2905              5                1              0
   ABLAT: FedPer 32ch(6C) vs FedProx(Stage 3)  W-IoU  0.6497  0.5926      0.0571              4                0              2
   ABLAT: FedPer 32ch(6C) vs FedProx(Stage 3)  W-SEG  0.4312  0.2078      0.2233              6                0              0
        ABLAT: EnsV2 32ch(6D) vs Ens 24ch(5A)   W-F1  0.8694  0.8291      0.0403              4                2              0
        ABLAT: EnsV2 32ch(6D) vs Ens 24ch(5A)  W-IoU  0.6830  0.6783      0.0047              2                3              1
        ABLAT: EnsV2 32ch(6D) vs Ens 24ch(5A)  W-SEG  0.4905  0.4299      0.0607              5                1              0
```

## 4. Scientific Protocol Audit
```
                      Benchmark Source                                                                                          Models                                                                                  Training on NIS3D                                                                        Evaluation Split                                                        Leakage / Optimism Risk                                                                                              Mean W-F1 / W-SEG
                 NIS3D Paper (Table 3)                                                     3D Suite, Vaa3D, Cellpose, StarDist, QCAnet                                                                   None (Pretrained / Unsupervised) Full-volume (paper Section 4; suggestive split proposed for future supervised training)                                                             Baseline reference                                                                                      0.6648 / 0.2815 (BestSup)
          consolidated-master-notebook                        Cellpose_cyto, Cellpose_nuclei, StarDist, QCAnet (Chainer->PyTorch port)                                                     None (Pretrained + per-volume diameter tuning)                       in-image/test (highest W-F1 selected across runs for 13/24 cells)    Optimistic test-half best-of-N selection (acknowledged in notebook caveats)                                                                                    0.7595 / 0.2960 (Best-of-4)
Ours: nis3d-fl-benchmark (Stages 1-6D) NIS3D_ResUNet3D (24ch Stages 1-5B + Upgraded 32ch Stages 6A-6D + 4-Flip TTA + Simplex Ensemble) Trained from scratch ONLY on in-image/train; Ensemble weights & Watershed calibrated ONLY on train                    Unseen in-image/test, single evaluation, 0 test-time GT/conf masking Strictly zero-leakage across all training, ensembling & post-processing stages EnsV2_32ch(6D) 0.8694/0.4905 | Cent32(6A) 0.8694/0.4895 | Loc32(6B) 0.8458/0.4438 | FedPer32(6C) 0.8315/0.4312
```