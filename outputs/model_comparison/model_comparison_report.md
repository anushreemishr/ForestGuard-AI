# Model comparison report

All candidates were trained on the same training split, early-stopped on the same validation split, and evaluated once on the same independent test split.

| Model            |   Val Acc |   Val F1 (Fire) |   Val Recall (Fire) |   Test Acc |   Test Precision (Fire) |   Test Recall (Fire) |   Test F1 (Fire) |   Test Macro F1 |   Test ROC-AUC |   Missed fires (test) |   False alarms (test) |   Params (M) |   Model size (MB) |   Train time (min) |   Inference (ms/img, CPU) |
|:-----------------|----------:|----------------:|--------------------:|-----------:|------------------------:|---------------------:|-----------------:|----------------:|---------------:|----------------------:|----------------------:|-------------:|------------------:|-------------------:|--------------------------:|
| MobileNetV3Large |    0.9740 |          0.9739 |              0.9758 |     0.9860 |                  0.9898 |               0.9822 |           0.9860 |          0.9860 |         0.9979 |                    14 |                     8 |       2.9973 |           29.2935 |            19.9345 |                  160.2187 |
| EfficientNetB0   |    0.9708 |          0.9707 |              0.9707 |     0.9759 |                  0.9759 |               0.9759 |           0.9759 |          0.9759 |         0.9957 |                    19 |                    19 |       4.0509 |           33.3753 |            19.2970 |                  310.2699 |
| DenseNet121      |    0.9549 |          0.9551 |              0.9631 |     0.9619 |                  0.9715 |               0.9517 |           0.9615 |          0.9619 |         0.9941 |                    38 |                    22 |       7.0385 |           36.2145 |            36.6824 |                  415.1527 |

**Selected model: MobileNetV3Large** - highest validation fire-recall among models within 1 pp of best validation fire-F1 (test set not used).
