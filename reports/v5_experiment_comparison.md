# TruthLens AI - V5 Visual Model Experiment Comparison

## 1. Purpose

This report compares five controlled experiments using the TruthLens AI visual video classification pipeline. The experiments investigate regularization and augmentation strategies for an ImageNet-pretrained ResNet18 model.

All experiments use the V5 grouped dataset split and the same 67-video validation set. The test partition and reserved V4 validation partition were excluded from training.

## 2. Experimental setup

- Architecture: ImageNet-pretrained ResNet18
- Input: five 224x224 frames per video
- Classes: Real (0), Fake (1)
- Training videos: 268 (135 Real, 133 Fake)
- Validation videos: 67 (33 Real, 34 Fake)
- Batch size: 8
- Optimizer: Adam
- Head learning rate: 0.001
- Backbone learning rate: 0.00001
- Decision threshold: 0.5
- Maximum epochs: 15
- Early stopping patience: 4
- Checkpoint selection: lowest unsmoothed video-level validation BCE

## 3. Experiment variations

| Experiment | Configuration change |
|---|---|
| V5 | Baseline: fine-tune layer4 and FC |
| V5B | Freeze backbone; train FC only; weight decay 0.0001 |
| V5C | Fine-tune layer4 and FC; weight decay 0.0001 |
| V5D | Stronger colour augmentation |
| V5E | Training label smoothing = 0.05; validation loss remains unsmoothed |

## 4. Validation results

| Experiment | Best epoch | Loss | Accuracy | Precision | Recall | F1 | FP on Real |
|---|---:|---:|---:|---:|---:|---:|---:|
| V5 | 1 | 0.59784 | 0.6418 | 0.6923 | 0.5294 | 0.6000 | 8/33 |
| V5B | 2 | 0.61447 | 0.6269 | 0.6800 | 0.5000 | 0.5763 | 8/33 |
| V5C | 1 | 0.59790 | 0.6418 | 0.6923 | 0.5294 | 0.6000 | 8/33 |
| V5D | 1 | 0.60801 | 0.6418 | 0.7083 | 0.5000 | 0.5862 | 7/33 |
| V5E | 1 | 0.59155 | 0.6418 | 0.6923 | 0.5294 | 0.6000 | 8/33 |

## 5. Confusion matrices

Rows represent actual classes; columns represent predicted classes. Class order is Real, Fake.

### V5

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 25 | 8 |
| Actual Fake | 16 | 18 |

### V5B

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 25 | 8 |
| Actual Fake | 17 | 17 |

### V5C

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 25 | 8 |
| Actual Fake | 16 | 18 |

### V5D

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 26 | 7 |
| Actual Fake | 17 | 17 |

### V5E

| | Predicted Real | Predicted Fake |
|---|---:|---:|
| Actual Real | 25 | 8 |
| Actual Fake | 16 | 18 |

## 6. Training progression

Training frame accuracy and validation video accuracy are different measurements and should not be interpreted as directly equivalent.

| Experiment | Epoch | Train frame accuracy | Validation video accuracy | Validation loss |
|---|---:|---:|---:|---:|
| V5 | 1 | 0.6791 | 0.6418 | 0.59784 |
| V5 | 2 | 0.8358 | 0.6418 | 0.63729 |
| V5 | 3 | 0.9306 | 0.5970 | 0.79467 |
| V5 | 4 | 0.9582 | 0.5821 | 0.90801 |
| V5 | 5 | 0.9724 | 0.5970 | 0.88539 |
| V5B | 1 | 0.6231 | 0.6269 | 0.61663 |
| V5B | 2 | 0.7022 | 0.6269 | 0.61447 |
| V5B | 3 | 0.7396 | 0.6269 | 0.72778 |
| V5B | 4 | 0.7560 | 0.6567 | 0.64458 |
| V5B | 5 | 0.7955 | 0.6269 | 0.65351 |
| V5B | 6 | 0.7933 | 0.6716 | 0.64194 |
| V5C | 1 | 0.6776 | 0.6418 | 0.59790 |
| V5C | 2 | 0.8373 | 0.6418 | 0.63786 |
| V5C | 3 | 0.9299 | 0.5970 | 0.79475 |
| V5C | 4 | 0.9582 | 0.5821 | 0.90958 |
| V5C | 5 | 0.9724 | 0.5970 | 0.88546 |
| V5D | 1 | 0.6806 | 0.6418 | 0.60801 |
| V5D | 2 | 0.8328 | 0.6418 | 0.66106 |
| V5D | 3 | 0.9194 | 0.5970 | 0.81444 |
| V5D | 4 | 0.9485 | 0.5821 | 0.92922 |
| V5D | 5 | 0.9672 | 0.5522 | 0.92425 |
| V5E | 1 | 0.6784 | 0.6418 | 0.59155 |
| V5E | 2 | 0.8373 | 0.6418 | 0.62407 |
| V5E | 3 | 0.9313 | 0.6119 | 0.73851 |
| V5E | 4 | 0.9604 | 0.5970 | 0.77436 |
| V5E | 5 | 0.9799 | 0.6269 | 0.75644 |

## 7. Observations

1. V5-E achieved the lowest validation loss among the five experiments (0.59155), compared with 0.59784 for V5.
2. V5-E and V5 produced identical accuracy, precision, recall, F1 and confusion matrix at the 0.5 threshold.
3. V5-B did not improve the baseline results when only the classification head was trained with L2 regularization.
4. V5-C produced almost identical results to V5, indicating no meaningful observed benefit from the tested weight decay.
5. V5-D reduced false positives on Real videos from 8 to 7, but recall decreased from 0.5294 to 0.5000.
6. Training accuracy increased substantially while validation performance generally stagnated or worsened after the best epoch. This is consistent with overfitting.

## 8. Current interpretation

V5-E is the current lowest-validation-loss candidate. However, its improvement over V5 is small and does not change the measured classification metrics at the selected threshold.

No experiment can yet be declared the final best model. The experiments share the same validation set, and repeated model selection can introduce validation-set overfitting.

## 9. Limitations

- The validation set contains only 67 videos.
- All five experiments use the same validation set.
- The results do not establish generalization to unseen datasets or real-world social media videos.
- Source independence is not fully established for all singleton video groups.
- The reported scores are not calibrated probabilities.
- No test-set performance is reported in this document.

The untouched test partition must be reserved for a final evaluation after the model and evaluation procedure have been selected.

## 10. Reproducibility

Each experiment retains its own checkpoint, training history, validation metrics and training configuration JSON files under `visual_model/` and `reports/`.

This comparison was generated from those saved experiment files.

---

**Project:** TruthLens AI

**Report:** V5 Visual Model Experiment Comparison
