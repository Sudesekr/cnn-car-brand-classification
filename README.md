# CNN Architectures for Car Brand Classification (CompCars)

Comparison of six CNN architectures (LeNet, MobileNetV2, VGG16, ResNet18, ResNet50, EfficientNet-B0), all **trained from scratch in PyTorch**, on a 20-brand subset of the [CompCars](http://mmlab.ie.cuhk.edu.hk/datasets/comp_cars/) dataset. Senior thesis project, Computer Engineering, Çukurova University (2026).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sudesekr/cnn-car-brand-classification/blob/main/CompCars_CNN_Comparison.ipynb)

## Overview

- **Task:** classify car images into 20 brands.
- **Data:** 16,181 images from CompCars, 80/20 random train/test split (seed 42). The most over-represented brand is capped at 2,000 images to reduce class imbalance.
- **Models:** LeNet (adapted to 224x224 RGB), MobileNetV2, VGG16, ResNet18, ResNet50, EfficientNet-B0. No pretrained weights.
- **Fair comparison:** every model uses identical preprocessing, augmentation (horizontal flip, rotation, brightness jitter), optimizer (Adam, lr = 0.0005), batch size (32) and number of epochs (20).
- **Metrics:** accuracy, weighted F1-score, confusion matrix, training loss, parameter count and training time.

## Results

| Model | Test accuracy | Weighted F1 |
|---|---|---|
| **ResNet50** | **93.42%** | **0.934** |
| ResNet18 | 88.85% | 0.888 |
| EfficientNet-B0 | 73.19% | 0.729 |
| VGG16 | 69.88% | 0.698 |
| MobileNetV2 | 64.50% | 0.645 |
| LeNet | 36.48% | 0.358 |

The notebook also contains confusion matrices and loss curves for every model, plus an accuracy leaderboard, an accuracy vs. training time plot, a bubble plot with parameter counts, and a radar chart (accuracy / speed / efficiency).

### Observations

- ResNet50 gave the best result, followed by ResNet18 (88.85%), which has only about 11.2M parameters.
- VGG16 has about 119.6M parameters but reached 69.88%, below both ResNets and EfficientNet-B0.
- LeNet serves as a shallow baseline and performed far below the deeper architectures.

## Repository contents

| File | Description |
|---|---|
| `CompCars_CNN_Comparison.ipynb` | Full pipeline: data loading, training, evaluation, plots and comparative analysis, with saved outputs |

## How to run

1. Open the notebook in Google Colab (badge above) and select a GPU runtime. The saved outputs were produced on a Tesla T4.
2. Download CompCars and upload it to Google Drive.
3. Set `DATA_DIR` in the configuration cell to the image folder (structure: `brand/model/year/*.jpg`).
4. Run the notebook from top to bottom. Training saves a checkpoint after every epoch and resumes automatically if a checkpoint exists.

Requirements: Python 3, PyTorch, torchvision, scikit-learn, matplotlib, NumPy, Pillow.

## Limitations

- **Resumed training and timing:** some runs were interrupted by Colab session resets and resumed from checkpoints (ResNet50 from epoch 5, MobileNetV2 from epoch 8). For these two models, the training times in the time-based plots cover only the resumed part.
- **Random image-level split:** photos of the same car model can appear in both the train and test sets, which may make accuracies somewhat optimistic. A split by car model would be a stricter test.
- **Single run:** each model was trained once with one seed, so small differences should not be over-interpreted.

## Author

Sudenur Sekeroglu — [LinkedIn](https://linkedin.com/in/sudenur-sekeroglu) · [GitHub](https://github.com/Sudesekr)
