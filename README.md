# Plant Disease Classification and Segmentation

A two-stage pipeline for leaf images: first decide whether the plant is **healthy or diseased**, then, for diseased leaves, **segment the diseased region** at the pixel level. This was a coursework assignment during my MTech, run as a Kaggle in-class competition. Part 1 is PCA from scratch on the leaf images, and Part 2 is the classification and segmentation pipeline.

![Diseased training leaves (top) and their ground-truth disease masks (bottom)](figures/diseased_leaves_and_masks.png)

## Part 1: PCA from scratch

[`notebooks/part1_pca_from_scratch.ipynb`](notebooks/part1_pca_from_scratch.ipynb) implements PCA with NumPy alone. It resizes the 919 leaf images to 32×32, standardises the 3,072-dimensional vectors, forms the covariance matrix, eigendecomposes it, and projects onto the top components. The explained variance shows a clear elbow at two components.

<img src="figures/pca_variance.png" width="420" alt="Variance captured against number of principal components">

## Part 2: classification and segmentation

Notebook: [`notebooks/part2_classification_and_segmentation.ipynb`](notebooks/part2_classification_and_segmentation.ipynb)

**Stage 1: classification.** ResNet-50 pretrained on ImageNet, with a frozen backbone and a new two-layer head (2048 → 512 → 1). Trained with `BCEWithLogitsLoss` and Adam on an 80/20 stratified split, with early stopping on validation loss.

**Stage 2: segmentation.** UNet++ with a ResNet-18 encoder (`segmentation_models_pytorch`), trained on healthy and diseased images (healthy ones have empty masks), with Dice loss and Adam (weight decay 1e-3). Predicted masks are written as run-length encodings for the submission.

**Inference:** each test image goes through the classifier. Images predicted healthy are labelled `Healthy`. Images predicted diseased get a UNet++ mask.

### Results (validation set)

| Stage | Model | Metric | Best epoch | Final epoch |
|---|---|---|---|---|
| Classification | ResNet-50 (frozen) + MLP head | Accuracy / F1 | **0.962 / 0.959** (epoch 4) | 0.946 / 0.939 (epoch 5, early stop) |
| Segmentation | UNet++ (ResNet-18 encoder) | Dice | **0.661** (epoch 4) | 0.527 (epoch 10) |

The classifier is strong. The segmentation model's validation Dice fluctuates between epochs (0.25–0.66) while training Dice stays near 0.65. That points to a small, noisy segmentation set, so checkpointing on validation Dice and adding augmentation would be the next steps.

## Repository layout

```
notebooks/
├── part1_pca_from_scratch.ipynb                  PCA with NumPy
└── part2_classification_and_segmentation.ipynb   ResNet-50 classifier, UNet++ segmentation, submission
figures/            figures used in this README
data/README.md      where to put the dataset
requirements.txt
```

## Running

Put the dataset in `data/` as described in [`data/README.md`](data/README.md), then:

```sh
pip install -r requirements.txt
jupyter notebook notebooks/
```

The saved outputs are from the original Kaggle runs. Part 2 was trained on a GPU and is slow without one.
