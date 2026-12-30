# Plant Disease Classification and Segmentation

A two-stage pipeline for leaf images: first decide whether the plant is **healthy or diseased**, then, for diseased leaves, **segment the diseased region** at the pixel level. Built for a Kaggle in-class machine-learning assignment, along with a from-scratch PCA analysis of the same images.

![Diseased training leaves (top) and their ground-truth disease masks (bottom)](figures/diseased_leaves_and_masks.png)

## Approach

**Stage 1: classification.** ResNet-50 pretrained on ImageNet, with a frozen backbone and a new two-layer head (2048 → 512 → 1). Trained with `BCEWithLogitsLoss` and Adam on an 80/20 stratified split, with early stopping on validation loss.

**Stage 2: segmentation.** UNet++ with a ResNet-18 encoder (`segmentation_models_pytorch`), trained on the diseased images only, with Dice loss and Adam (weight decay 1e-3). Predicted masks are written as run-length encodings for the submission.

**Inference:** each test image goes through the classifier. Images predicted healthy are labelled `Healthy`. Images predicted diseased get a UNet++ mask.

## Results (validation set)

| Stage | Model | Metric | Best epoch | Final epoch |
|---|---|---|---|---|
| Classification | ResNet-50 (frozen) + MLP head | Accuracy / F1 | **0.962 / 0.959** (epoch 4) | 0.946 / 0.939 (epoch 5, early stop) |
| Segmentation | UNet++ (ResNet-18 encoder) | Dice | **0.661** (epoch 4) | 0.527 (epoch 10) |

The classifier is strong. The segmentation model's validation Dice fluctuates between epochs (0.25–0.66) while training Dice stays near 0.65. That points to a small, noisy segmentation set, so checkpointing on validation Dice and adding augmentation would be the next steps.

## PCA from scratch

[`notebooks/pca_from_scratch.ipynb`](notebooks/pca_from_scratch.ipynb) implements PCA with NumPy alone. It resizes the 919 leaf images to 32×32, standardises the 3,072-dimensional vectors, forms the covariance matrix, eigendecomposes it, and projects onto the top components. The explained variance shows a clear elbow at two components.

<img src="figures/pca_variance.png" width="420" alt="Variance captured against number of principal components">

## Repository layout

```
notebooks/classification_and_segmentation.ipynb   ResNet-50 classifier + UNet++ segmentation + submission
notebooks/pca_from_scratch.ipynb                  PCA with NumPy
figures/                                          figures used in this README
data/README.md                                    where to put the dataset
```

## Running

```sh
pip install -r requirements.txt
jupyter notebook notebooks/
```

The notebooks were run on a Kaggle GPU. They read the data from absolute paths (`/train.csv`, `/test/test`, …), so point those at `data/` when running locally.
