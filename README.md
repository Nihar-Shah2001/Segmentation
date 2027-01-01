# Plant Disease Classification and Segmentation

A two-stage pipeline for leaf images: first decide whether the plant is **healthy or diseased**, then, for diseased leaves, **segment the diseased region** at the pixel level. Built for a Kaggle in-class machine-learning assignment, along with a from-scratch PCA analysis of the same images.

![Diseased training leaves (top) and their ground-truth disease masks (bottom)](figures/diseased_leaves_and_masks.png)

## Approach

**Stage 1: classification.** ResNet-50 pretrained on ImageNet, with a frozen backbone and a new two-layer head (2048 → 512 → 1). Trained with `BCEWithLogitsLoss` and Adam on an 80/20 stratified split, with early stopping on validation loss.

**Stage 2: segmentation.** UNet++ with a ResNet-18 encoder (`segmentation_models_pytorch`), trained on healthy and diseased images (healthy ones have empty masks), with Dice loss and Adam (weight decay 1e-3). Predicted masks are written as run-length encodings for the submission.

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
src/leafseg/          the pipeline as an installable package
├── data.py           datasets and the train/validation split
├── models.py         ResNet-50 classifier, UNet++ segmenter, prediction thresholds
├── training.py       training loops and metrics
├── inference.py      two-stage prediction
├── rle.py            run-length encoding in the competition's format
└── cli.py            the `leafseg` command
tests/                tests on synthetic data, no dataset needed
notebooks/            the original Kaggle notebooks, with their outputs
figures/              figures used in this README
data/README.md        where to put the dataset
```

## Running

Put the dataset in `data/` as described in [`data/README.md`](data/README.md), then:

```sh
pip install -e .
leafseg train-classifier    # saves models/classifier.pth
leafseg train-segmenter     # saves models/segmenter.pth
leafseg predict             # writes submission.csv
```

Each command uses a GPU if CUDA is available. See `leafseg <command> --help` for the options. Training saves the weights from the last epoch, as the notebook did.

To run the tests:

```sh
pip install -e ".[dev]"
pytest
```

## Notebooks

The notebooks are the record of the original Kaggle runs, and the results above come from them. The package was extracted from `classification_and_segmentation.ipynb`. That notebook does not run top to bottom as saved: one cell has code pasted into the middle of a class, another uses a loss that is never defined, and its data paths are absolute. Use the package to train or predict.

`pca_from_scratch.ipynb` reads images from `../train/train`; change `folder_path` to `../data/train/train` to run it here. Install its dependencies with `pip install -e ".[notebooks]"`.
