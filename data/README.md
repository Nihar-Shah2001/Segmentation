# Data

The dataset is not included in this repository. It comes from the Kaggle in-class competition `mlds-assignment-2`. Put the files in this layout, which the `leafseg` command expects by default:

```
data/
├── train.csv          # id, binary_pred (0 healthy / 1 diseased), segmentation_pred (RLE mask)
├── test.csv           # ids to predict
├── train/train/       # 919 images, 256×512: leaf on the left, mask on the right
└── test/test/         # 394 images, 256×256
```
