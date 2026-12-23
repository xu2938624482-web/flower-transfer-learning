# Transfer learning with a frozen backbone

A five-class flower classification project by XU Minyou. Three ImageNet feature extractors were evaluated with seeds 42, 43 and 44 on a single fixed split.

| Model | Best validation accuracy, mean ± sample SD | Macro F1 | Epoch 10 accuracy |
| --- | ---: | ---: | ---: |
| AlexNet | 84.52 ± 0.69% | 84.30% | 82.23% |
| ConvNeXt-Tiny | 93.04 ± 0.57% | 92.99% | 92.22% |
| Swin-T | 92.86 ± 0.27% | 92.75% | 92.49% |

## Reproduce the analysis

Use Python 3.10 or later. From the repository root, run

```sh
python -m pip install numpy Pillow
python analyze.py
```

The script reads the images and archived CSV files, verifies the selected epochs and confusion matrix totals, and regenerates analysis/images.csv, analysis/scores.csv and analysis/classes.csv. Scores in CSV files are proportions. The analysis requires no GPU.

## Train the classifiers

Install a CUDA build of PyTorch and matching TorchVision using the [PyTorch installer](https://pytorch.org/get-started/locally/). The original log records PyTorch 2.14.1+cu132 on an RTX 5080. Then run

```sh
python -m pip install matplotlib numpy Pillow
python train_three_models.py
```

The first run downloads pretrained weights. Training writes to results/ and preserves archive/. The original plotting code uses Chinese labels and may need a Chinese font. The defaults use batch size 64, AdamW, a learning rate of 0.001 and 10 epochs. Each archive/runs directory includes the training history, the best head and its validation confusion matrix. The script restores the best head before final evaluation. Use the last row of history.csv for fixed-epoch results.

## Data and limitations

The [flower collection](https://www.tensorflow.org/datasets/catalog/tf_flowers) has 3,306 training and 364 validation images. Original photographers, URLs and [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) attribution are in [data/LICENSE.txt](data/LICENSE.txt). Files are arranged into the original experiment split. Paths in the credits omit the train/ or val/ prefix.

The file 15922772266_1167a06620.jpg is present under train/tulips and val/roses with identical bytes. Two further duplicate pairs occur within train/sunflowers. The original split is included for reproducibility. The selected validation scores use the same data for checkpoint selection and evaluation. There is no independent test set.

