# SNAD-Net

Official implementation of **"Towards Invariant Structural Representations: Semantic-Nuisance Adversarial Disentanglement for Semi-Supervised Medical Segmentation"**.

## Requirements

- Python 3.8
- PyTorch 2.1.0
- Torchvision 0.16.0
- CUDA 11.8

Install the dependencies with:

```bash
pip install -r requirements.txt
```

## Datasets

- BUSI
- UDIAT
- ISIC-2016
- Kvasir-SEG

Please organize the datasets as follows:

```text
datasets_raw/
├── BUSI/
│   ├── images/
│   └── mask/
├── UDIAT/
│   ├── images/
│   └── mask/
├── ISIC-2016/
│   ├── images/
│   └── mask/
└── Kvasir-SEG/
    ├── images/
    └── mask/
```

The available dataset splits are provided in `data/`. Data preprocessing and augmentation are implemented in `datasets/`.

## Training

Set the dataset path, random seed, and training hyperparameters in `config.yaml`.

The following example uses UDIAT with a 1/2 labeling ratio.

### Stage I: Supervised Training

```bash
python train_supervised.py --dataset UDIAT --split 1_2 --fold 0 --seed 3407
```

### Stage II: Semi-Supervised Training

```bash
python train_semi.py --dataset UDIAT --split 1_2 --fold 0 --seed 3407 --checkpoint runs/UDIAT/1_2/fold0/r1/supervised/best.pth
```

## Evaluation

```bash
python evaluate.py --dataset UDIAT --split 1_2 --fold 0 --checkpoint runs/UDIAT/1_2/fold0/r1/semi/best.pth
```

Model checkpoints and predicted masks are saved in `runs/`.

For ISIC-2016 and Kvasir-SEG, use `last.pth` for Stage II initialization and evaluation.
