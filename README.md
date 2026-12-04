# [AAAI 2027] History-Aware Adaptive Descent for Domain Incremental Dataset Distillation

**The [supplementary material (PDF)](HAD_Supplementary_Material.pdf) provides detailed mathematical derivations and additional visualizations.**

## Installation

Requires Python 3.9 and an NVIDIA CUDA GPU. The commands below install PyTorch 2.7.1 with CUDA 12.8.

```bash
conda create -n had python=3.9 -y
conda activate had
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Dataset preparation

Download the datasets before training and arrange them under `data/`:

```text
data/
├── MNIST/MyMNIST/raw/
├── DIL/core50_128x128/   # s1, ..., s11
└── PACS/
    ├── images/         # photo, art_painting, cartoon, sketch
    └── texts/          # *_train_kfold.txt and *_crossval_kfold.txt
```

- **R-MNIST:** Download the [MNIST training and test sets](https://docs.pytorch.org/vision/0.22/generated/torchvision.datasets.MNIST.html) with the command below. Rotated domains are constructed by the loader.
- **Seq-CORe50:** Download the cropped 128×128 image archive from the [CORe50 website](https://vlomonaco.github.io/core50/#download) and extract `core50_128x128` under `data/DIL/`.
- **PACS:** Download the images and split lists from the [PACS project page](https://dali-dl.github.io/project_iccv2017.html) or [dataset folder](https://drive.google.com/drive/folders/0B6x7gtvErXgfUU1WcGY5SzdwZVk?resourcekey=0-2fvpQY_QSyJf2uIECzqPuQ&usp=sharing). Place the four domain folders under `images/` and the training/cross-validation lists under `texts/`. If the archive names the split directory `kfold`, use its contents as `texts/`.

Run once to download MNIST:

```bash
python -c "from had.datasets import MyMNIST; MyMNIST('data/MNIST', train=True, download=True); MyMNIST('data/MNIST', train=False, download=True)"
```

Training uses local data. Set `--data-root` if your datasets are stored elsewhere.

## Run the main experiments

Run from the repository root:

```bash
python train.py --dataset R-MNIST --ipc 10 --seed 0 --data-root data
python train.py --dataset Seq-CORe50 --ipc 10 --seed 0 --data-root data
python train.py --dataset PACS --ipc 10 --seed 0 --data-root data
```

Use `--ipc 20` for 20 images per class. Dataset presets are in `configs/`; add `--print-config` to inspect all settings without training.

Use a positive `--seed` to set the random seed; `--seed 0` leaves training unseeded.

Results are saved under `outputs/`.

## Acknowledgement

Our code is built upon [M3D](https://github.com/Hansong-Zhang/M3D) and [DIDD-ASU](https://github.com/myoh97/DIDD-ASU). We thank the authors for making their code publicly available.

## Citation

If you find our work useful in your research, please consider citing:

```bibtex
@inproceedings{shi2027had,
  title={History-Aware Adaptive Descent for Domain Incremental Dataset Distillation},
  author={Shi, Haozhi and Xie, Weiying and Zhang, Xin and Jia, Yuqi and Chen, Xiaoyu},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
