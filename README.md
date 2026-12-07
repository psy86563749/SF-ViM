# SF-ViM
A texture recognition model

## Dataset

- Describable Textures Dataset (DTD) ([https://www.robots.ox.ac.uk/~vgg/data/dtd/](https://www.robots.ox.ac.uk/~vgg/data/dtd/))
- Flickr Material Database (FMD) ([https://people.csail.mit.edu/celiu/CVPR2010/FMD/](https://people.csail.mit.edu/celiu/CVPR2010/FMD/))
- KTH-TIPS2-b (KTH-T-2b) ([https://www.csc.kth.se/cvap/databases/kth-tips/credits.html](https://www.csc.kth.se/cvap/databases/kth-tips/credits.html))
- Ground Terrain in Outdoor Scenes mobile (GTOSM) ([https://drive.google.com/file/d/1Hd1G7aKhsPPMbNrk4zHNJAzoXvUzWJ9M/view](https://drive.google.com/file/d/1Hd1G7aKhsPPMbNrk4zHNJAzoXvUzWJ9M/view))
- SEM dataset
<div style="display: flex; justify-content: space-between; gap: 10px;">
  <img src="./SEM_dataset/reed/reed_mag1500.png" width="30%" />
  <img src="./SEM_dataset/reed/reed_mag3500.png" width="30%" />
  <img src="./SEM_dataset/reed/reed_mag5000.png" width="30%" />
</div>

## Model and training code

The SF-ViM implementation is in `models/networkbase.py`
(`DualBranchFusionNet`). `train.py` is the training and evaluation
entry point, and `benchmark_table2.py` measures model complexity and
inference cost.

### Environment

Use a CUDA-enabled Linux environment with PyTorch 2.1.2 and the matching
torchvision build. Follow the [Vision Mamba setup instructions](https://github.com/hustvl/Vim#envs-for-pretraining)
for the compatible CUDA extensions and BiMamba implementation
(`mamba-1p1p1`). The stock Mamba package must support the Vision Mamba
`bimamba_type` and `if_divide_out` options. Install the remaining Python
dependencies with:

```bash
pip install -r requirements.txt
```

Obtain the ViM-S ImageNet-1K weights from the
[official release](https://github.com/hustvl/Vim#model-weights).

### Example

For DTD, place images under `datasets/dtd/images/<class>/`.
The loader reads the released DTD split files under `Datasets_need`.
For KTH-TIPS2-b, place images under `datasets/KTH-TIPS2-b/` with the
same relative paths as the released KTH lists. Set `--fold` to choose
the partition.

```bash
python train.py --dataset dtd --fold 1 --data_dir ./datasets \
  --backbone vim_small --vim_pretrained ./checkpoints/vim_s_midclstok_80p5acc.pth \
  --lr 0.001 --weight_decay 0.05 --mixup --labelsmoothing
python benchmark_table2.py --settings 6 7 8 11 --params-only
```

The training entry point retains the existing monitoring protocol.
DTD and GTOS-Mobile use their evaluation split for monitoring.
The FMD entry point generates stratified folds internally.
`complexity_metrics.py` documents the operation-counting convention
and exclusions.
