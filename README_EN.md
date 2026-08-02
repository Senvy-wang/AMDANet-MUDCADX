# AMDANet on MUDCAD-X

[中文说明](README.md)

This repository is based on the [official AMDANet implementation](https://github.com/Zhonghaifeng6/AMDANet) and records the training, semantic-segmentation evaluation, and fusion-image generation pipeline for the MUDCAD-X visible–LWIR data. The network architecture follows the original paper; the repository adds the MUDCAD-X data configuration, label-ID mapping, and corresponding training and evaluation scripts.

<p align="center">
  <img src="docs/Spring_b_4_v1r_2_fusion.png" width="45%">
  <img src="docs/Spring_b_4_v1r_2_seg.png" width="45%">
</p>

Paper: **Attention-Driven Multi-Perspective Discrepancy Alignment for RGB-Infrared Image Fusion and Segmentation**, ICCV 2025. The paper is available from [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2025/html/Zhong_AMDANet_Attention-Driven_Multi-Perspective_Discrepancy_Alignment_for_RGB-Infrared_Image_Fusion_and_ICCV_2025_paper.html).

<p align="center">
  <img src="docs/pipeline.jpg" width="75%">
</p>

## 1. Repository structure

```text
AMDANet-MUDCADX/
├── dataloader/                 # RGB-X dataset loading and preprocessing
├── engine/                     # Training and evaluation utilities
├── models/                     # AMDANet architecture
├── predict_fusion/             # Fused-image inference
├── predict_seg/                # Segmentation, overlay visualization, and metric/time evaluation
├── tools/check_dataset.py      # Dataset consistency checker
├── train_MUDCAD_X.py           # MUDCAD-X training entry point
├── requirements.txt
└── environment.yml
```

## 2. Environment

The code has been run with the following main environment:

```text
Python 3.8
PyTorch 1.8.1+cu111
Torchvision 0.9.1+cu111
CUDA 11.1
Timm 0.9.7
NumPy 1.22.4
OpenCV 4.11.0.86
```

Recommended installation:

```bash
conda create -n amdanet python=3.8 -y
conda activate amdanet

conda install pytorch=1.8.1 torchvision=0.9.1 cudatoolkit=11.1 \
  -c pytorch -c conda-forge

pip install -r requirements.txt
```

Alternatively:

```bash
conda env create -f environment.yml
conda activate amdanet
```

## 3. Preparing MUDCAD-X

The original MUDCAD-X dataset is available from its [official repository](https://github.com/Tobias-UniBwM/MUDCAD-X). This project uses the visible and LWIR bands and organizes them for multi-class semantic segmentation.

```text
datasets/MUDCAD_X/
├── Visible/
│   ├── Summer_b_4_v2r_3.png
│   └── ...
├── LWIR/
│   ├── Summer_b_4_v2r_3.png
│   └── ...
├── labels/
│   ├── Summer_b_4_v2r_3.png
│   └── ...
├── train.txt
├── val.txt
└── test.txt
```

Requirements:

- `Visible/` contains three-channel visible images.
- `LWIR/` contains single-channel long-wave infrared images. The loader replicates each LWIR image to three channels.
- `labels/` contains single-channel indexed label maps, not color visualization masks.
- Visible, LWIR, and label files for one sample must share the same basename and spatial size.
- Each split file contains one basename per line without a file extension.

Example split file:

```text
Summer_b_2_v2_3
Autumn_a_7_h0r_2
Autumn_b_4_v1r_2
Spring_a_7_h0r_3
```

### 3.1 Label IDs

The raw MUDCAD-X mask values are mapped to contiguous training IDs:

| Raw value | Training ID | Class |
|---:|---:|---|
| 0 | 0 | background |
| 20 | 1 | fleece |
| 65 | 2 | hedge |
| 74 | 3 | net2dgreen |
| 99 | 4 | net3dgray |
| 120 | 5 | net3dgreen |
| 135 | 6 | net3dyellow |
| 149 | 7 | persongreen |
| 151 | 8 | personyellow |
| 156 | 9 | tarpgray |
| 201 | 10 | tarpgreen |
| 202 | 11 | turf |

Unmapped values are converted to `255` and ignored during training and evaluation. The mapping can be overridden through `--label_mapping`.

### 3.2 Dataset check

```bash
python tools/check_dataset.py \
  --dataset_root ./datasets/MUDCAD_X
```

The checker verifies paired files, image dimensions, split entries, and raw label IDs.

## 4. Pretrained model and checkpoints

Place the MiT-B4 pretrained backbone at:

```text
checkpoints/pretrained/mit_b4.pth
```

Training checkpoints are saved to:

```text
checkpoints/log_MUDCAD_X_mit_b4/weights/epoch-*.pth
```


## 5. Training

Single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python train_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --pretrained_backbone ./checkpoints/pretrained/mit_b4.pth \
  --devices 0
```

Default main settings:

```text
Backbone: MiT-B4
Input crop: 512 × 512
Batch size: 6
Epochs: 350
Optimizer: AdamW
Learning rate: 3e-5
Warm-up epochs: 50
```

`--num_train_imgs` controls the sampled length of each epoch and defaults to `853`. When using another split, set it to the number of entries in `train.txt` or to the intended fixed sampling length.

Multi-GPU training with PyTorch 1.8:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
  --nproc_per_node=2 \
  train_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X
```

Resume training:

```bash
CUDA_VISIBLE_DEVICES=0 python train_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --continue ./checkpoints/log_MUDCAD_X_mit_b4/weights/epoch-335.pth
```

## 6. Semantic-segmentation evaluation and overlay visualization

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/predict_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0
```

The script evaluates semantic segmentation and saves two visualization forms:

```text
MUDCAD_X_results/MUDCAD_X/          # Colorized segmentation masks
MUDCAD_X_results_overlay/MUDCAD_X/  # Predictions overlaid on visible images
```

Only predicted foreground pixels are colorized in the overlay, while background pixels retain the original visible image. The default opacity is `0.5` and can be adjusted with `--overlay_alpha`:

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/predict_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0 \
  --save_path ./outputs/color_masks \
  --overlay_path ./outputs/overlays \
  --overlay_alpha 0.5
```

`--overlay_alpha` must be between `0` and `1`. A larger value emphasizes class colors, while a smaller value preserves more original-image detail.

A direct checkpoint path is also supported:

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/predict_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --epochs ./path/to/model.pth \
  --devices 0
```
<p align="center">
  <img src="docs/Autumn_b_1_v2_3_overlay.png" width="45%">
  <img src="docs/Autumn_b_1_v2_3_seg.png" width="45%">
</p>

## 7. Fused-image inference

```bash
CUDA_VISIBLE_DEVICES=0 python predict_fusion/predict_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0
```
<p align="center">
  <img src="docs/Autumn_b_1_v2_3_fusion.png" width="45%">
  <img src="docs/Summer_b_4_v0r_3_fusion.png" width="45%">
</p>

Fused images are saved to:

```text
MUDCAD_X_results_Fusion/MUDCAD_X/
```

## 8. AUC, IoU, mIoU, and inference-time evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/evaluate_auc_time.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0
```

A single run reports:

- Per-class AUC and mean AUC (mAUC);
- Per-class IoU;
- mIoU over all classes;
- mIoU without the background class;
- Frequency-weighted IoU, mean pixel accuracy, and pixel accuracy;
- Total inference time, average inference time per image, and FPS.

The complete output is saved by default to:

```text
results/evaluation_results_MUDCAD_X_335.txt
```

A custom output path can be specified:

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/evaluate_auc_time.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0 \
  --result_file ./results/evaluation_results_MUDCAD_X_335.txt
```


## 9. Recorded results

Semantic-segmentation results obtained with `epoch-335.pth` on the current test split:

| Metric | Result |
|---|---:|
| mIoU, including background | 86.555% |
| mIoU, excluding background | 85.337% |
| Frequency-weighted IoU | 99.890% |
| Mean Pixel Accuracy | 94.437% |
| Pixel Accuracy | 99.942% |

Per-class IoU:

| Class | IoU | AUC |
|---|---|---:|
| background | 99.942% | 99.090% |
| fleece | 79.302% | 99.146% |
| hedge | 92.037% | 99.564% |
| net2dgreen | 92.767% | 99.540% |
| net3dgray | 85.805% | 98.550% |
| net3dgreen | 90.787% | 99.362% |
| net3dyellow | 91.181% | 99.471% |
| persongreen | 73.821% | 98.479% |
| personyellow | 87.030% | 99.253% |
| tarpgray | 70.660% | 97.609% |
| tarpgreen | 84.603% | 97.855% |
| turf | 90.719% | 99.086% |

AUC and timing record:

| Metric | Result |
|---|---:|
| mAUC | 0.998465 |
| Number of test images | 129 |
| Average inference time | 0.1541 s/image |
| FPS | 6.49 |

Timing depends on hardware, CUDA configuration, input size, and the measured code region.


## 10. Citation

```bibtex
@InProceedings{Zhong_2025_ICCV,
    author    = {Zhong, Haifeng and Tang, Fan and Chen, Zhuo and Chang, Hyung Jin and Gao, Yixing},
    title     = {AMDANet: Attention-Driven Multi-Perspective Discrepancy Alignment for RGB-Infrared Image Fusion and Segmentation},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
    month     = {October},
    year      = {2025},
    pages     = {10645--10655}
}
```

## 11. Acknowledgements

This repository is based on the official AMDANet implementation. AMDANet builds upon SegFormer, MRFS, and SegMiF; thanks to the authors for releasing their code.

## 12. Access to Weights and Data Files

Datasets and model weights are not included in this repository.
If you need the data split files and trained weights used in this project, please follow our WeChat Official Account: **码上视觉**.
<p align="center">
  <img src="docs/qrcode (1).jpg" width="50%">
</p>