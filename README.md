# AMDANet on MUDCAD-X

[English](README_EN.md)

本仓库基于 [AMDANet 官方代码](https://github.com/Zhonghaifeng6/AMDANet)，记录 AMDANet 在 MUDCAD-X 可见光—长波红外数据上的训练、语义分割测试与融合图像生成流程。网络结构与论文保持一致，主要增加了 MUDCAD-X 的数据读取、标签映射及对应的训练和测试脚本。

<p align="center">
  <img src="docs/Spring_b_4_v1r_2_fusion.png" width="45%">
  <img src="docs/Spring_b_4_v1r_2_seg.png" width="45%">
</p>

AMDANet 论文：**Attention-Driven Multi-Perspective Discrepancy Alignment for RGB-Infrared Image Fusion and Segmentation**, ICCV 2025。论文可在 [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2025/html/Zhong_AMDANet_Attention-Driven_Multi-Perspective_Discrepancy_Alignment_for_RGB-Infrared_Image_Fusion_and_ICCV_2025_paper.html) 阅读。

<p align="center">
  <img src="docs/pipeline.jpg" width="75%">
</p>

## 1. 目录结构

```text
AMDANet-MUDCADX/
├── dataloader/                 # RGB-X 数据读取与预处理
├── engine/                     # 训练和评估工具
├── models/                     # AMDANet 网络结构
├── predict_fusion/             # 融合图像生成
├── predict_seg/                # 语义分割、叠加可视化与指标/速度评估
├── tools/check_dataset.py      # 数据完整性检查
├── train_MUDCAD_X.py           # MUDCAD-X 训练入口
├── requirements.txt
└── environment.yml
```

## 2. 环境配置

本项目已在以下主要环境中运行：

```text
Python 3.8
PyTorch 1.8.1+cu111
Torchvision 0.9.1+cu111
CUDA 11.1
Timm 0.9.7
NumPy 1.22.4
OpenCV 4.11.0.86
```

推荐使用 Conda：

```bash
conda create -n amdanet python=3.8 -y
conda activate amdanet

conda install pytorch=1.8.1 torchvision=0.9.1 cudatoolkit=11.1 \
  -c pytorch -c conda-forge

pip install -r requirements.txt
```

也可以直接创建完整环境：

```bash
conda env create -f environment.yml
conda activate amdanet
```

## 3. MUDCAD-X 数据准备

MUDCAD-X 原始数据集可从其[官方仓库](https://github.com/Tobias-UniBwM/MUDCAD-X)获取。本项目使用其中的可见光和长波红外波段，并按多类别语义分割任务组织数据。

将数据整理为：

```text
datasets/MUDCAD_X/
├── Visible/
│   ├── Summer_b_4_v2r_3.png
│   ├── Summer_b_4_v2r_2.png
│   └── ...
├── LWIR/
│   ├── Summer_b_4_v2r_3.png
│   ├── Summer_b_4_v2r_2.png
│   └── ...
├── labels/
│   ├── Summer_b_4_v2r_3.png
│   ├── Summer_b_4_v2r_2.png
│   └── ...
├── train.txt
├── val.txt
└── test.txt
```

要求如下：

- `Visible/`：三通道可见光图像。
- `LWIR/`：单通道长波红外图像；读取后会复制为三通道输入网络。
- `labels/`：单通道索引标签图，不是彩色可视化标签。
- 同一样本的可见光、红外和标签必须具有相同文件名及相同空间尺寸。
- `train.txt`、`val.txt` 和 `test.txt` 每行填写一个样本名，不包含扩展名。

划分文件示例：

```text
Summer_b_2_v2_3
Autumn_a_7_h0r_2
Autumn_b_4_v1r_2
Spring_a_7_h0r_3
```

### 3.1 标签 ID

MUDCAD-X 原始标签像素值在读取时映射为连续的训练类别 ID：

| 原始像素值 | 训练 ID | 类别 |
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

未出现在映射中的像素会被设置为 `255`，并在损失和评估中忽略。映射默认值位于命令行参数 `--label_mapping` 中，也可在运行时覆盖。

### 3.2 检查数据

训练前建议运行：

```bash
python tools/check_dataset.py \
  --dataset_root ./datasets/MUDCAD_X
```

该脚本会检查：

- 三个目录中的文件是否配对；
- 图像与标签尺寸是否一致；
- 划分文件是否存在空项或缺失文件；
- 标签中是否包含未声明的像素 ID。

## 4. 预训练模型与训练权重

训练需要 MiT-B4 预训练权重：

```text
checkpoints/pretrained/mit_b4.pth
```

训练权重默认保存到：

```text
checkpoints/log_MUDCAD_X_mit_b4/weights/
├── epoch-150.pth
├── epoch-155.pth
├── ...
└── epoch-350.pth
```


## 5. 训练

### 5.1 单 GPU

```bash
CUDA_VISIBLE_DEVICES=0 python train_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --pretrained_backbone ./checkpoints/pretrained/mit_b4.pth \
  --devices 0
```

使用默认配置时，主要训练参数为：

```text
Backbone: MiT-B4
Input crop: 512 × 512
Batch size: 6
Epochs: 350
Optimizer: AdamW
Learning rate: 3e-5
Warm-up epochs: 50
```

`--num_train_imgs` 用于定义每个 epoch 的采样长度，默认值为 `853`。更换划分时，应将其改为 `train.txt` 的样本数，或者设置为希望采用的固定采样长度。

### 5.2 多 GPU

PyTorch 1.8 可使用：

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.launch \
  --nproc_per_node=2 \
  train_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X
```

### 5.3 继续训练

```bash
CUDA_VISIBLE_DEVICES=0 python train_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --continue ./checkpoints/log_MUDCAD_X_mit_b4/weights/epoch-335.pth
```

## 6. 语义分割测试与叠加可视化

将模型权重放到默认权重目录后运行：

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/predict_MUDCAD_X.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0
```

脚本会完成语义分割指标计算，并同时保存两类可视化结果：

```text
MUDCAD_X_results/MUDCAD_X/          # 彩色语义分割掩码
MUDCAD_X_results_overlay/MUDCAD_X/  # 在可见光原图上叠加预测结果
```

叠加图仅对预测为前景的区域着色，背景区域保留原始可见光图像。默认透明度为 `0.5`，可通过 `--overlay_alpha` 调整：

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

`--overlay_alpha` 的有效范围为 `0` 到 `1`：数值越大，类别颜色越明显；数值越小，原图细节保留越多。

也可以直接指定完整权重路径：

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

## 7. 生成融合图像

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
融合结果默认保存到：

```text
MUDCAD_X_results_Fusion/MUDCAD_X/
```

## 8. AUC、IoU、mIoU 与推理速度评估

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/evaluate_auc_time.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0
```

该脚本会在同一次测试中输出：

- 每个类别的 AUC 与平均 AUC（mAUC）；
- 每个类别的 IoU；
- 包含背景的 mIoU；
- 不包含背景的 mIoU；
- Frequency-weighted IoU、Mean Pixel Accuracy 与 Pixel Accuracy；
- 总推理时间、单张平均推理时间和 FPS。

完整结果默认保存为：

```text
results/evaluation_results_MUDCAD_X_335.txt
```

也可以指定输出文件：

```bash
CUDA_VISIBLE_DEVICES=0 python predict_seg/evaluate_auc_time.py \
  --dataset_path ./datasets/MUDCAD_X \
  --checkpoint_dir ./checkpoints/log_MUDCAD_X_mit_b4/weights \
  --epochs 335 \
  --devices 0 \
  --result_file ./results/evaluation_results_MUDCAD_X_335.txt
```


## 9. 已有测试结果

使用 `epoch-335.pth` 在当前测试划分上的语义分割结果：

| 指标 | 结果 |
|---|---:|
| mIoU，包含背景 | 86.555% |
| mIoU，不包含背景 | 85.337% |
| Frequency-weighted IoU | 99.890% |
| Mean Pixel Accuracy | 94.437% |
| Pixel Accuracy | 99.942% |

各类别 IoU：

Per-class IoU:

| 类别 | IoU | AUC |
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

AUC 与速度记录：

| 指标 | 结果 |
|---|---:|
| mAUC | 0.998465 |
| 测试图像数 | 129 |
| 平均推理时间 | 0.1541 s/image |
| FPS | 6.49 |

速度结果与硬件、CUDA 环境、输入尺寸和计时范围有关，仅作为当前运行记录。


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

本仓库基于 AMDANet 官方实现整理。AMDANet 建立在 SegFormer、MRFS 和 SegMiF 等工作基础上，感谢相关作者公开代码。

## 12. 权重与数据文件获取

数据集与模型权重未随仓库上传。如需项目使用的数据划分文件、训练权重，可关注公众号：**码上视觉**。

<p align="center">
  <img src="docs/qrcode (1).jpg" width="50%">
</p>