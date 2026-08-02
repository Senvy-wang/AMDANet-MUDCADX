import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from utils.pyt_utils import ensure_dir, parse_devices
from utils.visualize import print_iou
from engine.evaluator import Evaluator
from engine.logger import get_logger
from utils.metric import hist_info, compute_score
from dataloader.RGBXDataset import RGBXDataset
from models.model import AMDANet
from dataloader.dataloader import ValPre
from utils.cli import parse_label_mapping, str2bool

logger = get_logger()

def get_class_colors():
    pattale = [
        [0, 0, 0],  # background  0
        [22, 13, 54],  # fleece 1
        [107, 155, 110],  # hedge 2
        [48, 92, 56],  # net2dgreen 3
        [100, 97, 110],  # net3dgray 4
        [80, 144, 102],  # net3dgreen 5
        [255, 204, 51],  # net3dyellow 6
        [136, 168, 93],  # persongreen 7
        [204, 153, 51],  # personyellow 8
        [203, 201, 212],  # tarpgray 9
        [7, 105, 15],  # tarpgreen 10
        [117, 180, 92],  # turf 11
    ]
    return pattale

class SegEvaluator(Evaluator):
    def __init__(
        self,
        config,
        dataset,
        network,
        devices,
        verbose=False,
        save_path=None,
        overlay_path=None,
        overlay_alpha=0.5,
    ):
        super().__init__(
            config, dataset, network, devices, verbose=verbose, save_path=save_path
        )
        self.overlay_path = overlay_path
        self.overlay_alpha = overlay_alpha
        if self.overlay_path is not None:
            ensure_dir(self.overlay_path)

    @staticmethod
    def create_overlay(rgb_image, color_mask_bgr, pred, alpha):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("overlay_alpha must be in the range [0, 1].")

        rgb_uint8 = np.clip(rgb_image, 0, 255).astype(np.uint8)
        image_bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
        blended = cv2.addWeighted(
            image_bgr, 1.0 - alpha, color_mask_bgr, alpha, 0.0
        )

        overlay = image_bgr.copy()
        foreground = pred != 0
        overlay[foreground] = blended[foreground]
        return overlay

    def func_per_iteration(self, data, device):
        img = data['data']
        label = data['label']
        modal_x = data['modal_x']
        name = data['fn']
        pred = self.sliding_eval_rgbX(img, modal_x, self.eval_crop_size, self.eval_stride_rate, device)
        hist_tmp, labeled_tmp, correct_tmp = hist_info(self.class_num, pred, label)
        results_dict = {'hist': hist_tmp, 'labeled': labeled_tmp, 'correct': correct_tmp}

        if self.save_path is not None or self.overlay_path is not None:
            fn = name + '.png'

            class_colors = get_class_colors()
            color_mask_bgr = np.zeros(
                (pred.shape[0], pred.shape[1], 3), dtype=np.uint8
            )
            for i in range(self.class_num):
                color_mask_bgr[pred == i] = class_colors[i]

            # Save the colorized segmentation mask.
            if self.save_path is not None:
                ensure_dir(self.save_path)
                cv2.imwrite(os.path.join(self.save_path, fn), color_mask_bgr)

            # Overlay foreground predictions on the original visible image.
            if self.overlay_path is not None:
                ensure_dir(self.overlay_path)
                overlay = self.create_overlay(
                    img, color_mask_bgr, pred, self.overlay_alpha
                )
                cv2.imwrite(os.path.join(self.overlay_path, fn), overlay)

        return results_dict

    def compute_metric(self, results):
        hist = np.zeros((self.class_num, self.class_num))
        correct = 0
        labeled = 0
        count = 0
        for d in results:
            hist += d['hist']
            correct += d['correct']
            labeled += d['labeled']
            count += 1

        iou, mean_IoU, _, freq_IoU, mean_pixel_acc, pixel_acc, class_acc = compute_score(hist, correct, labeled)
        result_line = print_iou(iou, freq_IoU, mean_pixel_acc, pixel_acc, class_acc,
                                dataset.class_names, show_no_back=False)
        return result_line

if __name__ == "__main__":
    dataset_name = "MUDCAD_X"
    parser = argparse.ArgumentParser()
    parser.add_argument('-e', '--epochs', default='335', type=str)
    parser.add_argument('-d', '--devices', default='0', type=str)
    parser.add_argument('-v', '--verbose', default=False, action='store_true')
    parser.add_argument('--save_path', '-p', default=f"./MUDCAD_X_results/{dataset_name}",
                        help='directory for colorized segmentation masks')
    parser.add_argument('--overlay_path', default=f"./MUDCAD_X_results_overlay/{dataset_name}",
                        help='directory for predictions overlaid on visible images')
    parser.add_argument('--overlay_alpha', default=0.5, type=float,
                        help='foreground overlay opacity in the range [0, 1]')
    # Dataset Config
    parser.add_argument('--dataset_path', default="./datasets/MUDCAD_X", type=str, help='absolute path of the dataset root')
    parser.add_argument('--rgb_folder', default="Visible", type=str, help='folder for visible light images')
    parser.add_argument('--rgb_format', default=".png", type=str, help='the load format for visible light images')
    parser.add_argument('--x_folder', default="LWIR", type=str, help='folder for thermal imaging images')
    parser.add_argument('--x_format', default=".png", type=str, help='the load format for thermal imaging images')
    parser.add_argument('--x_is_single_channel', default=True, type=str2bool,
                        help='True for raw depth, thermal and aolp/dolp(not aolp/dolp tri) input')
    parser.add_argument('--label_folder', default="labels", type=str, help='folder for segmentation label image')
    parser.add_argument('--label_format', default=".png", type=str, help='the load format for segmentation label image')
    parser.add_argument('--gt_transform', default=True, type=str2bool, help='Map raw label IDs to contiguous training IDs')
    parser.add_argument('--label_mapping', default='0:0,20:1,65:2,74:3,99:4,120:5,135:6,149:7,151:8,156:9,201:10,202:11', type=parse_label_mapping, help="Raw-to-training label mapping")
    parser.add_argument('--num_classes', default=12, type=int, help='')
    parser.add_argument('--class_names', default=['background', 'fleece','hedge','net2dgreen','net3dgray','net3dgreen','net3dyellow', 'persongreen','personyellow', 'tarpgray','tarpgreen','turf'],
                    nargs='+', help='class names in training-ID order')
    # Network Config
    backbone = "mit_b4"
    parser.add_argument('--backbone', default=backbone, type=str, help='the backbone network to load')
    parser.add_argument('--decoder_embed_dim', default=512, type=int, help='')
    # Val Config
    parser.add_argument('--eval_crop_size', default=[512, 512], nargs=2, type=int, help='evaluation crop size: height width')
    parser.add_argument('--eval_stride_rate', default=2/3, type=float, help='')
    parser.add_argument('--eval_scale_array', default=[1.0], nargs='+', type=float, help='evaluation scales')
    parser.add_argument('--is_flip', default=False, type=str2bool, help='enable horizontal-flip evaluation')
    log_dir = f"./checkpoints/log_{dataset_name}_{backbone}"
    parser.add_argument('--log_dir', default=log_dir, type=str, help=' ')
    parser.add_argument('--log_dir_link', default=log_dir, type=str, help='')
    parser.add_argument('--checkpoint_dir', default=os.path.join(log_dir, "weights"), type=str, help='')
    exp_time = time.strftime('%Y_%m_%d_%H_%M_%S', time.localtime())
    parser.add_argument('--log_file', default=os.path.join(log_dir, f"val_{exp_time}.log"), type=str, help='')
    parser.add_argument('--link_log_file', default=os.path.join(log_dir, "val_last1.log"), type=str, help='')

    args = parser.parse_args()
    all_dev = parse_devices(args.devices)

    network = AMDANet(cfg=args, criterion=None, norm_layer=nn.BatchNorm2d)
    data_setting = {'rgb_root': os.path.join(args.dataset_path, args.rgb_folder),
                    'rgb_format': args.rgb_format,
                    'x_root': os.path.join(args.dataset_path, args.x_folder),
                    'x_format': args.x_format,
                    'x_single_channel': args.x_is_single_channel,
                    'gt_root': os.path.join(args.dataset_path, args.label_folder),
                    'gt_format': args.label_format,
                    'transform_gt': args.gt_transform,
                    'label_mapping': args.label_mapping,
                    'class_names': args.class_names,
                    'train_source': os.path.join(args.dataset_path, "train.txt"),
                    'eval_source': os.path.join(args.dataset_path, "test.txt")}
    val_pre = ValPre()
    dataset = RGBXDataset(data_setting, 'val', val_pre)
 
    with torch.no_grad():
        segmentor = SegEvaluator(
            args,
            dataset,
            network,
            all_dev,
            args.verbose,
            args.save_path,
            args.overlay_path,
            args.overlay_alpha,
        )
        print(f"Colorized masks will be saved to: {args.save_path}")
        print(f"Visible-image overlays will be saved to: {args.overlay_path}")
        segmentor.run(args.checkpoint_dir, args.epochs, args.log_file, args.link_log_file)
