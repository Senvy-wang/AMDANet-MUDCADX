import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from utils.pyt_utils import ensure_dir, parse_devices
from engine.logger import get_logger
from dataloader.RGBXDataset import RGBXDataset
from models.model import AMDANet
from dataloader.dataloader import ValPre
from utils.cli import parse_label_mapping, str2bool
from utils.metric import compute_score, hist_info

logger = get_logger()

class AUCEvaluator:
    def __init__(self, config, dataset, network, device):
        self.config = config
        self.dataset = dataset
        self.network = network
        self.device = device
        self.class_num = config.num_classes
        self.eval_crop_size = config.eval_crop_size
        self.eval_stride_rate = config.eval_stride_rate
        self.multi_scales = config.eval_scale_array
        self.is_flip = config.is_flip
        
        # Streaming AUC statistics to avoid storing all test pixels.
        self.auc_bins = 4096
        self.auc_positive_hist = np.zeros(
            (self.class_num, self.auc_bins), dtype=np.int64
        )
        self.auc_negative_hist = np.zeros(
            (self.class_num, self.auc_bins), dtype=np.int64
        )
        self.total_inference_time = 0.0
        self.total_images = 0
        self.ignore_label = 255  # Invalid pixels are excluded from evaluation.
        self.confusion_matrix = np.zeros(
            (self.class_num, self.class_num), dtype=np.float64
        )
        self.total_labeled = 0
        self.total_correct = 0
    
    def sliding_eval_rgbX(self, img, modal_x, crop_size, stride_rate):
        from timm.models.layers import to_2tuple
        import cv2
        from utils.transforms import pad_image_to_shape, normalize
        
        crop_size = to_2tuple(crop_size)
        ori_rows, ori_cols, _ = img.shape
        processed_pred = np.zeros((ori_rows, ori_cols, self.class_num), dtype=np.float32)

        for s in self.multi_scales:
            img_scale = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
            if len(modal_x.shape) == 2:
                modal_x_scale = cv2.resize(modal_x, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
            else:
                modal_x_scale = cv2.resize(modal_x, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)

            new_rows, new_cols, _ = img_scale.shape
            
            def process_image(img, modal_x, crop_size=None):
                p_img = img
                p_modal_x = modal_x
            
                if img.shape[2] < 3:
                    im_b = p_img
                    im_g = p_img
                    im_r = p_img
                    p_img = np.concatenate((im_b, im_g, im_r), axis=2)
            
                p_img = normalize(p_img)
                p_modal_x = normalize(p_modal_x)
            
                if crop_size is not None:
                    p_img, margin = pad_image_to_shape(p_img, crop_size, cv2.BORDER_CONSTANT, value=0)
                    p_modal_x, _ = pad_image_to_shape(p_modal_x, crop_size, cv2.BORDER_CONSTANT, value=0)
                    p_img = p_img.transpose(2, 0, 1)
                    if len(modal_x.shape) == 2:
                        p_modal_x = p_modal_x[np.newaxis, ...]
                    else:
                        p_modal_x = p_modal_x.transpose(2, 0, 1)
                
                    return p_img, p_modal_x, margin
            
                p_img = p_img.transpose(2, 0, 1)

                if len(modal_x.shape) == 2:
                    p_modal_x = p_modal_x[np.newaxis, ...]
                else:
                    p_modal_x = p_modal_x.transpose(2, 0, 1)
            
                return p_img, p_modal_x
            
            def val_func_process_rgbX(input_data, input_modal_x):
                input_data = np.ascontiguousarray(input_data[None, :, :, :], dtype=np.float32)
                input_data = torch.FloatTensor(input_data).cuda(self.device)
            
                input_modal_x = np.ascontiguousarray(input_modal_x[None, :, :, :], dtype=np.float32)
                input_modal_x = torch.FloatTensor(input_modal_x).cuda(self.device)
            
                with torch.cuda.device(input_data.get_device()):
                    self.network.eval()
                    self.network.to(input_data.get_device())
                    with torch.no_grad():
                        score, _, Fus_img, _ = self.network(input_data, input_modal_x)
                        score = score[0]
                        if self.is_flip:
                            input_data = input_data.flip(-1)
                            input_modal_x = input_modal_x.flip(-1)
                            score_flip, _, _, _ = self.network(input_data, input_modal_x)
                            score_flip = score_flip[0]
                            score += score_flip.flip(-1)
                        score = torch.exp(score)
                        # Add a small value to avoid numerical underflow.
                        score = score + 1e-8
            
                return score
            
            if new_cols <= crop_size[1] or new_rows <= crop_size[0]:
                input_data, input_modal_x, margin = process_image(img_scale, modal_x_scale, crop_size)
                score = val_func_process_rgbX(input_data, input_modal_x)
                score = score[:, margin[0]:(score.shape[1] - margin[1]), margin[2]:(score.shape[2] - margin[3])]
            else:
                stride = (int(np.ceil(crop_size[0] * stride_rate)), int(np.ceil(crop_size[1] * stride_rate)))
                img_pad, margin = pad_image_to_shape(img_scale, crop_size, cv2.BORDER_CONSTANT, value=0)
                modal_x_pad, _ = pad_image_to_shape(modal_x_scale, crop_size, cv2.BORDER_CONSTANT, value=0)

                pad_rows = img_pad.shape[0]
                pad_cols = img_pad.shape[1]
                r_grid = int(np.ceil((pad_rows - crop_size[0]) / stride[0])) + 1
                c_grid = int(np.ceil((pad_cols - crop_size[1]) / stride[1])) + 1
                data_scale = torch.zeros(self.class_num, pad_rows, pad_cols).cuda(self.device)

                for grid_yidx in range(r_grid):
                    for grid_xidx in range(c_grid):
                        s_x = grid_xidx * stride[0]
                        s_y = grid_yidx * stride[1]
                        e_x = min(s_x + crop_size[0], pad_cols)
                        e_y = min(s_y + crop_size[1], pad_rows)
                        s_x = e_x - crop_size[0]
                        s_y = e_y - crop_size[1]
                        img_sub = img_pad[s_y:e_y, s_x: e_x, :]
                        if len(modal_x_pad.shape) == 2:
                            modal_x_sub = modal_x_pad[s_y:e_y, s_x: e_x]
                        else:
                            modal_x_sub = modal_x_pad[s_y:e_y, s_x: e_x,:]

                        input_data, input_modal_x, tmargin = process_image(img_sub, modal_x_sub, crop_size)
                        temp_score = val_func_process_rgbX(input_data, input_modal_x)
                        
                        temp_score = temp_score[:, tmargin[0]:(temp_score.shape[1] - tmargin[1]),
                                                tmargin[2]:(temp_score.shape[2] - tmargin[3])]
                        data_scale[:, s_y: e_y, s_x: e_x] += temp_score
                score = data_scale
                score = score[:, margin[0]:(score.shape[1] - margin[1]),
                        margin[2]:(score.shape[2] - margin[3])]

            score = score.permute(1, 2, 0)
            data_output = cv2.resize(score.cpu().numpy(), (ori_cols, ori_rows), interpolation=cv2.INTER_LINEAR)

            processed_pred += data_output
        
        return processed_pred
    

    def _update_auc_hist(self, probs, labels):
        """Accumulate AUC histogram statistics without storing all pixels."""
        valid = (labels >= 0) & (labels < self.class_num) & (labels != self.ignore_label)
        probs = probs[valid]
        labels = labels[valid]

        if len(labels) == 0:
            return

        for cls in range(self.class_num):
            scores = probs[:, cls]
            bins = np.clip(
                (scores * (self.auc_bins - 1)).astype(np.int64),
                0,
                self.auc_bins - 1
            )

            pos = labels == cls
            neg = labels != cls

            if np.any(pos):
                self.auc_positive_hist[cls] += np.bincount(
                    bins[pos], minlength=self.auc_bins
                )

            if np.any(neg):
                self.auc_negative_hist[cls] += np.bincount(
                    bins[neg], minlength=self.auc_bins
                )

    def _compute_auc_from_hist(self):
        auc_scores = []

        for cls in range(self.class_num):
            pos_hist = self.auc_positive_hist[cls]
            neg_hist = self.auc_negative_hist[cls]

            pos_total = pos_hist.sum()
            neg_total = neg_hist.sum()

            if pos_total == 0 or neg_total == 0:
                auc_scores.append(np.nan)
                continue

            tp = np.cumsum(pos_hist[::-1])
            fp = np.cumsum(neg_hist[::-1])

            tpr = tp / pos_total
            fpr = fp / neg_total

            auc_scores.append(float(np.trapz(tpr, fpr)))

        return auc_scores

    def evaluate(self):
        total_start_time = time.time()
        
        for idx in range(len(self.dataset)):
            data = self.dataset[idx]
            img = data['data']
            label = data['label']
            modal_x = data['modal_x']
            
            inference_start = time.time()
            probs = self.sliding_eval_rgbX(img, modal_x, self.eval_crop_size, self.eval_stride_rate)
            inference_end = time.time()
            self.total_inference_time += (inference_end - inference_start)
            self.total_images += 1
            
            # Avoid division by zero when normalizing probabilities.
            sum_probs = np.sum(probs, axis=2, keepdims=True)
            # Replace zero denominators with one.
            sum_probs[sum_probs == 0] = 1.0
            probs = probs / sum_probs

            # Accumulate the confusion matrix for IoU and mIoU.
            pred = np.argmax(probs, axis=2).astype(np.int64)
            hist, labeled, correct = hist_info(self.class_num, pred, label)
            self.confusion_matrix += hist
            self.total_labeled += labeled
            self.total_correct += correct
            
            # Exclude ignore-label pixels from AUC calculation.
            flat_probs = probs.reshape(-1, self.class_num)
            flat_label = label.flatten()
            # Keep labels in the valid range [0, num_classes - 1].
            valid_mask = (flat_label >= 0) & (flat_label < self.class_num) & (flat_label != self.ignore_label)
            flat_probs = flat_probs[valid_mask]
            flat_label = flat_label[valid_mask]
            
            if len(flat_label) == 0:
                print(f"Warning: Image {idx} has no valid labels, skip")
                continue
            
            # Update streaming AUC statistics.
            self._update_auc_hist(flat_probs, flat_label)
            
            if (idx + 1) % 10 == 0:
                print(f"Processed {idx + 1}/{len(self.dataset)} images")
        
        # Calculate per-class AUC from streaming histograms.
        auc_scores = self._compute_auc_from_hist()

        valid_auc_scores = [score for score in auc_scores if not np.isnan(score)]
        mAUC = np.mean(valid_auc_scores) if valid_auc_scores else 0.0

        # Calculate IoU-based segmentation metrics.
        (
            iou_scores,
            mIoU,
            mIoU_no_background,
            frequency_weighted_iou,
            mean_pixel_accuracy,
            pixel_accuracy,
            class_accuracy,
        ) = compute_score(
            self.confusion_matrix, self.total_correct, self.total_labeled
        )
        
        # Summarize inference time.
        total_evaluation_time = time.time() - total_start_time
        avg_inference_time = self.total_inference_time / self.total_images if self.total_images > 0 else 0.0
        
        # Print evaluation results.
        print("\n" + "="*50)
        print("AUC, IoU, mIoU and Time Evaluation Results")
        print("="*50)
        
        print("\nAUC per class:")
        for cls, auc in enumerate(auc_scores):
            cls_name = self.config.class_names[cls] if cls < len(self.config.class_names) else f"Class {cls}"
            if not np.isnan(auc):
                print(f"{cls_name}: {auc:.6f}")
            else:
                print(f"{cls_name}: NaN (no valid samples)")
        
        print(f"\nmAUC: {mAUC:.6f}")

        print("\nIoU per class:")
        for cls, iou in enumerate(iou_scores):
            cls_name = (
                self.config.class_names[cls]
                if cls < len(self.config.class_names)
                else f"Class {cls}"
            )
            if not np.isnan(iou):
                print(f"{cls_name}: {iou:.6f}")
            else:
                print(f"{cls_name}: NaN (no valid samples)")

        print(f"\nmIoU (all classes): {mIoU:.6f}")
        print(f"mIoU (without background): {mIoU_no_background:.6f}")
        print(f"Frequency-weighted IoU: {frequency_weighted_iou:.6f}")
        print(f"Mean pixel accuracy: {mean_pixel_accuracy:.6f}")
        print(f"Pixel accuracy: {pixel_accuracy:.6f}")
        
        print("\nTiming Results:")
        print(f"Total evaluation time: {total_evaluation_time:.4f} seconds")
        print(f"Total inference time: {self.total_inference_time:.4f} seconds")
        print(f"Number of images: {self.total_images}")
        print(f"Average inference time per image: {avg_inference_time:.4f} seconds")
        print(f"FPS: {1.0 / avg_inference_time:.2f}" if avg_inference_time > 0 else "FPS: N/A")
        print("="*50)
        
        return {
            'auc_scores': auc_scores,
            'mAUC': mAUC,
            'iou_scores': iou_scores,
            'mIoU': mIoU,
            'mIoU_no_background': mIoU_no_background,
            'frequency_weighted_iou': frequency_weighted_iou,
            'mean_pixel_accuracy': mean_pixel_accuracy,
            'pixel_accuracy': pixel_accuracy,
            'class_accuracy': class_accuracy,
            'total_evaluation_time': total_evaluation_time,
            'total_inference_time': self.total_inference_time,
            'avg_inference_time': avg_inference_time,
            'total_images': self.total_images
        }

def main():
    dataset_name = "MUDCAD_X"
    parser = argparse.ArgumentParser()
    parser.add_argument('-e', '--epochs', default='335', type=str)
    parser.add_argument('-d', '--devices', default='0', type=str)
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
    parser.add_argument('--class_names',
                        default=['background', 'fleece', 'hedge', 'net2dgreen', 'net3dgray', 'net3dgreen', 'net3dyellow', 'persongreen', 'personyellow', 'tarpgray', 'tarpgreen', 'turf'],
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
    parser.add_argument('--checkpoint_dir', default=os.path.join(log_dir, "weights"), type=str, help='')
    parser.add_argument('--result_file', default=None, type=str,
                        help='optional output text file for all evaluation metrics')
    
    args = parser.parse_args()
    all_dev = parse_devices(args.devices)
    
    # Load network
    network = AMDANet(cfg=args, criterion=None, norm_layer=nn.BatchNorm2d)
    
    # Load checkpoint
    checkpoint_path = os.path.join(args.checkpoint_dir, f"epoch-{args.epochs}.pth")
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=torch.device('cpu'))
    # Support checkpoints saved by either single-GPU or distributed training.
    if 'model' in checkpoint:
        network.load_state_dict(checkpoint['model'])
    else:
        network.load_state_dict(checkpoint)
    network = network.cuda(all_dev[0])
    
    # Prepare dataset
    data_setting = {
        'rgb_root': os.path.join(args.dataset_path, args.rgb_folder),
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
        'eval_source': os.path.join(args.dataset_path, "test.txt")
    }
    
    val_pre = ValPre()
    dataset = RGBXDataset(data_setting, 'val', val_pre)
    
    # Create evaluator
    evaluator = AUCEvaluator(args, dataset, network, all_dev[0])
    
    # Run evaluation
    results = evaluator.evaluate()
    
    # Save results to file
    result_file = args.result_file or os.path.join(
        "results", f"evaluation_results_{dataset_name}_{args.epochs}.txt"
    )
    result_dir = os.path.dirname(result_file)
    if result_dir:
        ensure_dir(result_dir)
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write("AUC, IoU, mIoU and Time Evaluation Results\n")
        f.write("="*50 + "\n\n")
        
        f.write("AUC per class:\n")
        for i, auc in enumerate(results['auc_scores']):
            cls_name = args.class_names[i] if i < len(args.class_names) else f"Class {i}"
            if not np.isnan(auc):
                f.write(f"{cls_name}: {auc:.6f}\n")
            else:
                f.write(f"{cls_name}: NaN\n")
        
        f.write(f"\nmAUC: {results['mAUC']:.6f}\n")

        f.write("\nIoU per class:\n")
        for i, iou in enumerate(results['iou_scores']):
            cls_name = args.class_names[i] if i < len(args.class_names) else f"Class {i}"
            if not np.isnan(iou):
                f.write(f"{cls_name}: {iou:.6f}\n")
            else:
                f.write(f"{cls_name}: NaN\n")

        f.write(f"\nmIoU (all classes): {results['mIoU']:.6f}\n")
        f.write(
            "mIoU (without background): "
            f"{results['mIoU_no_background']:.6f}\n"
        )
        f.write(
            "Frequency-weighted IoU: "
            f"{results['frequency_weighted_iou']:.6f}\n"
        )
        f.write(
            "Mean pixel accuracy: "
            f"{results['mean_pixel_accuracy']:.6f}\n"
        )
        f.write(f"Pixel accuracy: {results['pixel_accuracy']:.6f}\n")
        
        f.write("\nTiming Results:\n")
        f.write(f"Total evaluation time: {results['total_evaluation_time']:.4f} seconds\n")
        f.write(f"Total inference time: {results['total_inference_time']:.4f} seconds\n")
        f.write(f"Number of images: {results['total_images']}\n")
        f.write(f"Average inference time per image: {results['avg_inference_time']:.4f} seconds\n")
        f.write(f"FPS: {1.0 / results['avg_inference_time']:.2f}\n" if results['avg_inference_time'] > 0 else "FPS: N/A\n")
    
    print(f"\nResults saved to {result_file}")

if __name__ == "__main__":
    main()
