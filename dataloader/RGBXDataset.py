import os
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.utils.data as data


MUDCAD_X_LABEL_MAPPING = {
    0: 0,
    20: 1,
    65: 2,
    74: 3,
    99: 4,
    120: 5,
    135: 6,
    149: 7,
    151: 8,
    156: 9,
    201: 10,
    202: 11,
}


class RGBXDataset(data.Dataset):
    def __init__(self, setting, split_name, preprocess=None, file_length=None):
        super().__init__()
        self._split_name = split_name
        self._rgb_path = setting["rgb_root"]
        self._rgb_format = setting["rgb_format"]
        self._gt_path = setting["gt_root"]
        self._gt_format = setting["gt_format"]
        self._transform_gt = setting["transform_gt"]
        self._label_mapping: Optional[Dict[int, int]] = setting.get(
            "label_mapping", MUDCAD_X_LABEL_MAPPING
        )
        self._x_path = setting["x_root"]
        self._x_format = setting["x_format"]
        self._x_single_channel = setting["x_single_channel"]
        self._train_source = setting["train_source"]
        self._eval_source = setting["eval_source"]
        self.class_names = setting["class_names"]
        self._file_names = self._get_file_names(split_name)
        self._file_length = file_length
        self.preprocess = preprocess

    def __len__(self):
        if self._file_length is not None:
            return self._file_length
        return len(self._file_names)

    def __getitem__(self, index):
        if self._file_length is not None:
            item_name = self._construct_new_file_names(self._file_length)[index]
        else:
            item_name = self._file_names[index]

        rgb_path = os.path.join(self._rgb_path, item_name + self._rgb_format)
        x_path = os.path.join(self._x_path, item_name + self._x_format)
        gt_path = os.path.join(self._gt_path, item_name + self._gt_format)

        rgb = self._open_image(rgb_path, "RGB")

        if self._x_single_channel:
            x = self._open_image(x_path, "Gray")
            x = cv2.merge([x, x, x])
        else:
            x = self._open_image(x_path, "RGB")

        gt = self._open_image(gt_path, "Gray", dtype=np.uint8)

        if self._transform_gt:
            gt = self._gt_transform(gt, self._label_mapping)

        if self.preprocess is not None and self._split_name == "train":
            rgb, gt, x, mask = self.preprocess(rgb, gt, x)
            rgb = torch.from_numpy(np.ascontiguousarray(rgb)).float()
            gt = torch.from_numpy(np.ascontiguousarray(gt)).long()
            x = torch.from_numpy(np.ascontiguousarray(x)).float()
            return {
                "data": rgb,
                "label": gt,
                "modal_x": x,
                "Mask": mask,
                "fn": str(item_name),
                "n": len(self._file_names),
            }

        if self.preprocess is not None and self._split_name == "val":
            rgb, gt, x = self.preprocess(rgb, gt, x)

        return {
            "data": rgb,
            "label": gt,
            "modal_x": x,
            "fn": str(item_name),
            "n": len(self._file_names),
        }

    def _get_file_names(self, split_name):
        if split_name not in {"train", "val"}:
            raise ValueError(f"Unsupported split: {split_name}")

        source = self._train_source if split_name == "train" else self._eval_source
        with open(source, "r", encoding="utf-8") as file:
            return [line.strip() for line in file if line.strip()]

    def _construct_new_file_names(self, length):
        if not isinstance(length, int):
            raise TypeError("file_length must be an integer")

        files_len = len(self._file_names)
        if files_len == 0:
            raise RuntimeError("The selected split file contains no samples.")

        new_file_names = self._file_names * (length // files_len)
        rand_indices = torch.randperm(files_len).tolist()
        new_indices = rand_indices[: length % files_len]
        new_file_names += [self._file_names[i] for i in new_indices]
        return new_file_names

    def get_length(self):
        return self.__len__()

    @staticmethod
    def _open_image(filepath, mode="Gray", dtype=np.float32):
        if mode == "RGB":
            image = cv2.imread(filepath, cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Image cannot be opened: {filepath}")
            image = np.asarray(image, dtype=dtype)
            return image[:, :, [2, 1, 0]]

        image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Image cannot be opened: {filepath}")
        return np.asarray(image, dtype=dtype)

    @staticmethod
    def _gt_transform(gt, id_mapping):
        if not id_mapping:
            raise ValueError(
                "gt_transform is enabled, but label_mapping is empty. "
                "Disable gt_transform for contiguous labels or provide a mapping."
            )

        gt_mapped = np.full(gt.shape, 255, dtype=np.int64)
        for old_id, new_id in id_mapping.items():
            gt_mapped[gt == old_id] = new_id

        original_ids = np.unique(gt)
        unmapped = [
            int(label_id)
            for label_id in original_ids
            if int(label_id) not in id_mapping and int(label_id) != 255
        ]
        if unmapped:
            print(
                "Warning: unmapped label IDs "
                f"{unmapped} were converted to the ignore label 255."
            )

        return gt_mapped

    @classmethod
    def get_class_colors(cls):
        def uint82bin(number, count=8):
            return "".join(
                str((number >> shift) & 1)
                for shift in range(count - 1, -1, -1)
            )

        color_map = np.zeros((41, 3), dtype=np.uint8)
        for index in range(41):
            red, green, blue = 0, 0, 0
            color_id = index
            for bit in range(7):
                binary_id = uint82bin(color_id)
                red ^= np.uint8(binary_id[-1]) << (7 - bit)
                green ^= np.uint8(binary_id[-2]) << (7 - bit)
                blue ^= np.uint8(binary_id[-3]) << (7 - bit)
                color_id >>= 3
            color_map[index] = [red, green, blue]
        return color_map.tolist()
