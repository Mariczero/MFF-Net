import os
import os.path as osp
import pdb

import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import matplotlib.pyplot as plt
import albumentations as albu
from albumentations.core.transforms_interface import ImageOnlyTransform
from PIL import Image
import random
import rasterio
from rasterio.enums import Resampling

# 定义类别和调色板
CLASSES = ('Flood', 'Background')
PALETTE = [[255, 255, 255], [0, 0, 0]]

# 定义图像尺寸
ORIGIN_IMG_SIZE = (512, 512)
INPUT_IMG_SIZE = (512, 512)
TEST_IMG_SIZE = (512, 512)

# 定义 _decibel 函数，用于处理 SAR 图像
def _decibel(data: np.ndarray):
    return np.log10(1 + data + 1e-6)

class PerImageNormalization(albu.ImageOnlyTransform):
    """基于每张图像的最小值和最大值进行归一化，将像素值缩放到 [0, 1] 范围内。"""

    def __init__(self, always_apply=False, p=1.0):
        super().__init__(always_apply, p)

    def apply(self, image, **params):
        # 处理多通道图像
        min_val = image.min(axis=(0, 1), keepdims=True)
        max_val = image.max(axis=(0, 1), keepdims=True)
        normalized_image = (image - min_val) / (max_val - min_val + 1e-6)
        return normalized_image.astype(np.float32)

# 定义训练数据增强
def get_training_transform():
    train_transform = [
        albu.HorizontalFlip(p=0.5),
        albu.VerticalFlip(p=0.5),
        PerImageNormalization(),  # 添加自定义的归一化
        # 你可以在此添加更多的增强操作，如旋转、缩放等
    ]
    return albu.Compose(train_transform)

# 定义验证数据增强
def get_val_transform():
    val_transform = [
        PerImageNormalization(),  # 添加自定义的归一化
    ]
    return albu.Compose(val_transform)

# 定义训练数据的增强函数
def train_aug(img, mask):
    # 将掩码中的 255 映射为 1，其余保持为 0
    mask = np.where(mask == 255, 1, mask).astype(np.int64)
    # 应用数据增强
    aug = get_training_transform()(image=img, mask=mask)
    img, mask = aug['image'], aug['mask']
    return img, mask

# 定义验证数据的增强函数
def val_aug(img, mask):
    # 将掩码中的 255 映射为 1，其余保持为 0
    mask = np.where(mask == 255, 1, mask).astype(np.int64)
    # 应用数据增强
    aug = get_val_transform()(image=img, mask=mask)
    img, mask = aug['image'], aug['mask']
    return img, mask

# 定义数据集类
class SARBuildingDataset(Dataset):
    def __init__(self, data_root='/home/gaoyh/gyh_data/mm_processed', mode='train', img_dir='sar', mask_dir='mask',
                 img_suffix='.tif', mask_suffix='.tif', transform=None, mosaic_ratio=0.25,
                 img_size=ORIGIN_IMG_SIZE):
        self.data_root = data_root
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.mode = mode
        self.mosaic_ratio = mosaic_ratio  # 马赛克增强概率
        self.img_size = img_size
        self.img_ids = self.get_img_ids(self.data_root, self.img_dir, self.mask_dir)

    def __getitem__(self, index):
        p_ratio = random.random()
        if p_ratio > self.mosaic_ratio or self.mode in ['val', 'test']:
            img, mask = self.load_img_and_mask(index)
            if self.transform:
                img, mask = self.transform(img, mask)
        else:
            img, mask = self.load_mosaic_img_and_mask(index)
            if self.transform:
                img, mask = self.transform(img, mask)

        # 确保 mask 的标签值正确映射
        mask = np.where(mask == 255, 1, mask).astype(np.int64)

        # 将图像和掩码转换为张量
        img = torch.from_numpy(img).permute(2, 0, 1).float()  # (C, H, W)
        mask = torch.from_numpy(mask).long()
        img_id = self.img_ids[index]
        results = dict(img_id=img_id, img=img, gt_semantic_seg=mask)
        return results

    def __len__(self):
        return len(self.img_ids)

    def get_img_ids(self, data_root, img_dir, mask_dir):
        img_filename_list = os.listdir(osp.join(data_root, img_dir))
        mask_filename_list = os.listdir(osp.join(data_root, mask_dir))
        assert len(img_filename_list) == len(mask_filename_list), "图像和掩码数量不匹配"
        img_ids = [str(id.split('.')[0]) for id in mask_filename_list]
        return img_ids

    def load_img_and_mask(self, index):
        img_id = self.img_ids[index]
        img_name = osp.join(self.data_root, self.img_dir, img_id + self.img_suffix)
        mask_name = osp.join(self.data_root, self.mask_dir, img_id + self.mask_suffix)

        # 使用 rasterio 读取 SAR 图像
        with rasterio.open(img_name, mode='r') as img_dataset:
            img = img_dataset.read(
                out_shape=(img_dataset.count, self.img_size[0], self.img_size[1]),
                resampling=Resampling.bilinear
            ).astype(np.float32)
            img = np.transpose(img, (1, 2, 0))  # 转换为 (H, W, C)
            # 应用 _decibel 处理函数
            img = _decibel(img)

        # 读取掩码
        with rasterio.open(mask_name, mode='r') as mask_dataset:
            mask = mask_dataset.read(
                out_shape=(self.img_size[0], self.img_size[1]),
                resampling=Resampling.nearest
            ).astype(np.uint8)
            mask = mask.squeeze()

        return img, mask

    def load_mosaic_img_and_mask(self, index):
        # 随机选择 3 个索引，和当前索引组成 4 个图像进行马赛克增强
        indexes = [index] + [random.randint(0, len(self.img_ids) - 1) for _ in range(3)]
        imgs = []
        masks = []
        for idx in indexes:
            img, mask = self.load_img_and_mask(idx)
            imgs.append(img)
            masks.append(mask)

        w = self.img_size[1]
        h = self.img_size[0]

        start_x = w // 4
        start_y = h // 4
        # 拼接中心坐标
        offset_x = random.randint(start_x, (w - start_x))
        offset_y = random.randint(start_y, (h - start_y))

        crop_size_a = (offset_x, offset_y)
        crop_size_b = (w - offset_x, offset_y)
        crop_size_c = (offset_x, h - offset_y)
        crop_size_d = (w - offset_x, h - offset_y)

        # 定义随机裁剪函数
        def random_crop(img, mask, crop_size):
            h_img, w_img = img.shape[:2]
            x = random.randint(0, w_img - crop_size[0])
            y = random.randint(0, h_img - crop_size[1])
            img_crop = img[y:y + crop_size[1], x:x + crop_size[0]]
            mask_crop = mask[y:y + crop_size[1], x:x + crop_size[0]]
            return img_crop, mask_crop

        img_crop_a, mask_crop_a = random_crop(imgs[0], masks[0], crop_size_a)
        img_crop_b, mask_crop_b = random_crop(imgs[1], masks[1], crop_size_b)
        img_crop_c, mask_crop_c = random_crop(imgs[2], masks[2], crop_size_c)
        img_crop_d, mask_crop_d = random_crop(imgs[3], masks[3], crop_size_d)

        # 拼接图像和掩码
        top = np.concatenate((img_crop_a, img_crop_b), axis=1)
        bottom = np.concatenate((img_crop_c, img_crop_d), axis=1)
        img = np.concatenate((top, bottom), axis=0)

        top_mask = np.concatenate((mask_crop_a, mask_crop_b), axis=1)
        bottom_mask = np.concatenate((mask_crop_c, mask_crop_d), axis=1)
        mask = np.concatenate((top_mask, bottom_mask), axis=0)

        # 确保数组是连续的
        img = np.ascontiguousarray(img)
        mask = np.ascontiguousarray(mask)

        return img, mask
