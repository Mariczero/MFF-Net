import os
import os.path as osp
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import matplotlib.pyplot as plt
import albumentations as albu
from albumentations.core.transforms_interface import ImageOnlyTransform
from PIL import Image
import random

# 定义类别和调色板
CLASSES = ('Flood', 'Background')
PALETTE = [[255, 255, 255], [0, 0, 0]]

# 定义图像尺寸
ORIGIN_IMG_SIZE = (256, 256)
INPUT_IMG_SIZE = (256, 256)
TEST_IMG_SIZE = (256, 256)

# 定义 _decibel 函数，用于处理 SAR 图像
def _decibel(data: np.ndarray):
    return np.log10(1 + data + 1e-6)

class PerImageNormalization(albu.ImageOnlyTransform):
    """基于每张图像的最小值和最大值进行归一化，将像素值缩放到 [0, 1] 范围内。"""
    def __init__(self, always_apply=False, p=1.0):
        super().__init__(always_apply, p)

    def apply(self, image, **params):
        min_val = image.min()
        max_val = image.max()
        normalized_image = (image - min_val) / (max_val - min_val + 1e-6)
        return normalized_image.astype(np.float32)

# 定义训练数据增强
def get_training_transform():
    train_transform = [
        albu.HorizontalFlip(p=0.5),
        albu.VerticalFlip(p=0.5),
        PerImageNormalization(),
    ]
    return albu.Compose(train_transform)

# 定义验证数据增强
def get_val_transform():
    val_transform = [
        PerImageNormalization(),
    ]
    return albu.Compose(val_transform, additional_targets={'image': 'image', 'mask': 'mask'})

# 定义训练数据的增强函数
def train_aug(img, mask):
    mask = np.where(mask == 255, 1, mask).astype(np.int64)
    aug = get_training_transform()(image=img, mask=mask)
    img, mask = aug['image'], aug['mask']
    return img, mask

# 定义验证数据的增强函数
def val_aug(img, mask):
    mask = np.where(mask == 255, 1, mask).astype(np.int64)
    aug = get_val_transform()(image=img, mask=mask)
    img, mask = aug['image'], aug['mask']
    return img, mask

# 定义数据集类
class SARBuildingDataset(Dataset):
    def __init__(self, data_root='/home/gaoyh/gyh_data/ETCI', mode='train', img_dir='sar', mask_dir='mask',
                 img_suffix='.png', mask_suffix='.png', transform=None, mosaic_ratio=0.25,
                 img_size=ORIGIN_IMG_SIZE):
        self.data_root = data_root
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.mode = mode
        self.mosaic_ratio = mosaic_ratio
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

        mask = np.where(mask == 255, 1, mask).astype(np.int64)
        # 将单通道图像转换为张量，添加通道维度
        img = torch.from_numpy(img).permute(2, 0, 1).float()  # (3, H, W)
        mask = torch.from_numpy(mask).long()  # (H, W)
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

        # 使用 PIL 读取 SAR 图像并转换为灰度图
        img = Image.open(img_name).convert('RGB')  # 转换为灰度图像
        img = img.resize(self.img_size, Image.BILINEAR)  # 调整大小
        img = np.array(img).astype(np.float32)  # 转换为 NumPy 数组
       # img = _decibel(img)  # 应用 _decibel 处理函数

        # 使用 PIL 读取掩码并转换为灰度图
        mask = Image.open(mask_name).convert('L')  # 转换为灰度图像
        mask = mask.resize(self.img_size, Image.NEAREST)  # 调整大小，使用最近邻插值
        mask = np.array(mask).astype(np.uint8)  # 转换为 NumPy 数组

        return img, mask

    def load_mosaic_img_and_mask(self, index):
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
        offset_x = random.randint(start_x, (w - start_x))
        offset_y = random.randint(start_y, (h - start_y))

        crop_size_a = (offset_x, offset_y)
        crop_size_b = (w - offset_x, offset_y)
        crop_size_c = (offset_x, h - offset_y)
        crop_size_d = (w - offset_x, h - offset_y)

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

        top = np.concatenate((img_crop_a, img_crop_b), axis=1)
        bottom = np.concatenate((img_crop_c, img_crop_d), axis=1)
        img = np.concatenate((top, bottom), axis=0)

        top_mask = np.concatenate((mask_crop_a, mask_crop_b), axis=1)
        bottom_mask = np.concatenate((mask_crop_c, mask_crop_d), axis=1)
        mask = np.concatenate((top_mask, bottom_mask), axis=0)

        img = np.ascontiguousarray(img)
        mask = np.ascontiguousarray(mask)

        return img, mask