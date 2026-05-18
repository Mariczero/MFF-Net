import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from geoseg.losses import *
from geoseg.datasets.flood_dataset import *
from geoseg.models.MFF-Net_f import *
from catalyst.contrib.nn import Lookahead
from catalyst import utils

class CombinedLoss(nn.Module):
    def __init__(self, num_classes, ignore_index=255, ce_weight=10.0, dice_weight=1.0):
        super(CombinedLoss, self).__init__()
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def dice_loss(self, predictions, targets):
        smooth = 1e-6
        # 创建掩码，忽略 ignore_index
        mask = (targets != self.ignore_index).unsqueeze(1)  # [N, 1, H, W]
        # 将 targets 转为 one-hot 编码
        targets_one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        targets_one_hot = targets_one_hot * mask.float()
        # 预测值通过 Softmax 转为概率分布
        predictions = F.softmax(predictions, dim=1) * mask.float()
        # 计算交集和并集
        intersection = torch.sum(predictions * targets_one_hot, dim=(0, 2, 3))
        union = torch.sum(predictions, dim=(0, 2, 3)) + torch.sum(targets_one_hot, dim=(0, 2, 3))
        # Dice 系数
        dice_score = (2 * intersection + smooth) / (union + smooth)
        # 返回 1 - 平均 Dice 系数作为损失
        return 1 - dice_score.mean()

    def forward(self, predictions, targets):
        ce = self.ce_loss(predictions, targets)
        dice = self.dice_loss(predictions, targets)
        return self.ce_weight * ce + self.dice_weight * dice


# 训练超参数设置
max_epoch = 101
ignore_index = 255
train_batch_size = 12
val_batch_size = 12
lr = 1e-3
weight_decay = 0.0025
backbone_lr = 1e-3
backbone_weight_decay = 0.0025
accumulate_n = 1
num_classes = len(CLASSES)  # 根据您的数据集类别数设置
classes = CLASSES  # 根据您的数据集类别名称设置
weights_name = "UANet_Res250"
weights_path = "model_weights/mmflood_101/{}".format(weights_name)
test_weights_name = "UANet_Res250"
log_name = 'mmflood_12/{}'.format(weights_name)
monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
gpus = [0]
strategy = None
# pretrained_ckpt_path = '/home/gaoyh/MFF-Net/model_weights/mmflood_normalized/UANet_Res250/UANet_Res250.ckpt'
# pretrained_ckpt_path = '/home/gaoyh/MFF-Net/model_weights/poyanghu/UANet_Res250/UANet_Res250.ckpt'
# pretrained_ckpt_path = '/home/gaoyh/MFF-Net/model_weights/mmflood_normalized/UANet_Res250/UANet_Res250.ckpt'
pretrained_ckpt_path = '/home/gaoyh/MFF-Net/model_weights/mmflood_101/UANet_Res250/UANet_Res250.ckpt'
# pretrained_ckpt_path = '/home/gaoyh/MFF-Net/model_weights/mmflood_21/UANet_Res250/UANet_Res250.ckpt'
resume_ckpt_path = None
# CUDA_VISIBLE_DEVICES=0 python train_flood.py -c config/mmflood/MFF-Net_f.py
# 40 11
net = UANet_Res250(channel=32, num_classes=num_classes)
# 定义损失函数
# loss = nn.CrossEntropyLoss(ignore_index=ignore_index)
#
# use_aux_loss = False
loss = CombinedLoss(ignore_index=ignore_index,num_classes=num_classes)
# python test_flood.py -c config/mmflood/MFF-Net_f.py -o test_results/flood_events --rgb
use_aux_loss = False
# 定义数据集和数据加载器
# data_root = '/root/autodl-tmp/mm_processed'

data_root = '/home/gaoyh/data/mm_processed'

train_dataset = SARBuildingDataset(
    data_root=os.path.join(data_root, 'train'),
    mode='train',
    img_dir='sar',
    mask_dir='mask',
    img_suffix='.tif',
    mask_suffix='.tif',
    transform=train_aug,
    mosaic_ratio=0.25,
    img_size=(512, 512)
)

val_dataset = SARBuildingDataset(
    data_root=os.path.join(data_root, 'val'),
    mode='val',
    img_dir='sar',
    mask_dir='mask',
    img_suffix='.tif',
    mask_suffix='.tif',
    transform=val_aug,
    mosaic_ratio=0.0,
    img_size=(512, 512)
)

test_dataset = SARBuildingDataset(
    data_root=os.path.join(data_root, 'test'),
    mode='test',
    img_dir='sar',
    mask_dir='mask',
    img_suffix='.tif',
    mask_suffix='.tif',
    transform=val_aug,
    mosaic_ratio=0.0,
    img_size=(512, 512)
)

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=train_batch_size,
    num_workers=4,
    pin_memory=True,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=val_batch_size,
    num_workers=4,
    shuffle=False,
    pin_memory=True,
    drop_last=False
)

# 定义优化器和学习率调度器
layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
net_params = utils.process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
