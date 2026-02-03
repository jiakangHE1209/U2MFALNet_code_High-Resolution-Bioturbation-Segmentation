import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import warnings
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import pandas as pd
import time
import math
import random
from torchvision import transforms as T
from torchvision.transforms import functional as F_t


warnings.filterwarnings("ignore")
torch.manual_seed(17)
import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2

# 自定义数据集
class SegmentationDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size=224):
        self.img_size = img_size
        self.ids = os.listdir(images_dir)
        self.images_fps = [os.path.join(images_dir, image_id) for image_id in self.ids]
        self.masks_fps = [os.path.join(masks_dir, image_id) for image_id in self.ids]

        # 基本转换
        self.base_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __getitem__(self, i):
        # 读取图像
        image = Image.open(self.images_fps[i]).convert('RGB')
        mask = Image.open(self.masks_fps[i]).convert('L')  # 转换为灰度图

        # 应用相同的随机变换
        if random.random() > 0.5:
            image = F_t.hflip(image)
            mask = F_t.hflip(mask)

        if random.random() > 0.5:
            image = F_t.vflip(image)
            mask = F_t.vflip(mask)

        # 调整大小
        image = F_t.resize(image, (self.img_size, self.img_size))
        mask = F_t.resize(mask, (self.img_size, self.img_size), interpolation=Image.NEAREST)

        # 应用基本转换
        image = self.base_transform(image)
        mask = torch.from_numpy(np.array(mask)).long()

        return image, mask

    def __len__(self):
        return len(self.ids)

class ASPP(nn.Module):
    def __init__(self, in_channel=512, depth=256):
        super(ASPP, self).__init__()
        self.mean = nn.AdaptiveAvgPool2d((1, 1))
        self.conv = nn.Conv2d(in_channel, depth, 1, 1)
        self.atrous_block1 = nn.Conv2d(in_channel, depth, 1, 1)
        self.atrous_block6 = nn.Conv2d(in_channel, depth, 3, 1, padding=6, dilation=6)
        self.atrous_block12 = nn.Conv2d(in_channel, depth, 3, 1, padding=12, dilation=12)
        self.atrous_block18 = nn.Conv2d(in_channel, depth, 3, 1, padding=18, dilation=18)
        self.conv_1x1_output = nn.Conv2d(depth * 5, depth, 1, 1)

    def forward(self, x):
        size = x.shape[2:]

        # 全局平均池化分支
        image_features = self.mean(x)
        image_features = self.conv(image_features)
        image_features = F.interpolate(image_features, size=size, mode='bilinear', align_corners=True)

        # 不同空洞率的卷积分支
        atrous_block1 = self.atrous_block1(x)
        atrous_block6 = self.atrous_block6(x)
        atrous_block12 = self.atrous_block12(x)
        atrous_block18 = self.atrous_block18(x)

        # 融合所有分支
        net = self.conv_1x1_output(torch.cat([
            image_features, atrous_block1, atrous_block6, atrous_block12, atrous_block18
        ], dim=1))
        return net
    
# LKA注意力模块
class AttentionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)  # depth-wise conv
        self.conv_spatial = nn.Conv2d(dim, dim, 7, stride=1, padding=9, groups=dim, dilation=3)  # dilated conv
        self.conv1 = nn.Conv2d(dim, dim, 1)  # 1x1 conv

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)
        attn = self.conv_spatial(attn)
        attn = self.conv1(attn)
        return u * attn

# 修复损失函数以处理8个输出
class SurfaceAwareLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3):
        super(SurfaceAwareLoss, self).__init__()
        self.alpha = alpha  # 边缘感知损失的权重
        self.beta = beta  # Dice损失的权重

    def dice_loss(self, pred, target):
        """
        计算多类别的Dice损失
        """
        smooth = 1.0
        # 将预测和目标转换为one-hot编码
        num_classes = pred.shape[1]
        target_onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()

        # 计算交集和并集
        intersection = torch.sum(pred * target_onehot, dim=(2, 3))
        union = torch.sum(pred, dim=(2, 3)) + torch.sum(target_onehot, dim=(2, 3))

        # 计算Dice系数
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice

        # 平均所有类别和批次
        return dice_loss.mean()

    def edge_aware_loss(self, pred, target):
        """
        计算边缘感知的交叉熵损失
        """
        # 计算边缘权重图
        target_np = target.cpu().numpy()
        weights = np.ones_like(target_np)

        for i in range(target_np.shape[0]):
            # 计算边缘图
            edges = cv2.Canny((target_np[i] * 255).astype(np.uint8), 100, 200) / 255
            # 膨胀边缘
            kernel = np.ones((3, 3), np.uint8)
            dilated_edges = cv2.dilate(edges, kernel, iterations=1)
            # 创建权重图（边缘区域权重更高）
            weights[i] = 1 + dilated_edges * 4  # 边缘区域权重为5，非边缘区域为1

        weights = torch.from_numpy(weights).float().to(pred.device)

        # 计算交叉熵损失
        ce_loss = F.cross_entropy(pred, target, reduction='none')

        # 应用权重
        weighted_ce = (ce_loss * weights).mean()

        return weighted_ce

    def forward(self, preds, target):
        """
        计算总损失
        preds: 模型输出列表，包含8个元素（d0到d6加上d_fpn）
        target: 目标标签，形状为 [batch, H, W]
        """
        # 处理不同数量的输出
        if not isinstance(preds, (list, tuple)):
            # 如果只有一个输出，所有输出都使用它
            d0 = preds
            d1, d2, d3, d4, d5, d6, d7 = d0, d0, d0, d0, d0, d0, d0
        elif len(preds) == 8:
            # 模型返回8个输出：d0, d1, d2, d3, d4, d5, d6, d_fpn
            d0, d1, d2, d3, d4, d5, d6, d7 = preds
        else:
            # 处理其他情况
            d0 = preds[0]
            if len(preds) >= 8:
                d1, d2, d3, d4, d5, d6, d7 = preds[1:8]
            else:
                # 填充不足的部分
                d1 = preds[1] if len(preds) > 1 else d0
                d2 = preds[2] if len(preds) > 2 else d0
                d3 = preds[3] if len(preds) > 3 else d0
                d4 = preds[4] if len(preds) > 4 else d0
                d5 = preds[5] if len(preds) > 5 else d0
                d6 = preds[6] if len(preds) > 6 else d0
                d7 = preds[7] if len(preds) > 7 else d0

        # 主输出损失
        loss0_edge = self.edge_aware_loss(d0, target)
        loss0_dice = self.dice_loss(d0, target)
        loss0 = self.alpha * loss0_edge + self.beta * loss0_dice

        # 辅助输出损失（包括FPN输出d7）
        loss1 = self.edge_aware_loss(d1, target)
        loss2 = self.edge_aware_loss(d2, target)
        loss3 = self.edge_aware_loss(d3, target)
        loss4 = self.edge_aware_loss(d4, target)
        loss5 = self.edge_aware_loss(d5, target)
        loss6 = self.edge_aware_loss(d6, target)
        loss7 = self.edge_aware_loss(d7, target)  # FPN输出

        total_loss = loss0 + 0.5 * (loss1 + loss2 + loss3 + loss4 + loss5 + loss6 + loss7)
        return total_loss

# 上采样函数
def _upsample_like(src, tar):
    return F.interpolate(src, size=tar.shape[2:], mode='bilinear', align_corners=True)


# REBNCONV模块（不添加注意力）
class REBNCONV(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, dirate=1):
        super(REBNCONV, self).__init__()
        self.conv_s1 = nn.Conv2d(in_ch, out_ch, 3, padding=1 * dirate, dilation=1 * dirate)
        self.bn_s1 = nn.BatchNorm2d(out_ch)
        self.relu_s1 = nn.ReLU(inplace=True)

    def forward(self, x):
        hx = x
        xout = self.relu_s1(self.bn_s1(self.conv_s1(hx)))
        return xout

# RSU模块（仅在输出添加注意力）
class RSU7(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU7, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)

        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dirate=1)
        self.pool1 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool2 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool3 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool4 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv5 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool5 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv6 = REBNCONV(mid_ch, mid_ch, dirate=1)

        self.rebnconv7 = REBNCONV(mid_ch, mid_ch, dirate=2)

        self.rebnconv6d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv5d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv4d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)

        # 仅在RSU输出添加注意力
        self.attention = AttentionModule(out_ch)

    def forward(self, x):
        hx = x
        hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin)
        hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx)
        hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx)
        hx = self.pool3(hx3)
        hx4 = self.rebnconv4(hx)
        hx = self.pool4(hx4)
        hx5 = self.rebnconv5(hx)
        hx = self.pool5(hx5)
        hx6 = self.rebnconv6(hx)

        hx7 = self.rebnconv7(hx6)

        hx6d = self.rebnconv6d(torch.cat((hx7, hx6), 1))
        hx6dup = _upsample_like(hx6d, hx5)
        hx5d = self.rebnconv5d(torch.cat((hx6dup, hx5), 1))
        hx5dup = _upsample_like(hx5d, hx4)
        hx4d = self.rebnconv4d(torch.cat((hx5dup, hx4), 1))
        hx4dup = _upsample_like(hx4d, hx3)
        hx3d = self.rebnconv3d(torch.cat((hx4dup, hx3), 1))
        hx3dup = _upsample_like(hx3d, hx2)
        hx2d = self.rebnconv2d(torch.cat((hx3dup, hx2), 1))
        hx2dup = _upsample_like(hx2d, hx1)
        hx1d = self.rebnconv1d(torch.cat((hx2dup, hx1), 1))
        # 应用注意力
        return self.attention(hx1d + hxin)

class RSU6(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU6, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dirate=1)
        self.pool1 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool2 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool3 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool4 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv5 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.rebnconv6 = REBNCONV(mid_ch, mid_ch, dirate=2)
        self.rebnconv5d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv4d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)
        # 在RSU输出后添加注意力
        self.attention = AttentionModule(out_ch)

    def forward(self, x):
        hx = x
        hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin)
        hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx)
        hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx)
        hx = self.pool3(hx3)
        hx4 = self.rebnconv4(hx)
        hx = self.pool4(hx4)
        hx5 = self.rebnconv5(hx)
        hx6 = self.rebnconv6(hx5)
        hx5d = self.rebnconv5d(torch.cat((hx6, hx5), 1))
        hx5dup = _upsample_like(hx5d, hx4)
        hx4d = self.rebnconv4d(torch.cat((hx5dup, hx4), 1))
        hx4dup = _upsample_like(hx4d, hx3)
        hx3d = self.rebnconv3d(torch.cat((hx4dup, hx3), 1))
        hx3dup = _upsample_like(hx3d, hx2)
        hx2d = self.rebnconv2d(torch.cat((hx3dup, hx2), 1))
        hx2dup = _upsample_like(hx2d, hx1)
        hx1d = self.rebnconv1d(torch.cat((hx2dup, hx1), 1))
        # 应用注意力
        return self.attention(hx1d + hxin)

class RSU5(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU5, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dirate=1)
        self.pool1 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool2 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool3 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.rebnconv5 = REBNCONV(mid_ch, mid_ch, dirate=2)
        self.rebnconv4d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)
        # 在RSU输出后添加注意力
        self.attention = AttentionModule(out_ch)

    def forward(self, x):
        hx = x
        hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin)
        hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx)
        hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx)
        hx = self.pool3(hx3)
        hx4 = self.rebnconv4(hx)
        hx5 = self.rebnconv5(hx4)
        hx4d = self.rebnconv4d(torch.cat((hx5, hx4), 1))
        hx4dup = _upsample_like(hx4d, hx3)
        hx3d = self.rebnconv3d(torch.cat((hx4dup, hx3), 1))
        hx3dup = _upsample_like(hx3d, hx2)
        hx2d = self.rebnconv2d(torch.cat((hx3dup, hx2), 1))
        hx2dup = _upsample_like(hx2d, hx1)
        hx1d = self.rebnconv1d(torch.cat((hx2dup, hx1), 1))
        # 应用注意力
        return self.attention(hx1d + hxin)

class RSU4(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU4, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dirate=1)
        self.pool1 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.pool2 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=1)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=2)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=1)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)
        # 在RSU输出后添加注意力
        self.attention = AttentionModule(out_ch)

    def forward(self, x):
        hx = x
        hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin)
        hx = self.pool1(hx1)
        hx2 = self.rebnconv2(hx)
        hx = self.pool2(hx2)
        hx3 = self.rebnconv3(hx)
        hx4 = self.rebnconv4(hx3)
        hx3d = self.rebnconv3d(torch.cat((hx4, hx3), 1))
        hx3dup = _upsample_like(hx3d, hx2)
        hx2d = self.rebnconv2d(torch.cat((hx3dup, hx2), 1))
        hx2dup = _upsample_like(hx2d, hx1)
        hx1d = self.rebnconv1d(torch.cat((hx2dup, hx1), 1))
        # 应用注意力
        return self.attention(hx1d + hxin)

class RSU4F(nn.Module):
    def __init__(self, in_ch=3, mid_ch=12, out_ch=3):
        super(RSU4F, self).__init__()
        self.rebnconvin = REBNCONV(in_ch, out_ch, dirate=1)
        self.rebnconv1 = REBNCONV(out_ch, mid_ch, dirate=1)
        self.rebnconv2 = REBNCONV(mid_ch, mid_ch, dirate=2)
        self.rebnconv3 = REBNCONV(mid_ch, mid_ch, dirate=4)
        self.rebnconv4 = REBNCONV(mid_ch, mid_ch, dirate=8)
        self.rebnconv3d = REBNCONV(mid_ch * 2, mid_ch, dirate=4)
        self.rebnconv2d = REBNCONV(mid_ch * 2, mid_ch, dirate=2)
        self.rebnconv1d = REBNCONV(mid_ch * 2, out_ch, dirate=1)
        # 在RSU输出后添加注意力
        self.attention = AttentionModule(out_ch)

    def forward(self, x):
        hx = x
        hxin = self.rebnconvin(hx)
        hx1 = self.rebnconv1(hxin)
        hx2 = self.rebnconv2(hx1)
        hx3 = self.rebnconv3(hx2)
        hx4 = self.rebnconv4(hx3)
        hx3d = self.rebnconv3d(torch.cat((hx4, hx3), 1))
        hx2d = self.rebnconv2d(torch.cat((hx3d, hx2), 1))
        hx1d = self.rebnconv1d(torch.cat((hx2d, hx1), 1))
        # 应用注意力
        return self.attention(hx1d + hxin)

class FPN(nn.Module):
    """特征金字塔网络模块"""

    def __init__(self, channels=[64, 128, 256, 512, 512], out_channels=256):
        super(FPN, self).__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()

        # 创建侧边连接
        for channel in channels:
            self.lateral_convs.append(nn.Conv2d(channel, out_channels, 1))

        # 创建FPN卷积
        for _ in range(len(channels)):
            self.fpn_convs.append(nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))

        # 用于融合所有金字塔特征的上采样卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(out_channels * len(channels), out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, features):
        # 处理侧边连接
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # 自顶向下构建特征金字塔
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1], size=laterals[i].shape[2:], mode='nearest')

        # 应用FPN卷积
        fpn_features = [conv(lateral) for conv, lateral in zip(self.fpn_convs, laterals)]

        # 上采样所有特征到相同尺寸并融合
        fused_features = []
        base_size = fpn_features[0].shape[2:]
        for feature in fpn_features:
            if feature.shape[2:] != base_size:
                feature = F.interpolate(feature, size=base_size, mode='bilinear', align_corners=True)
            fused_features.append(feature)

        fused = torch.cat(fused_features, dim=1)
        return self.fusion_conv(fused)

class U2NET_FPN(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super(U2NET_FPN, self).__init__()
        self.stage1 = RSU7(in_ch, 32, 64)
        self.pool12 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage2 = RSU6(64, 32, 128)
        self.pool23 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage3 = RSU5(128, 64, 256)
        self.pool34 = nn.MaxPool2d(2, stride=2, ceil_mode=True)
        self.stage4 = RSU4(256, 128, 512)
        self.pool45 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.stage5 = RSU4F(512, 256, 512)
        self.pool56 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.stage6 = RSU4F(512, 256, 512)

        self.aspp = ASPP(in_channel=512, depth=512)
        self.att_stage1d = AttentionModule(64)

        self.stage5d = RSU4F(1024, 256, 512)

        self.stage4d = RSU4(1024, 128, 256)
        self.stage3d = RSU5(512, 64, 128)
        self.stage2d = RSU6(256, 32, 64)
        self.stage1d = RSU7(128, 16, 64)

        # FPN模块
        self.fpn = FPN(channels=[64, 128, 256, 512, 512], out_channels=256)

        # 侧输出层
        self.side1 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side2 = nn.Conv2d(64, out_ch, 3, padding=1)
        self.side3 = nn.Conv2d(128, out_ch, 3, padding=1)
        self.side4 = nn.Conv2d(256, out_ch, 3, padding=1)
        self.side5 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side6 = nn.Conv2d(512, out_ch, 3, padding=1)
        self.side_fpn = nn.Conv2d(256, out_ch, 3, padding=1)  # FPN输出层

        # 最终输出层
        self.outconv = nn.Conv2d(7 * out_ch, out_ch, 1)  # 增加FPN输出
        self.out_ch = out_ch

    def forward(self, x):
        hx = x

        # 编码器路径
        hx1 = self.stage1(hx)
        hx = self.pool12(hx1)
        hx2 = self.stage2(hx)
        hx = self.pool23(hx2)
        hx3 = self.stage3(hx)
        hx = self.pool34(hx3)
        hx4 = self.stage4(hx)
        hx = self.pool45(hx4)

        hx5 = self.stage5(hx)
        hx = self.pool56(hx5)

        hx6 = self.stage6(hx)

        hx6 = self.aspp(hx6)

        # 应用FPN进行多尺度特征融合
        fpn_features = self.fpn([hx1, hx2, hx3, hx4, hx5,hx6])

        # 解码器路径
        hx6up = _upsample_like(hx6, hx5)
        hx5d = self.stage5d(torch.cat((hx6up, hx5), 1))
        hx5dup = _upsample_like(hx5d, hx4)
        hx4d = self.stage4d(torch.cat((hx5dup, hx4), 1))
        hx4dup = _upsample_like(hx4d, hx3)
        hx3d = self.stage3d(torch.cat((hx4dup, hx3), 1))
        hx3dup = _upsample_like(hx3d, hx2)
        hx2d = self.stage2d(torch.cat((hx3dup, hx2), 1))
        hx2dup = _upsample_like(hx2d, hx1)
        hx1d = self.att_stage1d(self.stage1d(torch.cat((hx2dup, hx1), 1)))

        # 侧输出
        d1 = self.side1(hx1d)
        d2 = self.side2(hx2d)
        d2 = _upsample_like(d2, d1)
        d3 = self.side3(hx3d)
        d3 = _upsample_like(d3, d1)
        d4 = self.side4(hx4d)
        d4 = _upsample_like(d4, d1)
        d5 = self.side5(hx5d)
        d5 = _upsample_like(d5, d1)
        d6 = self.side6(hx6)
        d6 = _upsample_like(d6, d1)

        # FPN输出
        d_fpn = self.side_fpn(fpn_features)
        d_fpn = _upsample_like(d_fpn, d1)

        # 最终输出
        d0 = self.outconv(torch.cat((d1, d2, d3, d4, d5, d6, d_fpn), 1))

        return torch.sigmoid(d0), torch.sigmoid(d1), torch.sigmoid(d2), torch.sigmoid(d3),torch.sigmoid(d4), torch.sigmoid(d5), torch.sigmoid(d6), torch.sigmoid(d_fpn)

# 计算IoU
def calculate_iou(preds, masks, num_classes, ignore_index=255):
    iou = 0.0
    count = 0
    for cls in range(num_classes):
        if cls == ignore_index:
            continue
        pred_cls = (preds == cls)
        true_cls = (masks == cls)
        intersection = torch.logical_and(pred_cls, true_cls).sum()
        union = torch.logical_or(pred_cls, true_cls).sum()
        if union == 0:
            continue
        else:
            iou += intersection.float() / union.float()
            count += 1
    if count == 0:
        return torch.tensor(0.0)
    return iou / count


def train(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    results = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'train_iou': [],
        'val_iou': [],
        'lr': []
    }

    best_iou = 0.0
    best_epoch = 0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        model.train()
        train_loss = 0.0
        train_iou = 0.0

        # 训练循环
        for images, masks in tqdm(train_loader, desc='Training'):
            images = images.to(device)
            masks = masks.to(device).long()

            # 前向传播
            optimizer.zero_grad()
            outputs = model(images)  # 返回8个输出 (d0, d1, d2, d3, d4, d5, d6, d_fpn)

            # 计算损失（所有输出）
            loss = criterion(outputs, masks)  # 直接传入所有输出

            # 反向传播
            loss.backward()
            optimizer.step()

            # 计算统计
            train_loss += loss.item()

            # 计算IoU（使用主输出d0）
            with torch.no_grad():
                preds = torch.argmax(outputs[0], dim=1)  # outputs[0]是主输出d0
                iou = calculate_iou(preds, masks, model.out_ch)
                train_iou += iou.item()

        # 验证循环
        model.eval()
        val_loss = 0.0
        val_iou = 0.0

        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc='Validation'):
                images = images.to(device)
                masks = masks.to(device).long()

                # 前向传播
                outputs = model(images)  # 返回8个输出

                # 计算损失
                loss = criterion(outputs, masks)  # 使用所有输出计算损失
                val_loss += loss.item()

                # 计算IoU（使用主输出d0）
                preds = torch.argmax(outputs[0], dim=1)
                iou = calculate_iou(preds, masks, model.out_ch)
                val_iou += iou.item()

        # 计算平均值
        train_loss /= len(train_loader)
        train_iou /= len(train_loader)
        val_loss /= len(val_loader)
        val_iou /= len(val_loader)

        # 学习率调度
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            scheduler.step(val_loss)

        # 保存结果
        results['epoch'].append(epoch + 1)
        results['train_loss'].append(train_loss)
        results['val_loss'].append(val_loss)
        results['train_iou'].append(train_iou)
        results['val_iou'].append(val_iou)
        results['lr'].append(current_lr)

        print(f"Epoch {epoch + 1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Train IoU: {train_iou:.4f} | Val IoU: {val_iou:.4f} | "
              f"LR: {current_lr:.6f}")

        # 只保存最佳模型和最终模型
        if val_iou > best_iou:
            best_iou = val_iou
            best_epoch = epoch + 1
            # 保存最佳模型
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                'val_iou': val_iou
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"新的最佳模型已保存，IoU: {val_iou:.4f}")

        # 在每个epoch都保存最后一次的模型（覆盖之前的）
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'val_iou': val_iou
        }, os.path.join(save_dir, 'last_model.pth'))

    # 训练结束后，打印最佳模型信息
    print(f"训练完成! 最佳模型在epoch {best_epoch}，IoU: {best_iou:.4f}")

    # 保存结果
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(save_dir, 'training_results.csv'), index=False)

    print("训练完成!")
    return results

def main():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 设置路径
    DATA_DIR = r'autodl-tmp/hjk/256datasets/datasets/datasets'  # 根据实际情况修改
    x_train_dir = os.path.join(DATA_DIR, 'train_images')
    y_train_dir = os.path.join(DATA_DIR, 'train_labels')
    x_valid_dir = os.path.join(DATA_DIR, 'valid_images')
    y_valid_dir = os.path.join(DATA_DIR, 'valid_labels')

    # 创建数据集
    print("创建数据集...")
    img_size = 224
    train_dataset = SegmentationDataset(
        x_train_dir,
        y_train_dir,
        img_size=img_size
    )
    val_dataset = SegmentationDataset(
        x_valid_dir,
        y_valid_dir,
        img_size=img_size
    )

    # 创建数据加载器
    batch_size = 8
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=4)
    print(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

    # 可视化数据
    print("可视化样本数据...")
    for images, masks in train_loader:
        fig, axs = plt.subplots(2, 4, figsize=(20, 10))
        for i in range(4):
            # 显示图像
            img = images[i].permute(1, 2, 0).numpy()
            img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]  # 反归一化
            img = np.clip(img, 0, 1)
            axs[0, i].imshow(img)
            axs[0, i].set_title(f"图像 {i + 1}")
            axs[0, i].axis('off')

            # 显示标签
            mask = masks[i].numpy()
            axs[1, i].imshow(mask, cmap='jet')
            axs[1, i].set_title(f"标签 {i + 1}")
            axs[1, i].axis('off')
        plt.tight_layout()
        plt.savefig('sample_data.png', dpi=300)
        plt.show()
        break

    # 初始化模型
    num_classes = 2  # 背景 + 生物扰动
    model = U2NET_FPN(in_ch=3, out_ch=num_classes).to(device)
    model.out_ch = num_classes  # 添加属性以便在训练函数中使用

    # 打印模型结构
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 定义损失函数和优化器
    criterion = SurfaceAwareLoss()  # 忽略标签为255的像素
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    # 训练参数
    num_epochs = 200
    save_dir = 'autodl-tmp/hjk/256fpn_u2net_lka_ASPP_loss1022'

    # 开始训练
    print("开始训练...")
    start_time = time.time()
    results = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=num_epochs,
        device=device,
        save_dir=save_dir
    )
    end_time = time.time()
    total_time = (end_time - start_time) / 3600  # 转换为小时
    print(f"训练完成! 总耗时: {total_time:.2f} 小时")

    # 绘制训练曲线
    plt.figure(figsize=(15, 10))

    # 绘制损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(results['epoch'], results['train_loss'], label='Train Loss')
    plt.plot(results['epoch'], results['val_loss'], label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Loss Curve')
    plt.legend()

    # 绘制IoU曲线
    plt.subplot(2, 2, 2)
    plt.plot(results['epoch'], results['train_iou'], label='Train IoU')
    plt.plot(results['epoch'], results['val_iou'], label='Val IoU')
    plt.xlabel('Epochs')
    plt.ylabel('IoU')
    plt.title('IoU Curve')
    plt.legend()

    # 绘制学习率曲线
    plt.subplot(2, 2, 3)
    plt.plot(results['epoch'], results['lr'], label='Learning Rate')
    plt.xlabel('Epochs')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300)
    plt.show()


if __name__ == "__main__":
    main()