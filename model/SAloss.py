import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

class SurfaceAwareLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3):
        super(SurfaceAwareLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta

    def dice_loss(self, pred, target):
        smooth = 1.0
        num_classes = pred.shape[1]
        target_onehot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()

        intersection = torch.sum(pred * target_onehot, dim=(2, 3))
        union = torch.sum(pred, dim=(2, 3)) + torch.sum(target_onehot, dim=(2, 3))

        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_loss = 1.0 - dice

        return dice_loss.mean()

    def edge_aware_loss(self, pred, target):
        target_np = target.cpu().numpy()
        weights = np.ones_like(target_np)

        for i in range(target_np.shape[0]):
            edges = cv2.Canny((target_np[i] * 255).astype(np.uint8), 100, 200) / 255
            kernel = np.ones((3, 3), np.uint8)
            dilated_edges = cv2.dilate(edges, kernel, iterations=1)
            weights[i] = 1 + dilated_edges * 4

        weights = torch.from_numpy(weights).float().to(pred.device)

        ce_loss = F.cross_entropy(pred, target, reduction='none')
        weighted_ce = (ce_loss * weights).mean()

        return weighted_ce

    def forward(self, preds, target):
        if not isinstance(preds, (list, tuple)):
            d0 = preds
            d1, d2, d3, d4, d5, d6, d7 = d0, d0, d0, d0, d0, d0, d0
        elif len(preds) == 8:
            d0, d1, d2, d3, d4, d5, d6, d7 = preds
        else:
            d0 = preds[0]
            if len(preds) >= 8:
                d1, d2, d3, d4, d5, d6, d7 = preds[1:8]
            else:
                d1 = preds[1] if len(preds) > 1 else d0
                d2 = preds[2] if len(preds) > 2 else d0
                d3 = preds[3] if len(preds) > 3 else d0
                d4 = preds[4] if len(preds) > 4 else d0
                d5 = preds[5] if len(preds) > 5 else d0
                d6 = preds[6] if len(preds) > 6 else d0
                d7 = preds[7] if len(preds) > 7 else d0

        loss0_edge = self.edge_aware_loss(d0, target)
        loss0_dice = self.dice_loss(d0, target)
        loss0 = self.alpha * loss0_edge + self.beta * loss0_dice

        loss1 = self.edge_aware_loss(d1, target)
        loss2 = self.edge_aware_loss(d2, target)
        loss3 = self.edge_aware_loss(d3, target)
        loss4 = self.edge_aware_loss(d4, target)
        loss5 = self.edge_aware_loss(d5, target)
        loss6 = self.edge_aware_loss(d6, target)
        loss7 = self.edge_aware_loss(d7, target)

        total_loss = loss0 + 0.5 * (loss1 + loss2 + loss3 + loss4 + loss5 + loss6 + loss7)
        return total_loss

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