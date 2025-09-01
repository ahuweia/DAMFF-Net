import torch
import torch.nn as nn
import torch.nn.functional as F
from . import metrics
import numpy as np
import pdb


def calculate_distance(label_pred, label_true, spacing, C, percentage=95):
    # the input args are torch tensors
    if label_pred.is_cuda:
        label_pred = label_pred.cpu()
        label_true = label_true.cpu()

    label_pred = label_pred.numpy()
    label_true = label_true.numpy()
    spacing = spacing.numpy()

    ASD_list = np.zeros(C - 1)
    HD_list = np.zeros(C - 1)
    # ASD和HD就已经排除了背景，在validation.py中就不需要额外的剔除背景的指标计算
    for i in range(C - 1):
        tmp_surface = metrics.compute_surface_distances(label_true == (i + 1), label_pred == (i + 1), spacing)
        dis_gt_to_pred, dis_pred_to_gt = metrics.compute_average_surface_distance(tmp_surface)
        ASD_list[i] = (dis_gt_to_pred + dis_pred_to_gt) / 2

        HD = metrics.compute_robust_hausdorff(tmp_surface, percentage)
        HD_list[i] = HD

    return ASD_list, HD_list


def calculate_dice_split(pred, target, C, block_size=64 * 64 * 64):
    assert pred.shape[0] == target.shape[0]
    N = pred.shape[0]
    total_sum = torch.zeros(C).to(pred.device)
    total_intersection = torch.zeros(C).to(pred.device)

    split_num = N // block_size
    for i in range(split_num):
        dice, intersection, summ = calculate_dice(pred[i * block_size:(i + 1) * block_size, :],
                                                  target[i * block_size:(i + 1) * block_size, :], C)
        total_intersection += intersection
        total_sum += summ
    if N % block_size != 0:
        dice, intersection, summ = calculate_dice(pred[(i + 1) * block_size:, :], target[(i + 1) * block_size:, :], C)
        total_intersection += intersection
        total_sum += summ

    dice = 2 * total_intersection / (total_sum + 1e-5)

    return dice, total_intersection, total_sum


def calculate_dice(pred, target, C):
    # pred and target are torch tensor
    target = target.long()
    pred = pred.long()
    N = pred.shape[0]
    target_mask = target.data.new(N, C).fill_(0)
    target_mask.scatter_(1, target, 1.)

    pred_mask = pred.data.new(N, C).fill_(0)
    pred_mask.scatter_(1, pred, 1.)

    intersection = pred_mask * target_mask
    summ = pred_mask + target_mask

    intersection = intersection.sum(0).type(torch.float32)
    summ = summ.sum(0).type(torch.float32)

    summ += 1e-5
    dice = 2 * intersection / summ

    return dice, intersection, summ


def calculate_metrics(pred, target, C):
    """
    Calculate various metrics for segmentation: F1, Accuracy, Precision, Recall, and IoU.

    Args:
        pred: Tensor of predictions (N, 1) where each element is a class index.
        target: Tensor of ground truth (N, 1) where each element is a class index.
        C: Number of classes.

    Returns:
        metrics_dict: A dictionary with F1, Accuracy, Precision, Recall, and IoU for each class.
    """
    # Ensure tensors are in long format
    target = target.long()
    pred = pred.long()

    # Initialize variables
    total_tp = torch.zeros(C).to(pred.device)  # True Positives
    total_fp = torch.zeros(C).to(pred.device)  # False Positives
    total_fn = torch.zeros(C).to(pred.device)  # False Negatives
    total_tn = torch.zeros(C).to(pred.device)  # True Negatives

    for c in range(C):
        # Compute per-class metrics
        tp = ((pred == c) & (target == c)).sum().float()
        fp = ((pred == c) & (target != c)).sum().float()
        fn = ((pred != c) & (target == c)).sum().float()
        tn = ((pred != c) & (target != c)).sum().float()

        total_tp[c] = tp
        total_fp[c] = fp
        total_fn[c] = fn
        total_tn[c] = tn

    # Precision, Recall, IoU, F1-Score, and Accuracy
    precision = total_tp / (total_tp + total_fp + 1e-5)
    recall = total_tp / (total_tp + total_fn + 1e-5)
    f1 = 2 * precision * recall / (precision + recall + 1e-5)
    iou = total_tp / (total_tp + total_fp + total_fn + 1e-5)
    accuracy = (total_tp + total_tn) / (total_tp + total_fp + total_fn + total_tn + 1e-5)

    # Combine metrics into a dictionary
    metrics_dict = {
        "F1": f1,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "IoU": iou,
    }

    return metrics_dict
