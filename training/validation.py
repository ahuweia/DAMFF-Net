import torch
import torch.nn as nn
from inference.utils import get_inference
from metric.utils import calculate_distance, calculate_dice, calculate_metrics
import numpy as np
import logging
from tqdm import tqdm
from training.losses import DiceLoss


def validation(net, dataloader, args):
    net.eval()
    
    # 1.
    val_loss = 0

    dice_list = []
    ASD_list = []
    HD_list = []
    precision_list = []
    recall_list = []
    f1_list = []
    iou_list = []
    acc_list = []
    for i in range(args.classes - 1):  # background is not including in validation
        dice_list.append([])
        ASD_list.append([])
        HD_list.append([])
        precision_list.append([])
        recall_list.append([])
        f1_list.append([])
        iou_list.append([])
        acc_list.append([])

    inference = get_inference(args)

    logging.info("Evaluating")
    
    # 2. 
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(args.weight).cuda().float())
    criterion_dl = DiceLoss()

    with torch.no_grad():
        iterator = tqdm(dataloader)
        for (images, labels, spacing) in iterator:
            # spacing here is used for distance metrics calculation

            inputs, labels = images.float().cuda(), labels.cuda().to(torch.int8)
            # print(inputs.shape)  # (1,1,128,131,130)
            # print(labels.shape)  # (1,1,128,131,130)
            pred = inference(net, inputs, args)
            # print(pred.shape)  # (1,2,128,131,130)
            _, label_pred = torch.max(pred, dim=1)

            label_pred = label_pred.to(torch.int8)
            # print(label_pred.shape) # (1,128,131,130)
            label_pred = label_pred.squeeze(0)
            # print(label_pred.shape) # (128,131,130)
            labels = labels.squeeze(0).squeeze(0)
            # print(label.shape)  # (128,131,130)
            
            # 3.
            loss = criterion(pred, labels.unsqueeze(0).long()) + criterion_dl(pred, labels.unsqueeze(0).unsqueeze(0).long())
            val_loss += loss.item()

            tmp_ASD_list, tmp_HD_list = calculate_distance(label_pred, labels, spacing[0], args.classes)
            # print("spacing", spacing) # tensor([[0.7816, 0.7816, 0.7816]], dtype=torch.float64)
            # print("spacing[0]", spacing[0] # tensor([0.7816, 0.7816, 0.7816], dtype=torch.float64)

            # print("tmp_ASD_list", tmp_ASD_list) #  [14.50440234]
            # print("tmp_HD_list", tmp_HD_list)  # [50.43752729]
            # print("========================")

            
            tmp_ASD_list = np.clip(np.nan_to_num(tmp_ASD_list, nan=500), 0, 500)
            tmp_HD_list = np.clip(np.nan_to_num(tmp_HD_list, nan=500), 0, 500)
            # print("tmp_ASD_list", tmp_ASD_list)  #  [14.50440234]
            # print("tmp_HD_list", tmp_HD_list) # [50.43752729]
            # print("========================")
            dice, _, _ = calculate_dice(label_pred.view(-1, 1), labels.view(-1, 1), args.classes)
            # print("dice", dice) # tensor([0.8952, 0.0590], device='cuda:0')
            # print("========================")
            # exclude background
            dice = dice.cpu().numpy()[1:]

            metrics_dict = calculate_metrics(label_pred, labels, args.classes)
            F1 = metrics_dict["F1"].cpu().numpy()[1:]
            # print("F1", F1)  # [0.53512836 0.00189125]
            Accuracy = metrics_dict["Accuracy"].cpu().numpy()[1:]
            # print("Accuracy", Accuracy)  # [0.36569244 0.36569244]
            Precision = metrics_dict["Precision"].cpu().numpy()[1:]
            # print("Precision", Precision)  # [9.994700e-01 9.468212e-04]
            Recall = metrics_dict["Recall"].cpu().numpy()[1:]
            # print("Recall", Recall)  # [0.36538178 0.75635105]
            IoU = metrics_dict["IoU"].cpu().numpy()[1:]
            # print("IoU", IoU)  # [0.36531103 0.00094653]

            unique_cls = torch.unique(labels)
            for cls in range(0, args.classes - 1):
                if cls + 1 in unique_cls:
                    # in case some classes are missing in the GT
                    # only classes appear in the GT are used for evaluation
                    ASD_list[cls].append(tmp_ASD_list[cls])
                    HD_list[cls].append(tmp_HD_list[cls])
                    dice_list[cls].append(dice[cls])
                    precision_list[cls].append(Precision[cls])
                    recall_list[cls].append(Recall[cls])
                    f1_list[cls].append(F1[cls])
                    iou_list[cls].append(IoU[cls])
                    acc_list[cls].append(Accuracy[cls])

    out_dice = []
    out_ASD = []
    out_HD = []
    out_precision = []
    out_recall = []
    out_f1 = []
    out_acc = []
    out_iou = []
    for cls in range(0, args.classes - 1):
        out_dice.append(np.array(dice_list[cls]).mean())
        out_ASD.append(np.array(ASD_list[cls]).mean())
        out_HD.append(np.array(HD_list[cls]).mean())
        out_precision.append(np.array(precision_list[cls]).mean())
        out_recall.append(np.array(recall_list[cls]).mean())
        out_f1.append(np.array(f1_list[cls]).mean())
        out_acc.append(np.array(acc_list[cls]).mean())
        out_iou.append(np.array(iou_list[cls]).mean())
        
    # 4. 
    avg_val_loss = val_loss / len(dataloader)
    # 5.
    return np.array(out_dice), np.array(out_ASD), np.array(out_HD), np.array(out_precision), np.array(
        out_recall), np.array(out_f1), np.array(out_acc), np.array(out_iou), avg_val_loss
