import os

import torch
import numpy as np
from model.utils import get_model
from inference.utils import get_inference
from dataset_conversion.utils import ResampleXYZAxis, ResampleLabelToRef
import logging
from tabulate import tabulate
import SimpleITK as sitk
import yaml
import argparse
import warnings
from metric.utils import calculate_distance, calculate_dice, calculate_metrics

from utils import (
    configure_logger
)

warnings.filterwarnings("ignore", category=UserWarning)


def prediction(model_list, tensor_img, args):
    inference = get_inference(args)

    with torch.no_grad():
        tensor_img = tensor_img.cuda().float()
        D, H, W = tensor_img.shape
        tensor_pred = torch.zeros([args.classes, D, H, W]).to(tensor_img.device)

        if args.dimension == '2d':
            tensor_img = tensor_img.unsqueeze(0).permute(1, 0, 2, 3)
        else:
            tensor_img = tensor_img.unsqueeze(0).unsqueeze(0)

        for model in model_list:
            pred = inference(model, tensor_img, args)

            if args.dimension == '2d':
                pred = pred.permute(1, 0, 2, 3)
            else:
                pred = pred.squeeze(0)

            tensor_pred += pred

        _, label_pred = torch.max(tensor_pred, dim=0)

    return label_pred


def pad_to_training_size(np_img, args):
    z, y, x = np_img.shape

    if args.dimension == '3d':
        if z < args.training_size[0]:
            diff = (args.training_size[0] + 2 - z) // 2
            np_img = np.pad(np_img, ((diff, diff), (0, 0), (0, 0)))
            z_start = diff
            z_end = diff + z
        else:
            z_start = 0
            z_end = z

        if y < args.training_size[1]:
            diff = (args.training_size[1] + 2 - y) // 2
            np_img = np.pad(np_img, ((0, 0), (diff, diff), (0, 0)))
            y_start = diff
            y_end = diff + y
        else:
            y_start = 0
            y_end = y

        if x < args.training_size[2]:
            diff = (args.training_size[2] + 2 - x) // 2
            np_img = np.pad(np_img, ((0, 0), (0, 0), (diff, diff)))
            x_start = diff
            x_end = diff + x
        else:
            x_start = 0
            x_end = x

        return np_img, [z_start, z_end, y_start, y_end, x_start, x_end]

    elif args.dimension == '2d':

        if y < args.training_size[0]:
            diff = (args.training_size[0] + 2 - y) // 2
            np_img = np.pad(np_img, ((0, 0), (diff, diff), (0, 0)))
            y_start = diff
            y_end = diff + y
        else:
            y_start = 0
            y_end = y

        if x < args.training_size[1]:
            diff = (args.training_size[1] + 2 - x) // 2
            np_img = np.pad(np_img, ((0, 0), (0, 0), (diff, diff)))
            x_start = diff
            x_end = diff + x
        else:
            x_start = 0
            x_end = x

        return np_img, [y_start, y_end, x_start, x_end]

    else:
        raise ValueError


def unpad_img(np_pred, original_idx, args):
    if args.dimension == '3d':
        z_start, z_end, y_start, y_end, x_start, x_end = original_idx

        return np_pred[z_start:z_end, y_start:y_end, x_start:x_end]
    elif args.dimension == '2d':
        y_start, y_end, x_start, x_end = original_idx

        return np_pred[:, y_start:y_end, x_start:x_end]

    else:
        raise ValueError


def preprocess(itk_img, target_spacing, args):
    '''
    This function performs preprocessing to make images to be consistent with training, e.g. spacing resample, redirection and etc.
    Args:
        itk_img: the simpleITK image to be predicted
    Return: the preprocessed image tensor
    '''

    if args.dimension == '3d':
        # target spacing: (x, y, z)
        if itk_img.GetSpacing() != target_spacing:
            itk_img = ResampleXYZAxis(itk_img, target_spacing, interp=sitk.sitkBSpline)
    elif args.dimension == '2d':
        # current only support resize x,y, and keep z unchanged
        x_spacing, y_spacing, z_spacing = itk_img.GetSpacing()
        if (x_spacing, y_spacing) != target_spacing:
            itk_img = ResampleXYZAxis(itk_img, (target_spacing[0], target_spacing[1], z_spacing),
                                      interp=sitk.sitkBSpline)
    else:
        raise ValueError

    np_img = sitk.GetArrayFromImage(itk_img)

    '''
    Need to modify the following preprocessing steps to be consistent with training. Copy from the dataset_xxx.py
    '''
    # np_img = np.clip(np_img, -79, 304)
    # np_img -= 100.93
    # np_img /= 76.90
    max98 = np.percentile(np_img, 98)
    np_img = np.clip(np_img, 0, max98)
    np_img = np_img / max98

    np_img, original_idx = pad_to_training_size(np_img, args)

    tensor_img = torch.from_numpy(np_img)

    return tensor_img, original_idx


def postprocess(tensor_pred, itk_img, original_idx, args):
    np_pred = tensor_pred.cpu().numpy().astype(np.uint8)

    np_pred = unpad_img(np_pred, original_idx, args)

    itk_pred = sitk.GetImageFromArray(np_pred)
    if args.dimension == '2d':
        target_spacing = (args.target_spacing[0], args.target_spacing[1], itk_img.GetSpacing()[2])
    else:
        target_spacing = args.target_spacing

    if target_spacing != itk_img.GetSpacing():
        itk_pred.SetSpacing(target_spacing)
        itk_pred.SetOrigin(itk_img.GetOrigin())
        itk_pred.SetDirection(itk_img.GetDirection())
        itk_pred = ResampleLabelToRef(itk_pred, itk_img, interp=sitk.sitkNearestNeighbor)

    itk_pred.CopyInformation(itk_img)

    return itk_pred


def init_model(args):
    model_list = []
    for ckp_path in args.load:
        model = get_model(args)
        pth = torch.load(ckp_path, map_location=torch.device('cpu'))

        if args.ema:
            model.load_state_dict(pth['ema_model_state_dict'])
        else:
            model.load_state_dict(pth['model_state_dict'])

        # If you want to load checkpoint trained with previous version code, use the following instead:
        # model.load_state_dict(pth)

        model.cuda()
        model_list.append(model)
        print(f"Model loaded from {ckp_path}")

    return model_list


def get_parser():
    def parse_spacing_list(string):
        return tuple([float(spacing) for spacing in string.split(',')])

    def parse_model_list(string):
        return string.split(',')

    parser = argparse.ArgumentParser(description='CBIM Medical Image Segmentation')
    parser.add_argument('--dataset', type=str, default='kits', help='dataset name')
    parser.add_argument('--model', type=str, default='unet', help='model name')
    parser.add_argument('--dimension', type=str, default='3d', help='2d model or 3d model')

    parser.add_argument('--load', type=parse_model_list, default='/root/autodl-tmp/test/log/3dunet_all+zzudata/3dunet_all+zzudata_best.pth',
                        help='the path of trained model checkpoint. Use \',\' as the separator if load multiple checkpoints for ensemble')
    parser.add_argument('--img_path', type=str, default='./dataset/val/images',
                        help='the path of the directory of images to be predicted')
    parser.add_argument('--true_label_path', type=str, default='./dataset/val/labels', help='path to the true labels')
    parser.add_argument('--save_path', type=str, default='./result/', help='the path to save predicted label')
    parser.add_argument('--target_spacing', type=parse_spacing_list, default='0.781625, 0.781625, 0.781625',
                        help='the spacing that used for training, in x,y,z order for 3d, and x,y order for 2d')
    parser.add_argument('--unique_name', type=str, default='3dunet_all+zzudata', help='unique experiment name')

    parser.add_argument('--gpu', type=str, default='0')

    args = parser.parse_args()

    config_path = 'config/%s/%s_%s.yaml' % (args.dataset, args.model, args.dimension)
    if not os.path.exists(config_path):
        raise ValueError("The specified configuration doesn't exist: %s" % config_path)

    print('Loading configurations from %s' % config_path)

    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.SafeLoader)

    for key, value in config.items():
        setattr(args, key, value)

    return args


if __name__ == '__main__':

    args = get_parser()
    configure_logger(0, args.save_path + args.unique_name + f"/{args.unique_name}_result.txt")
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    args.sliding_window = True
    args.window_size = args.training_size

    model_list = init_model(args)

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

    for img_name in os.listdir(args.img_path):
        itk_img = sitk.ReadImage(os.path.join(args.img_path, img_name))
        tmp_itk_img = sitk.GetImageFromArray(sitk.GetArrayFromImage(itk_img))
        tmp_itk_img.CopyInformation(itk_img)

        tensor_img, original_idx = preprocess(tmp_itk_img, args.target_spacing, args)
        pred_label0 = prediction(model_list, tensor_img, args)
        itk_pred = postprocess(pred_label0, itk_img, original_idx, args)
        itk_array = sitk.GetArrayFromImage(itk_pred)
        pred_label = torch.from_numpy(itk_array).float()

        pred_labels_path = os.path.join(args.save_path, args.unique_name, 'pred_labels')

        os.makedirs(pred_labels_path, exist_ok=True)

        sitk.WriteImage(itk_pred, os.path.join(pred_labels_path, img_name))

        # load true label
        label_name = img_name.replace('.nii.gz', '_gt.nii.gz')
        true_label_path = os.path.join(args.true_label_path, label_name)
        true_label_itk = sitk.ReadImage(true_label_path)
        true_label = sitk.GetArrayFromImage(true_label_itk).astype(np.uint8)
        true_label = torch.tensor(true_label, dtype=torch.uint8)
        # print("itk_img.GetSpacing()", itk_img.GetSpacing()) #  (0.781624972820282, 0.781624972820282, 0.781624972820282)
        # print("spacing_tensor", torch.tensor(itk_img.GetSpacing())) # tensor([0.7816, 0.7816, 0.7816])
        # calculate metrics

        tmp_ASD_list, tmp_HD_list = calculate_distance(pred_label, true_label, torch.tensor(itk_img.GetSpacing()),
                                                       args.classes)
        dice, _, _ = calculate_dice(torch.tensor(pred_label).view(-1, 1), torch.tensor(true_label).view(-1, 1),
                                    args.classes)
        metrics_dict = calculate_metrics(torch.tensor(pred_label), torch.tensor(true_label), args.classes)

        tmp_ASD_list = np.clip(np.nan_to_num(tmp_ASD_list, nan=500), 0, 500)
        tmp_HD_list = np.clip(np.nan_to_num(tmp_HD_list, nan=500), 0, 500)

        dice = dice.cpu().numpy()[1:]
        F1 = metrics_dict["F1"].cpu().numpy()[1:]
        Accuracy = metrics_dict["Accuracy"].cpu().numpy()[1:]
        Precision = metrics_dict["Precision"].cpu().numpy()[1:]
        Recall = metrics_dict["Recall"].cpu().numpy()[1:]
        IoU = metrics_dict["IoU"].cpu().numpy()[1:]

        unique_cls = torch.unique(true_label)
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

        logging.info(f"{img_name} done")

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

    headers = ["Metric", "Dice", "ASD", "HD", "Precision", "Recall", "F1", "Accuracy", "IoU"]
    values = [
        [
            "Value",
            f"{out_dice[0]:.4f}",
            f"{out_ASD[0]:.4f}",
            f"{out_HD[0]:.4f}",
            f"{out_precision[0]:.4f}",
            f"{out_recall[0]:.4f}",
            f"{out_f1[0]:.4f}",
            f"{out_acc[0]:.4f}",
            f"{out_iou[0]:.4f}"
        ]
    ]

    logging.info( "Evaluation Results:")

    logging.info("\n" + tabulate(values, headers=headers, tablefmt="grid"))


