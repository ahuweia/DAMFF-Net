import logging
import os
import random
from tabulate import tabulate
import torch
import torch.nn as nn
import numpy as np
from model.utils import get_model
from training.dataset.utils import get_dataset
from torch.utils import data
from torch.utils.tensorboard import SummaryWriter

from training.utils import update_ema_variables
from training.losses import DiceLoss
from training.validation import validation
from training.utils import (
    exp_lr_scheduler_with_warmup,
    log_evaluation_result,
    get_optimizer
)
import yaml
import argparse
import time
import warnings

from utils import (
    configure_logger,
    AverageMeter,
    ProgressMeter,
    resume_load_optimizer_checkpoint,
    resume_load_model_checkpoint,
)

warnings.filterwarnings("ignore", category=UserWarning)


# nohup python train.py > train.log 2>&1 &

# tensorboard  --port 6107 --logdir ./
# ssh -L 6107:localhost:6107 -p 41865 root@connect.bjc1.seetacloud.com


def train_net(net, args, ema_net=None):
    ################################################################################
    # Dataset Creation
    trainset = get_dataset(args, mode='train')

    trainLoader = data.DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(args.aug_device != 'gpu'),
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0)
    )

    testset = get_dataset(args, mode='test')
    testLoader = data.DataLoader(testset, batch_size=1, pin_memory=True, shuffle=False, num_workers=2)

    logging.info(f"Created Dataset and DataLoader")

    ################################################################################
    # Initialize tensorboard, optimizer and etc
    writer = SummaryWriter(f"{args.log_path}{args.unique_name}")

    optimizer = get_optimizer(args, net)

    if args.resume:
        resume_load_optimizer_checkpoint(optimizer, args)

    criterion = nn.CrossEntropyLoss(weight=torch.tensor(args.weight).cuda().float())
    criterion_dl = DiceLoss()

    scaler = torch.cuda.amp.GradScaler() if args.amp else None

    ################################################################################
    # Start training
    best_Dice = np.zeros(args.classes)
    # best_F1 = np.zeros(args.classes)
    # best_Accuracy = np.zeros(args.classes)
    # best_Precision = np.zeros(args.classes)
    # best_Recall = np.zeros(args.classes)
    # best_IoU = np.zeros(args.classes)
    # best_HD = np.ones(args.classes) * 1000  # 包含类别数个元素的数组，每个元素的值都是 1000
    # best_ASD = np.ones(args.classes) * 1000

    early_stop_count = 0

    for epoch in range(args.start_epoch, args.epochs):
        logging.info(f"Starting epoch {epoch + 1}/{args.epochs}")
        exp_scheduler = exp_lr_scheduler_with_warmup(optimizer, init_lr=args.base_lr, epoch=epoch, warmup_epoch=5,
                                                     max_epoch=args.epochs)
        logging.info(f"Current lr: {exp_scheduler:.4e}")

        train_epoch(trainLoader, net, ema_net, optimizer, epoch, writer, criterion, criterion_dl, scaler, args)

        ########################################################################################
        # Evaluation, save checkpoint and log training info
        net_for_eval = ema_net if args.ema else net

        # save the latest checkpoint, including net, ema_net, and optimizer
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': net.state_dict() if not args.torch_compile else net._orig_mod.state_dict(),
            'ema_model_state_dict': ema_net.state_dict() if args.ema else None,
            'optimizer_state_dict': optimizer.state_dict(),
        }, f"{args.log_path}{args.unique_name}/{args.unique_name}_latest.pth")

        if (epoch + 1) % args.val_freq == 0:
            # 6，
            dice_list_test, ASD_list_test, HD_list_test, Precision_list_test, Recall_list_test, F1_list_test, Accuracy_list_test, IoU_list_test, avg_val_loss= validation(
                net_for_eval, testLoader, args)

            log_evaluation_result(writer, dice_list_test, ASD_list_test, HD_list_test, Precision_list_test,
                                  Recall_list_test, F1_list_test, Accuracy_list_test, IoU_list_test, 'test', epoch,
                                  args)

            # 7
            writer.add_scalar('Val/Loss', avg_val_loss, epoch + 1)

            if dice_list_test.mean() >= best_Dice.mean():
                best_epoch = epoch + 1
                best_Dice = dice_list_test

                # Save the checkpoint with best performance
                torch.save({
                    'epoch': best_epoch,
                    'model_state_dict': net.state_dict() if not args.torch_compile else net._orig_mod.state_dict(),
                    'ema_model_state_dict': ema_net.state_dict() if args.ema else None,
                    'optimizer_state_dict': optimizer.state_dict(),
                }, f"{args.log_path}{args.unique_name}/{args.unique_name}_best.pth")
                logging.info(f"New best performance at epoch [{best_epoch}]")

                early_stop_count = 0
            else:
                early_stop_count += 1
                logging.info(f"No improvement in Dice for {early_stop_count} epoch(s)")

            logging.info("Evaluation Done")
            logging.info(f"Dice: {dice_list_test.mean():.4f}/Best Dice: {best_Dice.mean():.4f}")
            headers = ["Metric", "Dice", "ASD", "HD", "Precision", "Recall", "F1", "Accuracy", "IoU"]
            values = [
                [
                    "Value",
                    f"{dice_list_test[0]:.4f}",
                    f"{ASD_list_test[0]:.4f}",
                    f"{HD_list_test[0]:.4f}",
                    f"{Precision_list_test[0]:.4f}",
                    f"{Recall_list_test[0]:.4f}",
                    f"{F1_list_test[0]:.4f}",
                    f"{Accuracy_list_test[0]:.4f}",
                    f"{IoU_list_test[0]:.4f}",
                ]
            ]

            logging.info("\n" + tabulate(values, headers=headers, tablefmt="grid"))

        if early_stop_count >= args.early_stop_patience:
            logging.info(f"Early stopping triggered at epoch [{epoch + 1}]. Best epoch: {best_epoch}")
            break

        writer.add_scalar('LR', exp_scheduler, epoch + 1)


def train_epoch(trainLoader, net, ema_net, optimizer, epoch, writer, criterion, criterion_dl, scaler, args):
    batch_time = AverageMeter("Time", ":6.2f")
    epoch_loss = AverageMeter("Loss", ":.2f")
    progress = ProgressMeter(
        len(trainLoader) if args.dimension == '2d' else args.iter_per_epoch,
        [batch_time, epoch_loss],
        prefix="Epoch: [{}]".format(epoch + 1),
    )

    net.train()

    tic = time.time()
    iter_num_per_epoch = 0
    for i, inputs in enumerate(trainLoader):
        img, label = inputs[0], inputs[1].long()
        if args.aug_device != 'gpu':
            img = img.cuda(non_blocking=True)
            label = label.cuda(non_blocking=True)

        step = i + epoch * len(trainLoader)  # global steps

        optimizer.zero_grad()

        if args.amp:
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                result = net(img)

                loss = 0

                if isinstance(result, tuple) or isinstance(result, list):
                    # if use deep supervision, add all loss together
                    for j in range(len(result)):
                        loss += args.aux_weight[j] * (
                                criterion(result[j], label.squeeze(1)) + criterion_dl(result[j], label))
                else:
                    loss = criterion(result, label.squeeze(1)) + criterion_dl(result, label)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        else:
            result = net(img)
            loss = 0
            if isinstance(result, tuple) or isinstance(result, list):
                # If use deep supervision, add all loss together 
                for j in range(len(result)):
                    loss += args.aux_weight[j] * (
                            criterion(result[j], label.squeeze(1)) + criterion_dl(result[j], label))

            else:
                loss = criterion(result, label.squeeze(1)) + criterion_dl(result, label)


            loss.backward()
            optimizer.step()
        if args.ema:
            update_ema_variables(net, ema_net, args.ema_alpha, step)

        epoch_loss.update(loss.item(), img.shape[0])
        batch_time.update(time.time() - tic)
        tic = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

        if args.dimension == '3d':
            iter_num_per_epoch += 1
            if iter_num_per_epoch > args.iter_per_epoch:
                break

        writer.add_scalar('Train/Loss', epoch_loss.avg, epoch + 1)


def get_parser():
    parser = argparse.ArgumentParser(description='CBIM Medical Image Segmentation')
    parser.add_argument('--dataset', type=str, default='kits', help='dataset name')
    parser.add_argument('--model', type=str, default='medformer', help='model name')
    parser.add_argument('--dimension', type=str, default='3d', help='2d model or 3d model')
    parser.add_argument('--pretrain', action='store_true', help='if use pretrained weight for init')
    parser.add_argument('--amp', action='store_true', help='if use the automatic mixed precision for faster training')
    parser.add_argument('--torch_compile', action='store_true', help='use torch.compile, only supported by pytorch2.0')

    parser.add_argument('--batch_size', default=2, type=int, help='batch size')
    parser.add_argument('--resume', action='store_true', help='if resume training from checkpoint')
    parser.add_argument('--load', type=str, default=False, help='load pretrained model')
    parser.add_argument('--log_path', type=str, default='./log/6/', help='log path')
    parser.add_argument('--unique_name', type=str, default='6', help='unique experiment name')
    parser.add_argument('--early_stop_patience', default=10, type=int, help='Patience for early stopping')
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


def init_network(args):
    net = get_model(args, pretrain=args.pretrain)

    if args.ema:
        ema_net = get_model(args, pretrain=args.pretrain)
        for p in ema_net.parameters():
            p.requires_grad_(False)
        logging.info("Use EMA model for evaluation")
    else:
        ema_net = None

    if args.resume:
        resume_load_model_checkpoint(net, ema_net, args)

    if args.torch_compile:
        net = torch.compile(net)
    return net, ema_net


def count_param(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def calculate_model_flops(model, input_size):
    from torchinfo import summary
    model_summary = summary(model, input_size=input_size, verbose=0)
    return model_summary.total_mult_adds


if __name__ == '__main__':

    args = get_parser()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    torch.multiprocessing.set_start_method('spawn')
    torch.multiprocessing.set_sharing_strategy('file_system')

    if args.reproduce_seed is not None:
        random.seed(args.reproduce_seed)
        np.random.seed(args.reproduce_seed)
        torch.manual_seed(args.reproduce_seed)

        if hasattr(torch, 'set_deterministic'):
            torch.set_deterministic(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    configure_logger(0, args.log_path + args.unique_name + f"/{args.unique_name}_log.txt")

    logging.info(
        f"\nDataset: {args.dataset},\n"
        + f"Model: {args.model},\n"
        + f"Dimension: {args.dimension}"
    )

    net, ema_net = init_network(args)

    net.cuda()
    if args.ema:
        ema_net.cuda()
    logging.info(f"Created Model")
    logging.info(f"Network structure:\n{net}")

    total_params, trainable_params = count_param(net)
    print(f"Total Parameters: {total_params / 1e6} M, Trainable Parameters: {trainable_params / 1e6} M")
    input_size = (args.batch_size, args.in_chan, *args.training_size)
    flops = calculate_model_flops(net, input_size)
    print(f"Model FLOPs: {flops / 1e9:.2f} GFLOPs")
    train_net(net, args, ema_net)
