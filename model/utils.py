import numpy as np
import torch
import torch.nn as nn
import pdb

def get_model(args, pretrain=False):

    if args.dimension == '3d':
        if args.model == 'unet':
            from .dim3.unet import UNet
            return UNet(args.in_chan, args.base_chan, num_classes=args.classes, scale=args.down_scale, norm=args.norm, kernel_size=args.kernel_size, block=args.block)
        elif args.model == 'resunet':
            from .dim3.unet import UNet
            return UNet(args.in_chan, args.base_chan, num_classes=args.classes, scale=args.down_scale, norm=args.norm, kernel_size=args.kernel_size, block=args.block)
        elif args.model == 'vnet':
            from .dim3.vnet import VNet
            return VNet(args.in_chan, args.classes, scale=args.downsample_scale, baseChans=args.base_chan)
        elif args.model == 'vtunet':
            from .dim3.vtunet import VTUNet
            return VTUNet(args, args.classes)
        elif args.model == 'medformer':
            from .dim3.medformer import MedFormer
            return MedFormer(args.in_chan, args.classes, args.base_chan, map_size=args.map_size, conv_block=args.conv_block, conv_num=args.conv_num, trans_num=args.trans_num, num_heads=args.num_heads, fusion_depth=args.fusion_depth, fusion_dim=args.fusion_dim, fusion_heads=args.fusion_heads, expansion=args.expansion, attn_drop=args.attn_drop, proj_drop=args.proj_drop, proj_type=args.proj_type, norm=args.norm, act=args.act, kernel_size=args.kernel_size, scale=args.down_scale, aux_loss=args.aux_loss)
        elif args.model == 'nnformer':
            from .dim3.nnformer import nnFormer
            return nnFormer(args.window_size, input_channels=args.in_chan, num_classes=args.classes, deep_supervision=args.aux_loss)



