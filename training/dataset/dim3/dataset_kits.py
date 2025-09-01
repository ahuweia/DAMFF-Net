import os
import torch
import numpy as np
from torch.utils.data import Dataset
import SimpleITK as sitk
import math
from training import augmentation

class KidneyDataset(Dataset):
    def __init__(self, args, mode='train'):

        self.mode = mode
        self.args = args

        assert mode in ['train', 'test']

        if self.mode == 'train':
            img_dir = os.path.join(args.data_root, 'train', 'images')
            lab_dir = os.path.join(args.data_root, 'train', 'labels')
        else:
            img_dir = os.path.join(args.data_root, 'val', 'images')
            lab_dir = os.path.join(args.data_root, 'val', 'labels')

        self.img_list = []
        self.lab_list = []
        self.spacing_list = []

        img_name_list = sorted(os.listdir(img_dir))
        print('img_name_list', img_name_list)
        print('img_name_list', len(img_name_list))

        print('Start loading %s data' % self.mode)

        for name in img_name_list:
            img_name = name
            lab_name = name.replace('.nii.gz', '_gt.nii.gz')

            itk_img = sitk.ReadImage(os.path.join(img_dir, img_name))
            itk_lab = sitk.ReadImage(os.path.join(lab_dir, lab_name))

            spacing = np.array(itk_lab.GetSpacing()).tolist()
            self.spacing_list.append(spacing[::-1])  # itk axis order is inverse of numpy axis order

            assert itk_img.GetSize() == itk_lab.GetSize()

            img, lab = self.preprocess(itk_img, itk_lab)

            self.img_list.append(img)
            self.lab_list.append(lab)

        print('Load done, length of dataset:', len(self.img_list))

    def __len__(self):
        return len(self.img_list)

    def preprocess(self, itk_img, itk_lab):
        """
        the context_size is in numpy indice order: z, y, x
        Note that SimpleITK use the indice order of: x, y, z

        :param itk_img:
        :param itk_lab:
        :return:
        """

        #  SimpleITK to NumPy
        img = sitk.GetArrayFromImage(itk_img).astype(np.float32)
        lab = sitk.GetArrayFromImage(itk_lab).astype(np.uint8)

        img = np.clip(img, -79, 304)
        img -= 100.93
        img /= 76.90

        z, y, x = img.shape  # 
        # pad if the image size is smaller than training size
        if z < self.args.training_size[0]:
            diff = int(math.ceil((self.args.training_size[0] - z) / 2))
            img = np.pad(img, ((diff, diff), (0, 0), (0, 0)))
            lab = np.pad(lab, ((diff, diff), (0, 0), (0, 0)))
        if y < self.args.training_size[1]:
            diff = int(math.ceil((self.args.training_size[1] + 2 - y) / 2))
            img = np.pad(img, ((0, 0), (diff, diff), (0, 0)))
            lab = np.pad(lab, ((0, 0), (diff, diff), (0, 0)))
        if x < self.args.training_size[2]:
            diff = int(math.ceil((self.args.training_size[2] + 2 - x) / 2))
            img = np.pad(img, ((0, 0), (0, 0), (diff, diff)))
            lab = np.pad(lab, ((0, 0), (0, 0), (diff, diff)))

        tensor_img = torch.from_numpy(img).float()
        tensor_lab = torch.from_numpy(lab).to(torch.int8)

        assert tensor_img.shape == tensor_lab.shape

        return tensor_img, tensor_lab

    def __getitem__(self, idx):
        tensor_img = self.img_list[idx]
        tensor_lab = self.lab_list[idx]

        tensor_img = tensor_img.unsqueeze(0).unsqueeze(
            0)  # 1, C, D, H, W ： (batch_size, channels, depth, height, width)
        tensor_lab = tensor_lab.unsqueeze(0).unsqueeze(0)

        if self.mode == 'train':
            if self.args.aug_device == 'gpu':
                tensor_img = tensor_img.cuda(self.args.proc_idx)
                tensor_lab = tensor_lab.cuda(self.args.proc_idx)

            d, h, w = self.args.training_size

            if np.random.random() < 0.2:
                tensor_img, tensor_lab = augmentation.crop_3d(tensor_img, tensor_lab, [d + 60, h + 60, w + 60],
                                                              mode='random')
                tensor_img, tensor_lab = augmentation.random_scale_rotate_translate_3d(tensor_img, tensor_lab,
                                                                                       self.args.scale,
                                                                                       self.args.rotate,
                                                                                       self.args.translate)
                tensor_img, tensor_lab = augmentation.crop_3d(tensor_img, tensor_lab, self.args.training_size,
                                                              mode='center')
            else:
                tensor_img, tensor_lab = augmentation.crop_3d(tensor_img, tensor_lab, self.args.training_size,
                                                              mode='random')

            tensor_img, tensor_lab = tensor_img.contiguous(), tensor_lab.contiguous()

            # Additional augmentations...

            if np.random.random() < 0.2:
                tensor_img = augmentation.brightness_multiply(tensor_img, multiply_range=[0.7, 1.3])

            if np.random.random() < 0.2:
                tensor_img = augmentation.gamma(tensor_img, gamma_range=[0.7, 1.5])

            if np.random.random() < 0.2:
                tensor_img = augmentation.contrast(tensor_img, contrast_range=[0.65, 1.5])

            if np.random.random() < 0.3:
                tensor_img = augmentation.mirror(tensor_img, axis=2)
                tensor_lab = augmentation.mirror(tensor_lab, axis=2)
            if np.random.random() < 0.3:
                tensor_img = augmentation.mirror(tensor_img, axis=1)
                tensor_lab = augmentation.mirror(tensor_lab, axis=1)
            if np.random.random() < 0.3:
                tensor_img = augmentation.mirror(tensor_img, axis=0)
                tensor_lab = augmentation.mirror(tensor_lab, axis=0)

            if np.random.random() < 0.2:
                tensor_img = augmentation.gaussian_blur(tensor_img, sigma_range=[0.5, 1.0])

            if np.random.random() < 0.2:
                std = np.random.random() * 0.1
                tensor_img = augmentation.gaussian_noise(tensor_img, std=std)

        tensor_img = tensor_img.squeeze(0)
        tensor_lab = tensor_lab.squeeze(0)

        assert tensor_img.shape == tensor_lab.shape

        if self.mode == 'train':
            return tensor_img, tensor_lab

        else:
            return tensor_img, tensor_lab, np.array(self.spacing_list[idx])