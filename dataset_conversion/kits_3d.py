import SimpleITK as sitk
from utils import ResampleXYZAxis, ResampleLabelToRef, CropForeground
import os
import random
from tqdm import tqdm


# the context_size is in numpy indice order: z, y, x
# Note that SimpleITK use the indice order of: x, y, z
def ResampleImage(imImage, imLabel, save_img, save_label, name, target_spacing=(1., 1., 1.)):
    assert round(imImage.GetSpacing()[0], 2) == round(imLabel.GetSpacing()[0], 2)
    assert round(imImage.GetSpacing()[1], 2) == round(imLabel.GetSpacing()[1], 2)
    assert round(imImage.GetSpacing()[2], 2) == round(imLabel.GetSpacing()[2], 2)

    assert imImage.GetSize() == imLabel.GetSize()

    spacing = imImage.GetSpacing()
    origin = imImage.GetOrigin()

    imLabel.CopyInformation(imImage)

    re_img_yz = ResampleXYZAxis(imImage, space=(target_spacing[0], target_spacing[1], spacing[2]),
                                interp=sitk.sitkBSpline)
    re_lab_yz = ResampleLabelToRef(imLabel, re_img_yz, interp=sitk.sitkNearestNeighbor)

    re_img_xyz = ResampleXYZAxis(re_img_yz, space=(target_spacing[0], target_spacing[1], target_spacing[2]),
                                 interp=sitk.sitkNearestNeighbor)
    re_lab_xyz = ResampleLabelToRef(re_lab_yz, re_img_xyz, interp=sitk.sitkNearestNeighbor)

    cropped_img, cropped_lab = CropForeground(re_img_xyz, re_lab_xyz, context_size=[30, 30, 30])

    sitk.WriteImage(cropped_img, os.path.join(save_img, f"{name}.nii.gz"))
    sitk.WriteImage(cropped_lab, os.path.join(save_label, f"{name}_gt.nii.gz"))


if __name__ == '__main__':
    src_path = '/root/autodl-fs/data'
    tgt_path = '../dataset'

    name_list = [i for i in range(210)]  # 生成 0 到 209 的列表

    # 创建目标目录
    os.makedirs(tgt_path, exist_ok=True)
    os.makedirs(os.path.join(tgt_path, 'train', 'images'), exist_ok=True)
    os.makedirs(os.path.join(tgt_path, 'train', 'labels'), exist_ok=True)
    os.makedirs(os.path.join(tgt_path, 'val', 'images'), exist_ok=True)
    os.makedirs(os.path.join(tgt_path, 'val', 'labels'), exist_ok=True)

    train_img_path = os.path.join(tgt_path, 'train', 'images')
    train_lab_path = os.path.join(tgt_path, 'train', 'labels')
    val_img_path = os.path.join(tgt_path, 'val', 'images')
    val_lab_path = os.path.join(tgt_path, 'val', 'labels')

    # 随机打乱数据并划分训练集和测试集
    seed = 0
    random.Random(seed).shuffle(name_list)
    train_size = int(0.8 * len(name_list))  # 80% 作为训练集
    train_names = name_list[:train_size]
    val_names = name_list[train_size:]

    # 处理图像并保存到对应的文件夹
    for name in tqdm(train_names, desc="Processing Training Data"):
        img = sitk.ReadImage(os.path.join(src_path, f"case_00{name:03d}/imaging.nii.gz"))
        lab = sitk.ReadImage(os.path.join(src_path, f"case_00{name:03d}/segmentation.nii.gz"))

        ResampleImage(img, lab, train_img_path, train_lab_path, name, (0.781625, 0.781625, 0.781625))

    print(f"Train dataset done!")

    for name in tqdm(val_names, desc="Processing Validation Data"):
        img = sitk.ReadImage(os.path.join(src_path, f"case_00{name:03d}/imaging.nii.gz"))
        lab = sitk.ReadImage(os.path.join(src_path, f"case_00{name:03d}/segmentation.nii.gz"))

        ResampleImage(img, lab, val_img_path, val_lab_path, name, (0.781625, 0.781625, 0.781625))

    print(f"Validation dataset done!")

