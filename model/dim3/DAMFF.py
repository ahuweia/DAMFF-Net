import torch.nn as nn
import torch.nn.functional as F
import torch


class ChannelAttention3D(nn.Module):

    def __init__(self, input_channels, internal_neurons):
        super(ChannelAttention3D, self).__init__()
        self.fc1 = nn.Conv3d(in_channels=input_channels, out_channels=internal_neurons, kernel_size=1, stride=1,
                             bias=True)
        self.fc2 = nn.Conv3d(in_channels=internal_neurons, out_channels=input_channels, kernel_size=1, stride=1,
                             bias=True)
        self.input_channels = input_channels

    def forward(self, inputs):
        x1 = F.adaptive_avg_pool3d(inputs, output_size=(1, 1, 1))
        x1 = self.fc1(x1)
        x1 = F.relu(x1, inplace=True)
        x1 = self.fc2(x1)
        x1 = torch.sigmoid(x1)
        x2 = F.adaptive_max_pool3d(inputs, output_size=(1, 1, 1))
        x2 = self.fc1(x2)
        x2 = F.relu(x2, inplace=True)
        x2 = self.fc2(x2)
        x2 = torch.sigmoid(x2)
        x = x1 + x2
        x = x.view(-1, self.input_channels, 1, 1, 1)
        return x


class CPCABlock3D(nn.Module):

    def __init__(self, in_channels, out_channels, channelAttention_reduce=4):
        super(CPCABlock3D, self).__init__()

        self.C = in_channels
        self.O = out_channels

        assert in_channels == out_channels
        self.ca = ChannelAttention3D(input_channels=in_channels,
                                     internal_neurons=in_channels // channelAttention_reduce)
        self.dconv3_3_3 = nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)

        self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=(1, 1, 1), padding=0)
        self.act = nn.GELU()

    def forward(self, inputs):
        inputs = self.conv(inputs)
        inputs = self.act(inputs)

        channel_att_vec = self.ca(inputs)
        inputs = channel_att_vec * inputs

        x = self.dconv3_3_3(inputs)
        spatial_att = self.conv(x)
        out = spatial_att * inputs
        out = self.conv(out)
        return out


class DAMFF(nn.Module):
    def __init__(self, in_channels, up_kwargs={'mode': 'trilinear', 'align_corners': True}):
        super(DAMFF, self).__init__()

        self.up_kwargs = up_kwargs

        self.attention4 = CPCABlock3D(in_channels[3], in_channels[3])
        self.attention3 = CPCABlock3D(in_channels[2], in_channels[2])
        self.attention2 = CPCABlock3D(in_channels[1], in_channels[1])
        self.attention1 = CPCABlock3D(in_channels[0], in_channels[0])

        self.conv4_2 = nn.Sequential(
            nn.Conv3d(in_channels[3], in_channels[2], 3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels[2]),
            nn.ReLU(inplace=True))
        self.conv3_1 = nn.Sequential(
            nn.Conv3d(in_channels[2], in_channels[2], 3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels[2]),
            nn.ReLU(inplace=True))
        self.conv3_2 = nn.Sequential(
            nn.Conv3d(in_channels[2], in_channels[1], 3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels[1]),
            nn.ReLU(inplace=True))
        self.conv2_1 = nn.Sequential(
            nn.Conv3d(in_channels[1], in_channels[1], 3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels[1]),
            nn.ReLU(inplace=True))
        self.conv2_2 = nn.Sequential(
            nn.Conv3d(in_channels[1], in_channels[0], 3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels[0]),
            nn.ReLU(inplace=True))
        self.conv1_1 = nn.Sequential(
            nn.Conv3d(in_channels[0], in_channels[0], 3, padding=1, bias=False),
            nn.BatchNorm3d(in_channels[0]),
            nn.ReLU(inplace=True))

    def forward(self, x1, x2, x3, x4):
        x4_1 = self.attention4(x4)
        x4_2 = F.interpolate(self.conv4_2(x4_1), scale_factor=2, **self.up_kwargs)
        x3_1 = x4_2 * (self.attention3(self.conv3_1(x3)))
        x3_2 = F.interpolate(self.conv3_2(x3_1), scale_factor=2, **self.up_kwargs)
        x2_1 = x3_2 * (self.attention2(self.conv2_1(x2)))
        x2_2 = F.interpolate(self.conv2_2(x2_1), scale_factor=2, **self.up_kwargs)
        x1_1 = x2_2 * (self.attention1(self.conv1_1(x1)))

        return x1_1, x2_1, x3_1, x4_1


if __name__ == '__main__':
    # 假定的输入通道数
    in_channels = [64, 128, 256, 512]

    # 初始化DMC融合模块
    DMCAF_module = DMCAF(in_channels)

    # 创建假的多尺度特征图
    x1 = torch.rand(1, 64, 32, 128, 128)  # 最低层
    x2 = torch.rand(1, 128, 16, 64, 64)  # 中间层1
    x3 = torch.rand(1, 256, 8, 32, 32)  # 中间层2
    x4 = torch.rand(1, 512, 4, 16, 16)  # 最高层

    # 执行前向传播
    outputs = DMCAF_module(x1, x2, x3, x4)
    # print(outputs[0].shape)

    # 打印输入和输出的尺寸
    print(f'输入x1的尺寸: {x1.size()}')
    print(f'输入x2的尺寸: {x2.size()}')
    print(f'输入x3的尺寸: {x3.size()}')
    print(f'输入x4的尺寸: {x4.size()}')
    for i, output in enumerate(outputs, start=1):
        print(f'输出{i}的尺寸: {output.size()}')
