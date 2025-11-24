import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

class Basis_M(nn.Module):
    def __init__(self, level=1, in_channels=28, out_channels=1):
        super().__init__()
        if level == 1:
            self.layer_1 = nn.Sequential(OrderedDict([
                ('conv1', nn.Conv2d(in_channels=in_channels, out_channels=8, kernel_size=3, stride=1, padding=1)),
                ('relu1', nn.ReLU()),
                ('conv2', nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)),
                ('relu2', nn.ReLU()),
                ('conv3', nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)),
                ('relu3', nn.ReLU()),
            ]))
            self.layer_2 = nn.Sequential(OrderedDict([
                ('conv4', nn.Conv2d(in_channels=33, out_channels=out_channels, kernel_size=3, stride=1, padding=1)),
                ('tanh4', nn.Tanh())
            ]))
        if level == 2:
            self.layer_1 = nn.Sequential(OrderedDict([
                ('conv1', nn.Conv2d(in_channels=in_channels + 1, out_channels=8, kernel_size=5, stride=1, padding=2)),
                ('relu1', nn.ReLU()),
                ('conv2', nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)),
                ('relu2', nn.ReLU()),
                ('conv3', nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)),
                ('relu3', nn.ReLU()),
            ]))
            self.layer_2 = nn.Sequential(OrderedDict([
                ('conv4', nn.Conv2d(in_channels=34, out_channels=out_channels, kernel_size=5, stride=1, padding=2)),
                ('tanh4', nn.Tanh())
            ]))
        if level == 3:
            self.layer_1 = nn.Sequential(OrderedDict([
                ('conv1', nn.Conv2d(in_channels=in_channels + 1, out_channels=8, kernel_size=5, stride=1, padding=2)),
                ('relu1', nn.ReLU()),
                ('conv2', nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)),
                ('relu2', nn.ReLU()),
                ('conv3', nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)),
                ('relu3', nn.ReLU()),
            ]))
            self.layer_2 = nn.Sequential(OrderedDict([
                ('conv4', nn.Conv2d(in_channels=34, out_channels=out_channels, kernel_size=5, stride=1, padding=2)),
                ('tanh4', nn.Tanh())
            ]))
        if level == 4:
            self.layer_1 = nn.Sequential(OrderedDict([
                ('conv1', nn.Conv2d(in_channels=in_channels + 1, out_channels=8, kernel_size=5, stride=1, padding=2)),
                ('relu1', nn.ReLU()),
                ('conv2', nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=1, padding=1)),
                ('relu2', nn.ReLU()),
                ('conv3', nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)),
                ('relu3', nn.ReLU()),
            ]))
            self.layer_2 = nn.Sequential(OrderedDict([
                ('conv4', nn.Conv2d(in_channels=34, out_channels=out_channels, kernel_size=5, stride=1, padding=2)),
            ]))
        self.level = level

    def forward(self, input, up_net_picture=None, skip_link_picture=None):
        skip_link_picture = skip_link_picture.unsqueeze(1)
        if self.level != 1:
            if input.shape != up_net_picture.shape:
                up_net_picture = F.interpolate(up_net_picture, size=(input.shape[-2], input.shape[-1]), mode='nearest')
            input = torch.cat([input, up_net_picture], dim=1)
        output1 = self.layer_1(input)
        if self.level == 1:
            output1 = torch.cat([output1, skip_link_picture], dim=1)
        else:
            output1 = torch.cat([output1, skip_link_picture, up_net_picture], dim=1)
        output = self.layer_2(output1)
        if self.level != 4:
            up_output = F.interpolate(output, scale_factor=2, mode='nearest')
        else:
            up_output = F.interpolate(output, size=(input.shape[-2], input.shape[-1]), mode='nearest')

        return output, up_output


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.level_1_module = Basis_M(level=1)
        self.level_2_module = Basis_M(level=2)
        self.level_3_module = Basis_M(level=3)
        self.level_4_module = Basis_M(level=4)

    def forward(self, input):
        input_level_4 = input
        input_level_3 = F.avg_pool2d(input_level_4, kernel_size=(2, 2), stride=(2, 2))
        input_level_2 = F.avg_pool2d(input_level_3, kernel_size=(2, 2), stride=(2, 2))
        input_level_1 = F.avg_pool2d(input_level_2, kernel_size=(2, 2), stride=(2, 2))
        bg_14th_level_4 = input_level_4[:, -1, :, :]
        bg_14th_level_3 = input_level_3[:, -1, :, :]
        bg_14th_level_2 = input_level_2[:, -1, :, :]
        bg_14th_level_1 = input_level_1[:, -1, :, :]
        output_level_1, output_up_level_1 = self.level_1_module(input_level_1, skip_link_picture=bg_14th_level_1)
        output_level_2, output_up_level_2 = self.level_2_module(input_level_2, up_net_picture=output_up_level_1,
                                                                skip_link_picture=bg_14th_level_2)
        output_level_3, output_up_level_3 = self.level_3_module(input_level_3, up_net_picture=output_up_level_2,
                                                                skip_link_picture=bg_14th_level_3)
        output_level_4, output_up_level_4 = self.level_4_module(input_level_4, up_net_picture=output_up_level_3,
                                                                skip_link_picture=bg_14th_level_4)
        return output_level_4
