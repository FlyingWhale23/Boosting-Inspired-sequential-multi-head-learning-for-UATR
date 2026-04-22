from torch import Tensor
from torchinfo import summary
import torch
import torch.nn as nn
import torch.nn.functional as F
from thop import profile


class ResBlock(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1) -> None:
        super(ResBlock, self).__init__()

        # 这里定义了残差块内连续的2个卷积层
        self.conv1 = nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(outchannel)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(outchannel)

        self.downsample = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            # shortcut，这里为了跟2个卷积层的结果结构一致，要做处理
            self.downsample = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outchannel)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)

        out = out + self.downsample(x)
        out = self.relu(out)
        return out


class ResNet18(nn.Module):
    def __init__(self, ResBlock, num_classes=1000) -> None:
        super(ResNet18, self).__init__()
        self.inchannel = 64
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, ceil_mode=False)
        self.layer1 = self.make_layer(ResBlock, 64, 2, stride=1)
        self.layer2 = self.make_layer(ResBlock, 128, 2, stride=2)
        self.layer3 = self.make_layer(ResBlock, 256, 2, stride=2)
        self.layer4 = self.make_layer(ResBlock, 512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        
        # 多个heads：在maxpool后和每个layer后
        self.head_maxpool = nn.Linear(64, num_classes)
        self.head_layer1 = nn.Linear(64, num_classes)
        self.head_layer2 = nn.Linear(128, num_classes)
        self.head_layer3 = nn.Linear(256, num_classes)
        self.head_layer4 = nn.Linear(512, num_classes)
        
        # 原有的heads
        self.fc = nn.Linear(512, num_classes)
        # 新增：delta head（预测 y - y1）
        # self.block1 = ResBlock(512, 512, stride=1)          # 在 layer4 输出上再过一个 ResBlock
        # #self.delta_avgpool = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        # self.head1 = nn.Linear(512, num_classes)
        

    def forward(self, x: Tensor) -> Tensor:
        x = x.unsqueeze(1)
        # print(x.shape)
        out = self.conv1(x)
        # print(out.shape)
        out = self.bn1(out)
        out = self.relu(out)
        
        # maxpool后的head
        out_maxpool = self.maxpool(out)
        feat_maxpool = self.avgpool(out_maxpool)
        feat_maxpool = feat_maxpool.view(feat_maxpool.size(0), -1)
        y1= self.head_maxpool(feat_maxpool)
        
        # layer1后的head
        out_layer1 = self.layer1(out_maxpool)
        feat_layer1 = self.avgpool(out_layer1)
        feat_layer1 = feat_layer1.view(feat_layer1.size(0), -1)
        y2 = self.head_layer1(feat_layer1)
        
        # layer2后的head
        out_layer2 = self.layer2(out_layer1)
        feat_layer2 = self.avgpool(out_layer2)
        feat_layer2 = feat_layer2.view(feat_layer2.size(0), -1)
        y3 = self.head_layer2(feat_layer2)
        
        # layer3后的head
        out_layer3 = self.layer3(out_layer2)
        feat_layer3 = self.avgpool(out_layer3)
        feat_layer3 = feat_layer3.view(feat_layer3.size(0), -1)
        y4 = self.head_layer3(feat_layer3)
        
        # layer4后的head
        feat = self.layer4(out_layer3)
        feat_layer4 = self.avgpool(feat)
        feat_layer4 = feat_layer4.view(feat_layer4.size(0), -1)
        y5 = self.head_layer4(feat_layer4)
        
        # 原有的head0
        y6 = self.avgpool(feat)
        y6 = y6.view(y6.size(0), -1)
        y6 = self.fc(y6)

        # # delta head
        # d = self.block1(feat)
        # d = self.avgpool(d)
        # d = d.view(d.size(0), -1)
        # y1 = self.head1(d)
        
        return y1, y2, y3, y4, y5, y6

    def make_layer(self, block, channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.inchannel, channels, stride))
            self.inchannel = channels
        return nn.Sequential(*layers)


# if __name__ == '__main__':
#     model = ResNet18(ResBlock)
#     print(model)

# num_classes = 4  # Example number of classes for the final classification layer
# model = ResNet18(ResBlock, num_classes)
# input_tensor = torch.randn(1, 128, 94)  # Batch size: 1, Channels: 64, Length: 48000
# # output = model(input_tensor)
# # # print(output.shape)  # Should print the shape of the output tensor, which should be [B, num_classes]
# summary(model, input_data=input_tensor)
# # # dot = make_dot(output)
# # # dot.render("msrdn", format="png")
# # #
# # #
# input1 = torch.randn(1, 128, 94)
# inputs_tuple = (input1,)
# # Now profile the model
# macs, params = profile(model, inputs=inputs_tuple)
# print(macs)
# # # 16444712011.0
# print(params)

# import torchvision.models as models
# from ptflops import get_model_complexity_info
# # 创建并调整ResNet18模型
# model = models.resnet18()
# # 修改第一层以接受单通道输入
# model.conv1 = torch.nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
#
# # 为模型创建输入数据
# # 输入数据的形状为 [1, 1, 128, 94]
# input_data = torch.randn(1, 1, 128, 94)
#
# # 计算MACs和参数数量
#
# flops, params = get_model_complexity_info(model, (1, 128, 94), as_strings=True, print_per_layer_stat=True)
# print(f"FLOPs: {flops}")
# print(f"Parameters: {params}")


# import torch
# import torchvision.models as models
# from thop import profile
#
# # 创建并修改ResNet18模型
# model = models.resnet50(pretrained=False)
# model.conv1 = torch.nn.Conv2d(9, 64, kernel_size=7, stride=2, padding=3, bias=False)
#
# # 创建符合新输入尺寸的输入数据
# input_data = torch.randn(1, 9, 6, 2048)
#
# # 计算FLOPs
# flops, _ = profile(model, inputs=(input_data, ))
#
# print(f"FLOPs: {flops / 10**9:.2f} GFLOPs")  # 将FLOPs转换为GFLOPs并输出