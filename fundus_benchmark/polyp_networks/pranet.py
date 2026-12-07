# Adapted from Chen-Ziyang/VPTTA (MIT). See THIRD_PARTY_NOTICES.txt.
import torch
import torch.nn as nn
import torch.nn.functional as F
from .res2net import res2net50_v1b_26w_4s


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        return x


class ReceptiveFieldBlock(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.relu = nn.ReLU(True)
        self.branch0 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
        )
        self.branch1 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channel, out_channel, 1),
            BasicConv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )
        self.conv_cat = BasicConv2d(4*out_channel, out_channel, 3, padding=1)
        self.conv_res = BasicConv2d(in_channel, out_channel, 1)

    def forward(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x_cat = self.conv_cat(torch.cat((x0, x1, x2, x3), 1))

        x = self.relu(x_cat + self.conv_res(x))
        return x


class PartialDecoder(nn.Module):
    def __init__(self, channel):
        super().__init__()

        self.conv_upsample1 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample2 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample3 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample4 = BasicConv2d(channel, channel, 3, padding=1)
        self.conv_upsample5 = BasicConv2d(2*channel, 2*channel, 3, padding=1)

        self.conv_concat2 = BasicConv2d(2*channel, 2*channel, 3, padding=1)
        self.conv_concat3 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv4 = BasicConv2d(3*channel, 3*channel, 3, padding=1)
        self.conv5 = nn.Conv2d(3*channel, 1, 1)

    def forward(self, x1, x2, x3):
        x1_up = F.interpolate(x1, size=x2.shape[-2:], mode="bilinear", align_corners=True)
        x2_up = F.interpolate(x2, size=x3.shape[-2:], mode="bilinear", align_corners=True)
        x1_twice = F.interpolate(x1_up, size=x3.shape[-2:], mode="bilinear", align_corners=True)
        x2_fused = self.conv_upsample1(x1_up) * x2
        x3_fused = self.conv_upsample2(x1_twice) * self.conv_upsample3(x2_up) * x3
        x2_fused = self.conv_concat2(torch.cat((x2_fused, self.conv_upsample4(x1_up)), 1))
        x2_fused = F.interpolate(x2_fused, size=x3.shape[-2:], mode="bilinear", align_corners=True)
        x3_fused = self.conv_concat3(torch.cat((x3_fused, self.conv_upsample5(x2_fused)), 1))
        return self.conv5(self.conv4(x3_fused))


class PraNet(nn.Module):
    encoder_path = "resnet"
    checkpoint_name = "PraNet"

    def __init__(self, channel=32):
        super(PraNet, self).__init__()
        # ---- ResNet Backbone ----
        self.resnet = res2net50_v1b_26w_4s()
        # ---- Receptive Field Block like module ----
        self.rfb2_1 = ReceptiveFieldBlock(512, channel)
        self.rfb3_1 = ReceptiveFieldBlock(1024, channel)
        self.rfb4_1 = ReceptiveFieldBlock(2048, channel)
        # ---- Partial Decoder ----
        self.agg1 = PartialDecoder(channel)
        # ---- reverse attention branch 4 ----
        self.ra4_conv1 = BasicConv2d(2048, 256, kernel_size=1)
        self.ra4_conv2 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv3 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv4 = BasicConv2d(256, 256, kernel_size=5, padding=2)
        self.ra4_conv5 = BasicConv2d(256, 1, kernel_size=1)
        # ---- reverse attention branch 3 ----
        self.ra3_conv1 = BasicConv2d(1024, 64, kernel_size=1)
        self.ra3_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra3_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra3_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1)
        # ---- reverse attention branch 2 ----
        self.ra2_conv1 = BasicConv2d(512, 64, kernel_size=1)
        self.ra2_conv2 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra2_conv3 = BasicConv2d(64, 64, kernel_size=3, padding=1)
        self.ra2_conv4 = BasicConv2d(64, 1, kernel_size=3, padding=1)

    def forward(self, image, *, return_features=False):
        encoder = self.resnet
        stem = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(image))))
        level2 = encoder.layer2(encoder.layer1(stem))
        level3 = encoder.layer3(level2)
        level4 = encoder.layer4(level3)
        coarse = self.agg1(self.rfb4_1(level4), self.rfb3_1(level3), self.rfb2_1(level2))

        crop4 = F.interpolate(coarse, size=level4.shape[-2:], mode="bilinear", align_corners=False)
        feature4 = self.ra4_conv1((1 - crop4.sigmoid()) * level4)
        feature4 = F.relu(self.ra4_conv2(feature4))
        feature4 = F.relu(self.ra4_conv3(feature4))
        feature4 = F.relu(self.ra4_conv4(feature4))
        refined4 = self.ra4_conv5(feature4) + crop4

        crop3 = F.interpolate(refined4, size=level3.shape[-2:], mode="bilinear", align_corners=False)
        feature3 = self.ra3_conv1((1 - crop3.sigmoid()) * level3)
        feature3 = F.relu(self.ra3_conv2(feature3))
        feature3 = F.relu(self.ra3_conv3(feature3))
        refined3 = self.ra3_conv4(feature3) + crop3

        crop2 = F.interpolate(refined3, size=level2.shape[-2:], mode="bilinear", align_corners=False)
        feature2 = self.ra2_conv1((1 - crop2.sigmoid()) * level2)
        feature2 = F.relu(self.ra2_conv2(feature2))
        feature2 = F.relu(self.ra2_conv3(feature2))
        output_size = image.shape[-2:]
        logits = F.interpolate(self.ra2_conv4(feature2) + crop2, size=output_size, mode="bilinear",
                               align_corners=False)
        if return_features:
            features = F.interpolate(feature2, size=output_size, mode="bilinear", align_corners=False)
            return logits, features
        return logits
