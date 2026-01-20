import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class DecomNet(nn.Module):
    def __init__(self, layer_num=5, channel=64, kernel_size=3):
        super(DecomNet, self).__init__()
        self.layer_num = layer_num

        self.conv0 = nn.Conv2d(4, channel, kernel_size * 3, padding=(kernel_size * 3)//2, padding_mode='replicate')
        
        self.convs = nn.ModuleList([
            nn.Conv2d(channel, channel, kernel_size, padding=kernel_size//2, padding_mode='replicate')
            for _ in range(layer_num)
        ])
        
        self.conv_out = nn.Conv2d(channel, 4, kernel_size, padding=kernel_size//2, padding_mode='replicate')
        
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        input_max, _ = torch.max(x, dim=1, keepdim=True) 
        input_im = torch.cat((input_max, x), dim=1)      
        
        feat = self.conv0(input_im)
        for conv in self.convs:
            feat = self.relu(conv(feat))
        
        out = self.conv_out(feat)
        out = self.sigmoid(out)
        
        R = out[:, 0:3, :, :]
        I = out[:, 3:4, :, :]
        return R, I

class RelightNet(nn.Module):
    def __init__(self, channel=64, kernel_size=3):
        super(RelightNet, self).__init__()

        self.conv0 = nn.Conv2d(4, channel, kernel_size, padding=1, padding_mode='replicate')
        self.conv1 = nn.Conv2d(channel, channel, kernel_size, stride=2, padding=1, padding_mode='replicate')
        self.conv2 = nn.Conv2d(channel, channel, kernel_size, stride=2, padding=1, padding_mode='replicate')
        self.conv3 = nn.Conv2d(channel, channel, kernel_size, stride=2, padding=1, padding_mode='replicate')

        self.conv_up1 = nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate')
        self.conv_up2 = nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate')
        self.conv_up3 = nn.Conv2d(channel, channel, kernel_size, padding=1, padding_mode='replicate')

        self.conv_fusion = nn.Conv2d(channel * 3, channel, kernel_size=1, padding=0)
        self.conv_out = nn.Conv2d(channel, 1, kernel_size=3, padding=1, padding_mode='replicate')
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, R, I):
        x = torch.cat((R, I), dim=1) # [B, 4, H, W]
        
        conv0 = self.conv0(x)
        conv1 = self.relu(self.conv1(conv0))
        conv2 = self.relu(self.conv2(conv1))
        conv3 = self.relu(self.conv3(conv2))
        
        up1 = F.interpolate(conv3, size=conv2.shape[2:], mode='nearest')
        deconv1 = self.relu(self.conv_up1(up1)) + conv2
        
        up2 = F.interpolate(deconv1, size=conv1.shape[2:], mode='nearest')
        deconv2 = self.relu(self.conv_up2(up2)) + conv1
        
        up3 = F.interpolate(deconv2, size=conv0.shape[2:], mode='nearest')
        deconv3 = self.relu(self.conv_up3(up3)) + conv0
        
        deconv1_resize = F.interpolate(deconv1, size=deconv3.shape[2:], mode='nearest')
        deconv2_resize = F.interpolate(deconv2, size=deconv3.shape[2:], mode='nearest')
        
        feature_gather = torch.cat((deconv1_resize, deconv2_resize, deconv3), dim=1)
        feature_fusion = self.conv_fusion(feature_gather)
        output = self.conv_out(feature_fusion)
        
        return output

class RetinexNet(nn.Module):
    def __init__(self):
        super(RetinexNet, self).__init__()
        self.decom_net = DecomNet()
        self.relight_net = RelightNet()

    def forward(self, input_low, input_high=None):

        R_low, I_low = self.decom_net(input_low)
        I_delta = self.relight_net(R_low, I_low)
        S = R_low * I_delta
        return S, R_low, I_low, I_delta