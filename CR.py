import torch.nn as nn
import torch
import os
from torch.nn import functional as F
from torchvision import models
import torchvision.transforms as transforms
#from models.networks import PerceptualLoss


class PerceptualLoss():
    def contentFunc(self):
        conv_3_3_layer = 14
        cnn = models.vgg19(pretrained=True).features
        cnn = cnn.cuda()
        model = nn.Sequential()
        model = model.cuda()
        for i, layer in enumerate(list(cnn)):
            model.add_module(str(i), layer)
            if i == conv_3_3_layer:
                break
        return model

    def __init__(self, loss):
        self.criterion = loss
        self.contentFunc = self.contentFunc()
        self.cnn = nn.Conv2d(1, 3, 1).cuda()

    def get_loss(self, fakeIm, realIm):
        fakeIm = self.cnn(fakeIm)
        realIm = self.cnn(realIm)
        f_fake = self.contentFunc.forward(fakeIm)
        f_real = self.contentFunc.forward(realIm)
        f_real_no_grad = f_real.detach()
        loss = self.criterion(f_fake, f_real_no_grad)
        return loss


class ContrastLoss(nn.Module):
    def __init__(self, ablation=False):

        super(ContrastLoss, self).__init__()
        self.l1 = nn.L1Loss()
        self.weights = [1.0, 1.0, 1.0, 1.0]
        self.ab = ablation

    def forward(self, a, p, n, mode, group_n):
        loss = 0
        self.perceptualloss = PerceptualLoss(torch.nn.MSELoss())

        if group_n == 0:
            if(mode == 'single'):
                for i in range(len(a)):
                    d_ap = self.perceptualloss.get_loss(a, p)
                    if not self.ab:
                        d_an = self.perceptualloss.get_loss(a, n)
                        contrastive = d_ap / (d_an + 1e-7)
                    else:
                        contrastive = d_ap

                    loss += self.weights[i] * contrastive
            elif(mode == 'multiple'):
                for i in range(len(a)):

                    d_ap = self.perceptualloss.get_loss(
                        a[i], p[i])
                    if not self.ab:
                        d_an = self.perceptualloss.get_loss(
                        a[i], n[i])
                        contrastive = d_ap / (d_an + 1e-7)
                    else:
                        contrastive = d_ap

                    loss += self.weights[i] * contrastive
            return loss

