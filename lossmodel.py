import torch.nn as nn
import torch
import numpy as np
import CR
from MEFSSIM.lossfunction import MEFSSIM

def cutsize(x, y):

    start_x = np.random.randint(0, 256 - 32)  # x 轴方向起始位置范围为 [0, 224]
    start_y = np.random.randint(0, 256 - 32)  # y 轴方向起始位置范围为 [0, 224]

    # 截取 32x32 大小的子图
    sub_image = x[start_x:start_x + 32, start_y:start_y + 32]
    sub_label = y[start_x:start_x + 32, start_y:start_y + 32]
    return sub_image, sub_label

def overAnddown(x):
    # 标签变化

    random_increase = np.random.randint(50, 150)  # 在 [50, 150] 范围内生成随机增值

    # 模拟生成过曝光
    overexposed_image = np.minimum(x.cpu() + random_increase, 255)

    # 模拟生成低曝光
    underexposed_image = np.maximum(x.cpu() - random_increase, 0)
    return overexposed_image.cuda(), underexposed_image.cuda()


class contrastive_loss(nn.Module):
    def __init__(self):
        super(contrastive_loss, self).__init__()
        self.crloss = CR.ContrastLoss()
        self.mseloss = nn.MSELoss()
        self.mefssim = MEFSSIM()


    def forward(self, x, y):
        L1 = self.mseloss(x, y)
        L2 = self.mefssim(x, y)

        globalImage = x
        globallabel = y
        over_globalImage, under_globalImage = overAnddown(globallabel)
        LC11 = self.crloss(globalImage, globallabel, over_globalImage, mode='single', group_n=0)
        LC12 = self.crloss(globalImage, globallabel, under_globalImage, mode='single', group_n=0)
        # localImage, locallabel = cutsize(x, y)
        # over_localImage, under_localImage = overAnddown(locallabel)
        # LC21 = self.crloss(localImage, locallabel, over_localImage, mode='single', group_n=0)
        # LC22 = self.crloss(localImage, locallabel, under_localImage, mode='single', group_n=0)

        LC1 = LC11 + LC12
        # LC2 = LC21 + LC22
        LC = LC1

        loss = L1 + 0.2*LC
        return loss

