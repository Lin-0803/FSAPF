
#from progressive_attetion import netDemo
import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.utils.data import Dataset, DataLoader, TensorDataset
import numpy as np
import scipy.misc
import utils as ut
from lossmodel import contrastive_loss
from Get_labelsvd import get_labelsvd
from Get_labelsvd_energy import get_labelsvd
from SVD_net import SVDmodel
#from Datadown import MyDataset
from SSIM_loss import SSIM
import os



def save_img(img, im_name, save_folder_name):
    img_np = img.data.cpu().numpy()  # torch.Variable stored in GPU => ndarray
    img_np = np.array(img_np, np.float32)

    # if normal:  #normalize output image
    #    img_max = np.max(img_np)
    #    img_min = np.min(img_np)
    #    img_cont = (img_np-img_min)/(img_max-img_min)
    export_name = save_folder_name + str(im_name) + '.png'

    # img_pl = Image.fromarray(img_np)
    # if img_pl.mode != 'L':
    #    img_pl = img_pl.convert('L')
    # img_pl = img_pl*255
    # img_pl.save(export_name)
    scipy.misc.imsave(export_name, img_np)


class NPCCloss(nn.Module):

    def __init__(self):
        super(NPCCloss, self).__init__()

    def forward(self, x, y):
        x = x.view(256 ** 2, -1)
        y = y.view(256 ** 2, -1)
        x_mean = torch.mean(x, dim=0, keepdim=True)
        y_mean = torch.mean(y, dim=0, keepdim=True)
        vx = (x - x_mean)
        vy = (y - y_mean)
        c = torch.mean(vx * vy, dim=0) / (
                    torch.sqrt(torch.mean(vx ** 2, dim=0) + 1e-08) * torch.sqrt(torch.mean(vy ** 2, dim=0) + 1e-08))
        output = torch.mean(-c)  # torch.mean(1-c**2)
        return output

class ConfMatrix(object):
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.mat = None

    def update(self, pred, target):
        n = self.num_classes
        if self.mat is None:
            self.mat = torch.zeros((n, n), dtype=torch.int64, device=pred.device)
        with torch.no_grad():
            k = (target >= 0) & (target < n)
            inds = n * target[k].to(torch.int64) + pred[k]
            self.mat += torch.bincount(inds, minlength=n ** 2).reshape(n, n)

    def get_metrics(self):
        h = self.mat.float()
        acc = torch.diag(h).sum() / h.sum()
        iu = torch.diag(h) / (h.sum(1) + h.sum(0) - torch.diag(h))
        return torch.mean(iu).item(), acc.item()

def CaulDOP(I0, I45, I90, I135):
    I0 = I0.cpu()
    I0 = I0.detach().numpy()
    I45 = I45.cpu()
    I45 = I45.detach().numpy()
    I90 = I90.cpu()
    I90 = I90.detach().numpy()
    I135 = I135.cpu()
    I135 = I135.detach().numpy()

    S0 = 0.5 * (I0 + I90)
    S1 = I0 - I90
    S2 = I45 - I135

    DOP = np.sqrt(S1**2 + S2**2) / S0

    return DOP

def create_directory(parent_path, folder_name):
    directory_path = os.path.join(parent_path, folder_name)
    try:
        os.makedirs(directory_path, exist_ok=True)
        #print(f"目录 '{directory_path}' 已创建或已存在。")
    except Exception as e:
        print(f"创建目录时出错: {e}")




if __name__ == '__main__':
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    f = open('./Rloss_history_S1.txt', 'w+')
    # Load the preprocessed MNIST dataset

    X_train1 = np.load('./train0-2ml.npy')
    X_train1 = Variable(torch.from_numpy(X_train1).float(), requires_grad=False)

    X_train2 = np.load('./train45-2ml.npy')
    X_train2 = Variable(torch.from_numpy(X_train2).float(), requires_grad=False)

    X_train3 = np.load('./train90-2ml.npy')
    X_train3 = Variable(torch.from_numpy(X_train3).float(), requires_grad=False)



    y_train = np.load('./trainLabel-2ml.npy')
    y_train = Variable(torch.from_numpy(y_train).float(), requires_grad=False)

    y_trainp = np.load('./trainLabelDOP-2ml.npy')
    y_trainp = Variable(torch.from_numpy(y_trainp).float(), requires_grad=False)


    # Subsample the data
    train_size = 2000
    validation_size = 10
    # test_size = 20
    # test_size = X_test.shape[0]

    mask = list(range(train_size, train_size + validation_size))
    X_val1 = X_train1[mask]
    X_val2 = X_train2[mask]
    X_val3 = X_train3[mask]


    y_val = y_train[mask]
    y_valp = y_trainp[mask]
    mask = list(range(train_size))
    X_train1 = X_train1[mask]
    X_train2 = X_train2[mask]
    X_train3 = X_train3[mask]


    y_train = y_train[mask]
    y_trainp = y_trainp[mask]

    # print the data shape
    MNIST_data = {
        'X_train: ': X_train1, 'y_train: ': y_train,
        'X_val: ': X_val1, 'y_val: ': y_val,
    }
    for k, v in list(MNIST_data.items()):
        print(('%s: ' % k, v.shape))
        f.write(str(k) + str(v.shape) + '\n')
        f.flush()

    # Use TensorDaraset directly to wrap the data into Dataset class
    MNIST_train = TensorDataset(X_train1, X_train2, X_train3, y_train, y_trainp)
    MNIST_val = TensorDataset(X_val1, X_val2, X_val3, y_val, y_valp)
    # MNIST_test = TensorDataset(X_test, y_test)

    # Dataloader begins
    batch_size = 2
    train_loader = DataLoader(dataset=MNIST_train, batch_size=batch_size,
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(dataset=MNIST_val, batch_size=batch_size,
                            shuffle=True, num_workers=0)
    # test_batch_size = 1
    # test_loader = DataLoader(dataset=MNIST_test, batch_size=test_batch_size,
    #                             shuffle=True, num_workers=test_batch_size)

    # Model
    # model = U_net(in_channels=1, out_channels=1).cuda()
    model = SVDmodel().cuda()

    # best_epoch = 28
    # model_path = './XR/model/Rmodel_epoch_' + str(best_epoch) + '.pkl'
    # model.load_state_dict(torch.load(model_path))

    # model.apply(weights_init)

    # Optimization
    #criterion1 = nn.MSELoss().cuda()
    criterion2 = SSIM().cuda()
    #criterion1 = NPCCloss().cuda()
    criterion = contrastive_loss().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    # optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4, nesterov=True)
    lr_schduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.1)

    # Train
    n_epochs = 200
    iter_per_epoch = int(train_size / batch_size)
    print("Initializing Training!")
    f.write("Initializing Training!\n")
    f.flush()

    best_epoch = 0
    min_loss = 1
    trainout_dir = './XR/Qmix/epoch'

    avg_cost = np.zeros([n_epochs, 5], dtype=np.float32)
    lambda_weight = np.ones([5, n_epochs])
    T = 2

    for epoch in range(n_epochs):
        lr_schduler.step()  # Adjust L_r every 10 epoch
        index = epoch
        cost = np.zeros(5, dtype=np.float32)
        if index == 0 or index == 1:
            lambda_weight[:, index] = 1.0
        else:
            w_1 = avg_cost[index - 1, 0] / avg_cost[index - 2, 0]
            w_2 = avg_cost[index - 1, 1] / avg_cost[index - 2, 1]
            w_3 = avg_cost[index - 1, 2] / avg_cost[index - 2, 2]
            w_4 = avg_cost[index - 1, 3] / avg_cost[index - 2, 3]
            w_5 = avg_cost[index - 1, 4] / avg_cost[index - 2, 4]

            lambda_weight[0, index] = 5 * np.exp(w_1 / T) / (np.exp(w_1 / T) + np.exp(w_2 / T) + np.exp(w_3 / T) + np.exp(w_4 / T) + np.exp(w_5 / T))
            lambda_weight[1, index] = 5 * np.exp(w_2 / T) / (np.exp(w_1 / T) + np.exp(w_2 / T) + np.exp(w_3 / T) + np.exp(w_4 / T) + np.exp(w_5 / T))
            lambda_weight[2, index] = 5 * np.exp(w_3 / T) / (np.exp(w_1 / T) + np.exp(w_2 / T) + np.exp(w_3 / T) + np.exp(w_4 / T) + np.exp(w_5 / T))
            lambda_weight[3, index] = 5 * np.exp(w_4 / T) / (np.exp(w_1 / T) + np.exp(w_2 / T) + np.exp(w_3 / T) + np.exp(w_4 / T) + np.exp(w_5 / T))
            lambda_weight[4, index] = 5 * np.exp(w_5 / T) / (np.exp(w_1 / T) + np.exp(w_2 / T) + np.exp(w_3 / T) + np.exp(w_4 / T) + np.exp(w_5 / T))
            # a = lambda_weight[0, index]
            # print(lambda_weight[0, index])


        model.train()
        train_loss = 0

        # mini-batch training using torch
        Fname = 'epoch' + str(epoch + 1)
        create_directory('./XR/Qmix', Fname)
        save_dir = trainout_dir + str(epoch + 1) + '/train_out'
        avg_loss = []
        for i, (inputs1, inputs2, inputs3, labels, labeldop) in enumerate(train_loader):
            optimizer.zero_grad()
            inputs1, labels = inputs1.cuda(), labels.cuda()
            inputs2, labels = inputs2.cuda(), labels.cuda()
            inputs3, labels = inputs3.cuda(), labels.cuda()
            labeldop = labeldop.cuda()


            inputs1 = inputs1.unsqueeze(1)
            inputs2 = inputs2.unsqueeze(1)
            inputs3 = inputs3.unsqueeze(1)



            #g_label = get_labelsvd(labels)
            g_label, k_values = get_labelsvd(labels)

            outputs, outputs_g0, outputs_g1, outputs_g2, DOP = model(inputs1, inputs2, inputs3)  # (batch_size,1,256,256)

            #outputs = torch.squeeze(outputs)  # (256,256)
            #labels = labels.unsqueeze(1)  # (batch_size,32,32) => (batch_size,1,32,32)
            # g_label[0] = g_label[0].unsqueeze(1).float()
            # g_label[1] = g_label[1].unsqueeze(1).float()
            # g_label[2] = g_label[2].unsqueeze(1).float()


            g_label[0] = g_label[0].float()
            g_label[1] = g_label[1].float()
            g_label[2] = g_label[2].float()
            # labels = nn.UpsamplingNearest2d(scale_factor=8)(labels) #(batch_size,1,256,256)
            #labels = torch.squeeze(labels)  # (256,256)
            # DOP = CaulDOP(I0, I45, I90, I135)


            loss_svd1 = criterion2(outputs_g0, g_label[0])
            loss_svd2 = criterion2(outputs_g1, g_label[1])
            loss_svd3 = criterion2(outputs_g2, g_label[2])
            outputs_g = outputs_g0 + outputs_g1 + outputs_g2
            loss = criterion(outputs_g, labels)
            loss_polar = criterion2(DOP, labeldop)

            lossSum = lambda_weight[0, index] * loss + lambda_weight[1, index] * loss_svd1 + lambda_weight[2, index] * loss_svd2 + lambda_weight[3, index] * loss_svd3 + lambda_weight[4, index] * loss_polar


            train_loss += lossSum.cpu().item()

            cost[0] = loss.item()
            cost[1] = loss_svd1.item()
            cost[2] = loss_svd2.item()
            cost[3] = loss_svd3.item()
            cost[4] = loss_polar.item()

            avg_cost[index, :5] += cost[:5] / train_size

            # Update weights
            lossSum.backward()
            optimizer.step()

            print('Epochs: ', str(epoch + 1), '| iterations/iter_per_epoch:', str(i + 1), '/',
                  str(iter_per_epoch), ' ==>', 'Train loss:', train_loss / (i + 1))

            if (i + 1) % 50 == 0:
                # save_img(outputs, i+1, save_dir)
                outputs = (outputs_g[0] + 1) / 2.0 * 255.0
                export_name = save_dir + str(i + 1) + '.png'
                ut.save_image(outputs, export_name, nrow=8, padding=0, normalize=True, range=None, scale_each=False,
                              pad_value=0)

            if (i + 1) % 100 == 0:
                f.write('Epochs: ' + str(epoch + 1) + '\t' + 'iterations/iter_per_epoch:' + str(i + 1) + '/'
                        + str(iter_per_epoch) + '\t' + 'Train loss:' + str(train_loss / (i + 1)) + '\n')
                f.flush()



        # Validation every 1 epochs
        if (epoch + 1) % 1 == 0:
            print('A validation every 1 epochs!')
            f.write('A validation every 1 epochs!\n')
            f.flush()

            # mini-batch validating using torch
            val_loss = 0
            for i, (inputs1, inputs2, inputs3, labels, labeldop) in enumerate(val_loader):
                with torch.no_grad():
                    inputs1, labels = inputs1.cuda(), labels.cuda()
                    inputs2, labels = inputs2.cuda(), labels.cuda()
                    inputs3, labels = inputs3.cuda(), labels.cuda()
                    inputs1 = inputs1.unsqueeze(1)
                    inputs2 = inputs2.unsqueeze(1)
                    inputs3 = inputs3.unsqueeze(1)

                    #g_label = get_labelsvd(labels)
                    g_label, k_values = get_labelsvd(labels)

                    outputs, outputs_g0, outputs_g1, outputs_g2, DOP = model(inputs1, inputs2, inputs3)  # (batch_size,1,256,256)

                    # outputs = torch.squeeze(outputs)  # (256,256)
                    #labels = labels.unsqueeze(1)  # (batch_size,32,32) => (batch_size,1,32,32)
                    # g_label[0] = g_label[0].unsqueeze(1).float()
                    # g_label[1] = g_label[1].unsqueeze(1).float()
                    # g_label[2] = g_label[2].unsqueeze(1).float()
                    # labels = nn.UpsamplingNearest2d(scale_factor=8)(labels) #(batch_size,1,256,256)
                    # labels = torch.squeeze(labels)  # (256,256)

                    g_label[0] = g_label[0].float()
                    g_label[1] = g_label[1].float()
                    g_label[2] = g_label[2].float()

                    loss_svd1 = criterion2(outputs_g0, g_label[0])
                    loss_svd2 = criterion2(outputs_g1, g_label[1])
                    loss_svd3 = criterion2(outputs_g2, g_label[2])
                    outputs_g = outputs_g0 + outputs_g1 + outputs_g2
                    loss = criterion(outputs_g, labels)

                    lossSum = loss + loss_svd1 + loss_svd2 + loss_svd3

                    val_loss += lossSum.cpu().item()


            val_loss = val_loss / (i + 1)

            print('Val loss:', val_loss)
            f.write('Val loss: ' + str(val_loss) + '\n')
            f.flush()

            # save the best model with minimal validation loss
            # if val_loss < min_loss:
            #     best_epoch = epoch
            #     min_loss = val_loss
            torch.save(model.state_dict(), './XR/model/Rmodel_epoch_{0}.pkl'.format(epoch + 28))
            print('model{} saved!'.format(epoch + 1))
            f.write('model' + str(epoch + 1) + 'saved!' + '\n')
            f.flush()

    f.close()











