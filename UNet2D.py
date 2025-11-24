import json
from math import log10
import torch
from torch import nn
from math import exp
import torch.nn.functional as F
from torch.autograd import Variable
import scipy.io as sio
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from torch.utils.tensorboard import SummaryWriter
import logging
import os
from tqdm import tqdm
from collections import OrderedDict
import time
import math

torch.autograd.set_detect_anomaly(True)


def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
    return window


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)


class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = create_window(window_size, self.channel)

    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()

        if channel == self.channel and self.window.data.type() == img1.data.type():
            window = self.window
        else:
            window = create_window(self.window_size, channel)

            if img1.is_cuda:
                window = window.cuda(img1.get_device())
            window = window.type_as(img1)

            self.window = window
            self.channel = channel

        return _ssim(img1, img2, window, self.window_size, channel, self.size_average)


def ssim(img1, img2, window_size=11, size_average=True):
    (_, channel, _, _) = img1.size()
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


class GeneratorLoss(nn.Module):
    def __init__(self):
        super(GeneratorLoss, self).__init__()
        self.mse_loss = nn.MSELoss()

    def forward(self, out_images, target_images):
        # Image Loss
        image_loss = self.mse_loss(out_images, target_images)
        return image_loss


class ForecastDataset(Dataset):
    def __init__(self, data_dir, channel_max=[33.06, 36.73], channel_min=[18.41, 31.32]):
        self.data_dir = data_dir
        self.channel_max = channel_max
        self.channel_min = channel_min

        self.data_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')],
            key=lambda x: int(x.split('_')[-1].split('.')[0]))

        assert len(self.data_files) > 0, "No data files found."

    def __len__(self):
        return len(self.data_files)

    def __getitem__(self, idx):
        data_path = os.path.join(self.data_dir, self.data_files[idx])
        data = np.load(data_path)
        input_data = data[:14, :, :, :]
        output_data = data[14, :, :, :]

        for i in range(2):
            input_data[:, i, :, :] = (input_data[:, i, :, :] - self.channel_min[i]) / (
                    self.channel_max[i] - self.channel_min[i])
            output_data[i, :, :] = (output_data[i, :, :] - self.channel_min[i]) / (
                    self.channel_max[i] - self.channel_min[i])

        input_tensor = torch.from_numpy(input_data).to(torch.float32)
        output_tensor = torch.from_numpy(output_data).to(torch.float32).unsqueeze(0)

        return input_tensor, output_tensor


class DataDenormalizer:
    def __init__(self, stats_file='channel_stats.json'):
        with open(stats_file, 'r') as f:
            stats = json.load(f)
        self.channel_max = np.array(stats['channel_max'])
        self.channel_min = np.array(stats['channel_min'])

    def denormalize(self, data, is_chlorophyll_log_transformed=True):
        for i in range(3):
            data[i, :, :] = data[i, :, :] * (self.channel_max[i] - self.channel_min[i]) + self.channel_min[i]

        if is_chlorophyll_log_transformed:
            data[-1, :, :] = np.power(10, data[-1, :, :]) - 1e-6

        return data


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, residual=False):
        super().__init__()
        self.residual = residual
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, out_channels),
        )

    def forward(self, x):
        if self.residual:
            return F.gelu(x + self.double_conv(x))
        else:
            return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            DoubleConv(in_channels, in_channels, residual=True),
            DoubleConv(in_channels, out_channels, in_channels // 2),
        )

        self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)

    def forward(self, x, skip_x):
        x = self.up(x)
        x = torch.cat([skip_x, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, c_in=1, c_out=1, device="cuda", ):
        super().__init__()
        self.device = device
        self.inc = DoubleConv(c_in, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 256)

        self.bot1 = DoubleConv(256, 512)
        self.bot2 = DoubleConv(512, 512)
        self.bot3 = DoubleConv(512, 256)

        self.up1 = Up(512, 128)
        self.up2 = Up(256, 64)
        self.up3 = Up(128, 64)
        self.outc = nn.Conv2d(64, c_out, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x4 = self.bot1(x4)
        x4 = self.bot2(x4)
        x4 = self.bot3(x4)

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        output = self.outc(x)
        return output

from torch.optim.optimizer import Optimizer, required

class RAdam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, degenerated_to_sgd=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))

        self.degenerated_to_sgd = degenerated_to_sgd
        if isinstance(params, (list, tuple)) and len(params) > 0 and isinstance(params[0], dict):
            for param in params:
                if 'betas' in param and (param['betas'][0] != betas[0] or param['betas'][1] != betas[1]):
                    param['buffer'] = [[None, None, None] for _ in range(10)]
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        buffer=[[None, None, None] for _ in range(10)])
        super(RAdam, self).__init__(params, defaults)

    def __setstate__(self, state):
        super(RAdam, self).__setstate__(state)

    def step(self, closure=None):

        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad.data.float()
                if grad.is_sparse:
                    raise RuntimeError('RAdam does not support sparse gradients')

                p_data_fp32 = p.data.float()

                state = self.state[p]

                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p_data_fp32)
                    state['exp_avg_sq'] = torch.zeros_like(p_data_fp32)
                else:
                    state['exp_avg'] = state['exp_avg'].type_as(p_data_fp32)
                    state['exp_avg_sq'] = state['exp_avg_sq'].type_as(p_data_fp32)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                exp_avg_sq.mul_(beta2).addcmul_(1 - beta2, grad, grad)
                exp_avg.mul_(beta1).add_(1 - beta1, grad)

                state['step'] += 1
                buffered = group['buffer'][int(state['step'] % 10)]
                if state['step'] == buffered[0]:
                    N_sma, step_size = buffered[1], buffered[2]
                else:
                    buffered[0] = state['step']
                    beta2_t = beta2 ** state['step']
                    N_sma_max = 2 / (1 - beta2) - 1
                    N_sma = N_sma_max - 2 * state['step'] * beta2_t / (1 - beta2_t)
                    buffered[1] = N_sma

                    if N_sma >= 5:
                        step_size = math.sqrt(
                            (1 - beta2_t) * (N_sma - 4) / (N_sma_max - 4) * (N_sma - 2) / N_sma * N_sma_max / (
                                    N_sma_max - 2)) / (1 - beta1 ** state['step'])
                    elif self.degenerated_to_sgd:
                        step_size = 1.0 / (1 - beta1 ** state['step'])
                    else:
                        step_size = -1
                    buffered[2] = step_size

                if N_sma >= 5:
                    if group['weight_decay'] != 0:
                        p_data_fp32.add_(-group['weight_decay'] * group['lr'], p_data_fp32)
                    denom = exp_avg_sq.sqrt().add_(group['eps'])
                    p_data_fp32.addcdiv_(-step_size * group['lr'], exp_avg, denom)
                    p.data.copy_(p_data_fp32)
                elif step_size > 0:
                    if group['weight_decay'] != 0:
                        p_data_fp32.add_(-group['weight_decay'] * group['lr'], p_data_fp32)
                    p_data_fp32.add_(-step_size * group['lr'], exp_avg)
                    p.data.copy_(p_data_fp32)

        return loss


if __name__ == '__main__':
    batch_size = 16
    NUM_EPOCHS = 500
    lr = 1e-3
    dir_checkpoint_G = f''

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    data_dir = r''
    all_dataset = ForecastDataset(data_dir=data_dir, )

    total_len = len(all_dataset)
    train_len = int(0.7 * total_len)
    train_indices = list(range(train_len))
    val_indices = list(range(train_len, total_len))

    train_dataset = Subset(all_dataset, train_indices)
    val_dataset = Subset(all_dataset, val_indices)

    print(len(train_dataset))
    print(len(val_dataset))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    train_size = len(train_loader)
    val_size = len(val_loader)
    print(train_size, val_size)

    logging.info(f'''Starting training:
        Epochs:          {NUM_EPOCHS}
        Batch size:      {batch_size}
        Learning rate:   {lr}
        Training size:   {train_size}
        Validation size: {val_size}
        Device:          {device}
    ''')

    netG = UNet(c_in=28, )
    print('# generator parameters:', sum(param.numel() for param in netG.parameters()))

    checkpoint_G_path = None

    if checkpoint_G_path is not None and os.path.exists(checkpoint_G_path):
        netG.load_state_dict(torch.load(checkpoint_G_path, map_location=device))
        print(f"Loaded model from {checkpoint_G_path}")

    generator_criterion = GeneratorLoss()

    netG = netG.to(device)
    generator_criterion.to(device)

    optimizerG = RAdam(netG.parameters(), lr=lr)

    writer = SummaryWriter(comment=f'LR_{lr}_BS_{batch_size}_UNet2D')

    for epoch in range(0, NUM_EPOCHS):
        train_bar = tqdm(train_loader)

        netG.train()

        G_total_loss = 0
        for in_data, ground_truth in train_bar:
            ground_truth = Variable(ground_truth)[:, :, 0, :]
            ground_truth = ground_truth.to(device)
            in_data = Variable(in_data)
            b, _, _, h, w = in_data.shape
            in_data = in_data.reshape(b, -1, h, w)
            in_data = in_data.to(device)

            pred_out = netG(in_data)
            netG.zero_grad()

            g_loss = generator_criterion(pred_out, ground_truth)
            g_loss.backward()
            optimizerG.step()

            G_total_loss += g_loss.item()

        avg_G_loss = G_total_loss / len(train_loader)

        train_bar.set_description(desc='[%d/%d] Loss_G: %.4f' % (
            epoch, NUM_EPOCHS, avg_G_loss))

        writer.add_scalar('G_Loss/train', avg_G_loss, epoch)

        try:
            os.mkdir(dir_checkpoint_G)
            logging.info('Created checkpoint directory')
        except OSError:
            pass
        torch.save(netG.state_dict(),
                   dir_checkpoint_G + f'netG_epoch_{epoch + 1}.pth')
        logging.info(f'Checkpoint {epoch + 1} saved !')

        netG.eval()
        with torch.no_grad():
            total_mse = 0
            total_ssmi = 0
            total_psnr = 0
            val_bar = tqdm(val_loader)
            for val_in, val_truth in val_bar:
                val_truth = val_truth[:, :, 0, :]
                b, _, _, h, w = val_in.shape
                val_in = val_in.reshape(b, -1, h, w)
                val_in = val_in.to(device)
                val_truth = val_truth.to(device)
                pred = netG(val_in)

                batch_mse = ((pred - val_truth) ** 2).data.mean()
                total_mse += batch_mse
                batch_ssim = ssim(pred, val_truth).item()
                total_ssmi += batch_ssim
                batch_psnr = 10 * log10(
                    (val_truth.max() ** 2) / batch_mse)
                total_psnr += batch_psnr
        avg_total_ssmi = total_ssmi / len(val_loader)
        avg_total_psnr = total_psnr / len(val_loader)
        avg_total_mse = total_mse / len(val_loader)
        val_bar.set_description(
            desc='[converting LR images to SR images] PSNR: %.4f dB SSIM: %.4f MSE: %.4f' % (
                avg_total_psnr, avg_total_ssmi, avg_total_mse))

        writer.add_scalar('SSMI/val', avg_total_ssmi, epoch)
        writer.add_scalar('PSNR/val', avg_total_psnr, epoch)
        writer.add_scalar('MSE/val', avg_total_mse, epoch)

    writer.close()
