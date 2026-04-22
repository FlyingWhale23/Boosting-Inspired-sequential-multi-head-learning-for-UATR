import re
import utils
import argparse
import yaml
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from torch.utils.data import ConcatDataset
import random


config_path = './config1.yaml'
with open(config_path) as f:
    param = yaml.safe_load(f)

parser = argparse.ArgumentParser(description='STgram_MFN')
parser.add_argument('--train_dirs', default=param['train_dirs'], type=str, help='train dirs')
# args = parser.parse_args()
# print("train_dirs:", args.train_dirs)
# parser.add_argument('--add_dirs', default=param['add_dirs'], type=str, help='add dirs')
parser.add_argument('--sr', default=param['sr'], type=int, help='sample rate of wav files')
parser.add_argument('--secs', default=param['secs'], type=int, help='secs')
parser.add_argument('--power', default=param['power'], type=int, help='power')
parser.add_argument('--n_fft', default=param['n_fft'], type=int, help='n_fft')
parser.add_argument('--n_mels', default=param['n_mels'], type=int, help='n_mels')
parser.add_argument('--win_length', default=param['win_length'], type=int, help='win_length')
parser.add_argument('--hop_length', default=param['hop_length'], type=int, help='hop_length')
args = parser.parse_args()


class ASDDataset(Dataset):
    def __init__(self, args, file_list: list, load_in_memory=False):
        self.file_list = file_list          # 所有 wav 的路径列表
        self.args = args
        self.wav2mel = utils.Wave2Mel(
            sr=args.sr,
            power=args.power,
            n_fft=args.n_fft,
            n_mels=args.n_mels,
            win_length=args.win_length,
            hop_length=args.hop_length,
        )
        # 如果要用另一个 Wave2Mel 版本自己再切换就行
        # self.wav2mel = utils.Wave2Mel1(...)

        self.load_in_memory = load_in_memory

        # 如果选择预加载到内存，就先把 (x_mel, label) 全算好
        if load_in_memory:
            self.data_list = [self.transform(fn) for fn in file_list]
        else:
            self.data_list = []

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        """
        关键改动：返回 (x_mel, label, index)
        这里的 index 就是样本在 Dataset 中的编号，
        Trainer 里的 AdaBoost 样本权重就是用这个 index 来索引的。
        """
        if self.load_in_memory:
            x_mel, label = self.data_list[index]
        else:
            x_mel, label = self.transform(self.file_list[index])

        return x_mel, label, index  # ✅ 显式把 idx 传出去

    def transform(self, filename):
        # 从路径中解析机型名，比如 .../A/train/xxx.wav
        machine = filename.split('/')[-3]
        label = self.args.meta2label[machine]   # 0~4，对应 5 分类

        # 读 wav
        x, _ = librosa.core.load(filename, sr=self.args.sr, mono=True)
        # 截断到固定长度（secs 秒）
        x = x[: self.args.sr * self.args.secs]

        x_wav = torch.from_numpy(x)
        x_mel = self.wav2mel(x_wav)            # [n_mels, T] 之类

        return x_mel, label


class ASDDataset1(Dataset):
    def __init__(self, args, file_list: list, load_in_memory=False):
        self.file_list = file_list
        self.args = args
        self.wav2mel = utils.Wave2Mel(sr=args.sr, power=args.power,
                                      n_fft=args.n_fft, n_mels=args.n_mels,
                                      win_length=args.win_length, hop_length=args.hop_length)
        # self.wav2mel = utils.Wave2Mel1(sr=args.sr, power=args.power,
        #                               n_fft=args.n_fft, n_mels=args.n_mels,
        #                               win_length=args.win_length, hop_length=args.hop_length,
        #                               f_min = 100,
        #                               f_max = 8000)
        self.load_in_memory = load_in_memory
        self.data_list = [self.transform(filename) for filename in file_list] if load_in_memory else []

    def __getitem__(self, item):
        data_item = self.data_list[item] if self.load_in_memory else self.transform(self.file_list[item])
        return data_item

    def transform(self, filename):
        machine = filename.split('/')[-3]
        label = self.args.meta2label[machine]
        x, _ = librosa.core.load(filename, sr=self.args.sr, mono=True)
        x = x[: self.args.sr * self.args.secs]
        x_wav = torch.from_numpy(x)
        x_mel = self.wav2mel(x_wav)
        # print(x_mel.shape)
        return x_mel, label

    def __len__(self):
        return len(self.file_list)

class ASDDatasetNoise(Dataset):
    def __init__(self, args, file_list: list, load_in_memory=False, add_noise=False, noise_level=0.002):
        self.file_list = file_list
        self.args = args
        self.add_noise = add_noise
        self.noise_level = noise_level
        self.wav2mel = utils.Wave2Mel(sr=args.sr, power=args.power,
                                      n_fft=args.n_fft, n_mels=args.n_mels,
                                      win_length=args.win_length, hop_length=args.hop_length)
        self.load_in_memory = load_in_memory
        if self.load_in_memory:
            self.data_list = [self.transform(filename) for filename in self.file_list]
        else:
            self.data_list = []

    def calculate_noise_std(self, signal, snr_db):
        """根据给定的信噪比（分贝）计算所需的噪声标准差。"""
        power_signal = np.mean(signal ** 2)
        power_noise = power_signal / (10 ** (snr_db / 10))
        noise_std = np.sqrt(power_noise)
        return noise_std

    def transform(self, filename):
        machine = filename.split('/')[-2]
        label = self.args.meta2label[machine]
        x, _ = librosa.core.load(filename, sr=self.args.sr, mono=True)
        x = x[: self.args.sr * self.args.secs]
        # 随机选择一个SNR值，范围从10dB到50dB
        snr_db = random.uniform(10, 50)

        # 计算对应的噪声标准差
        noise_std = self.calculate_noise_std(x, snr_db)
        # 生成噪声并加到信号上
        noise = np.random.normal(0, noise_std, x.shape)
        x_noise = x + noise
        x_noise = np.clip(x_noise, -1.0, 1.0)# 确保音频信号仍在合理的范围内
        # print(x_noise.shape)
        x_noise = torch.from_numpy(x_noise)
        # print(x_noise.shape)
        x_mel_noise = self.wav2mel(x_noise.float())

        return x_noise, x_mel_noise, label

    def __getitem__(self, item):
        data_item = self.data_list[item] if self.load_in_memory else self.transform(self.file_list[item])
        return data_item

    def __len__(self):
        return len(self.file_list)


class ASDDatasetTS(Dataset):
    def __init__(self, args, file_list: list, load_in_memory=False, time_stretch_factor_range=(1, 1.2)):
        self.file_list = file_list
        self.args = args
        self.time_stretch_factor_range = time_stretch_factor_range
        self.wav2mel = utils.Wave2Mel(sr=args.sr, power=args.power,
                                      n_fft=args.n_fft, n_mels=args.n_mels,
                                      win_length=args.win_length, hop_length=args.hop_length)
        self.load_in_memory = load_in_memory
        if self.load_in_memory:
            self.data_list = [self.transform(filename) for filename in self.file_list]
        else:
            self.data_list = []

    def transform(self, filename):
        machine = filename.split('/')[-2]
        label = self.args.meta2label[machine]
        x, _ = librosa.core.load(filename, sr=self.args.sr, mono=True)
        x = x[: self.args.sr * self.args.secs]
        stretch_factor = random.uniform(*self.time_stretch_factor_range)
        x_stretched = librosa.effects.time_stretch(x, stretch_factor)

        # 如果拉伸后的信号长度超过设定长度，截断它
        if len(x_stretched) > self.args.sr * self.args.secs:
            x_stretched = x_stretched[:self.args.sr * self.args.secs]
        # 如果拉伸后的信号长度不足，用零填充
        elif len(x_stretched) < self.args.sr * self.args.secs:
            x_stretched = np.pad(x_stretched, (0, max(0, self.args.sr * self.args.secs - len(x_stretched))), 'constant')

        x_stretched_wav = torch.from_numpy(x_stretched)
        x_stretched_mel = self.wav2mel(x_stretched_wav)

        return x_stretched_wav, x_stretched_mel, label

    def __getitem__(self, item):
        data_item = self.data_list[item] if self.load_in_memory else self.transform(self.file_list[item])
        return data_item

    def __len__(self):
        return len(self.file_list)


