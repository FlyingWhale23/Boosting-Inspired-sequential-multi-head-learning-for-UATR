import os
import torch
import torch.nn as nn
from tqdm import tqdm
import numpy as np
import torch.nn.functional as F
import sklearn
from sklearn.mixture import GaussianMixture
from loss import ASDLoss
import utils


class Trainer:
    def __init__(self, *args, **kwargs):
        self.args = kwargs['args']
        self.net = kwargs['net']
        self.optimizer = kwargs['optimizer']
        self.scheduler = kwargs['scheduler']
        self.writer = self.args.writer
        self.logger = self.args.logger
        # E:\STgram - MFN - main\runs\STgram - MFN(m=0.7, s=30)
        self.criterion = ASDLoss().to(self.args.device)
        self.transform = kwargs['transform']
    def train(self, train_loader):
        # self.test(save=False)
        model_dir = os.path.join(self.writer.log_dir, 'model')
        os.makedirs(model_dir, exist_ok=True)
        epochs = self.args.epochs
        valid_every_epochs = self.args.valid_every_epochs
        early_stop_epochs = self.args.early_stop_epochs
        start_valid_epoch = self.args.start_valid_epoch
        num_steps = len(train_loader)
        self.sum_train_steps = 0
        self.sum_valid_steps = 0
        best_metric = 100000000
        no_better_epoch = 0
        for epoch in range(0, epochs + 1):
            # train
            sum_loss = 0
            self.net.train()
            train_bar = tqdm(train_loader, total=num_steps, desc=f'Epoch-{epoch}')
            # tqdm是一个Python快速、可扩展的进度条工具库
            for (x_mels, labels) in train_bar:
                # forward
                # print(labels)
                # # tensor([1, 1, 0, 2, 0, 1, 3, 0, 3, 2, 2, 0, 1, 2, 3, 1])
                x_mels = x_mels.float().to(self.args.device)
                # x_wavs= x_wavs.unsqueeze(1)
                # print(x_wavs.shape)
                labels = labels.reshape(-1).long().to(self.args.device)
                # print(x_wavs.shape, x_mels.shape, labels.shape)
                # print(labels)
                # # tensor([0, 2, 0, 0, 3, 0, 3, 2, 1, 0, 0, 1, 3, 0, 2, 0], device='cuda:0')
                # logits = self.net(x_wavs, labels)
                logits = self.net(x_mels)
                # print(logits)
                # loss = self.criterion(logits, labels)
                loss = self.criterion(logits, labels, self.net)
                train_bar.set_postfix(loss=f'{loss.item():.5f}')
                # backward
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                # visualization
                self.writer.add_scalar(f'train_loss', loss.item(), self.sum_train_steps)
                sum_loss += loss.item()
                self.sum_train_steps += 1
            avg_loss = sum_loss / num_steps
            if self.scheduler is not None and epoch >= self.args.start_scheduler_epoch:
                self.scheduler.step()
            self.logger.info(f'Epoch-{epoch}\tloss:{avg_loss:.5f}')
            # valid
            if (epoch - start_valid_epoch) % valid_every_epochs == 0 and epoch >= start_valid_epoch:
                avg_loss, avg_acc = self.test(save=False, gmm_n=False)
                self.writer.add_scalar(f'loss', avg_loss, epoch)
                self.writer.add_scalar(f'acc', avg_acc, epoch)
                if avg_loss <= best_metric:
                    no_better_epoch = 0
                    best_metric = avg_loss
                    best_model_path = os.path.join(model_dir, 'best_checkpoint.pth.tar')
                    utils.save_model_state_dict(best_model_path, epoch=epoch,
                                                net=self.net.module if self.args.dp else self.net,
                                                optimizer=None)
                    self.logger.info(f'Best epoch now is: {epoch:4d}')
                else:
                    # early stop
                    no_better_epoch += 1
                    if no_better_epoch > early_stop_epochs > 0: break
            # save last 10 epoch state dict
            if epoch >= self.args.start_save_model_epochs:
                if (epoch - self.args.start_save_model_epochs) % self.args.save_model_interval_epochs == 0:
                    model_path = os.path.join(model_dir, f'{epoch}_checkpoint.pth.tar')
                    utils.save_model_state_dict(model_path, epoch=epoch,
                                                net=self.net.module if self.args.dp else self.net,
                                                optimizer=None)

    def test(self, save=False, gmm_n=False):
        """
            gmm_n if set as number, using GMM estimator (n_components of GMM = gmm_n)
            if gmm_n = sub_center(arcface), using weight vector of arcface as the mean vector of GMM
        """
        csv_lines = []
        sum_loss, sum_acc, num = 0, 0, 0
        result_dir = os.path.join(self.args.result_dir, self.args.version)
        if gmm_n:
            result_dir = os.path.join(self.args.result_dir, self.args.version, f'GMM-{gmm_n}')
        os.makedirs(result_dir, exist_ok=True)
        self.net.eval()
        net = self.net.module if self.args.dp else self.net
        print('\n' + '=' * 20)
        for index, (target_dir, train_dir) in enumerate(zip(sorted(self.args.valid_dirs), sorted(self.args.train_dirs))):
            machine_type = target_dir.split('/')[-2]
            # result csv
            csv_lines.append([machine_type])
            csv_lines.append(['LOSS', 'ACC'])
            # csv_lines.append(['id', 'AUC', 'pAUC'])
            performance = []
            # meta = machine_type
            # label = self.args.meta2label[meta]
            # 0
            label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
            current_label = label_map[machine_type]
            # 加载该类别目录下的文件和标签
            test_files, y_true = utils.create_test_file_list(target_dir, current_label)
            # test_files, y_true = utils.create_test_file_list(target_dir, dir_name='test')
            # print(test_files)
            y_true = torch.tensor(y_true, dtype=torch.int32)
            # print(y_true)
            labels = y_true.reshape(-1).long().to(self.args.device)
            # print(labels)
            csv_path = os.path.join(result_dir, f'{machine_type}.csv')
            score_list = []
            y_pred = [0. for _ in test_files]
            # print(y_pred)
            l = len(test_files)
            predict = torch.zeros([l, 5], device=self.args.device)
            # print(predict)
            for file_idx, file_path in enumerate(test_files):
                x_mel, label = self.transform(file_path)
                x_mel = x_mel.unsqueeze(0).float().to(self.args.device)
                label = torch.tensor([label]).long().to(self.args.device)
                # print(label)
                # tensor([0], device='cuda:0')
                with torch.no_grad():
                    predict_ids = net(x_mel)
                    predict[file_idx] = predict_ids
                    probs = F.softmax(predict_ids, dim=1).squeeze().cpu().numpy()
                    result = np.argmax(probs)
                    y_pred[file_idx] = result
                    # print(predict)
                score_list.append([os.path.basename(file_path), y_pred[file_idx]])
            if save:
                utils.save_csv(csv_path, score_list)
                # compute auc and pAuc
            # max_fpr = 0.1
            # auc = sklearn.metrics.roc_auc_score(y_true, y_pred)
            # p_auc = sklearn.metrics.roc_auc_score(y_true, y_pred, max_fpr=max_fpr)
            # print(predict.shape)
            # print(probs)
            # print(predict)
            # print(labels)
            # print(y_pred)
            # loss = self.criterion(predict, labels)
            loss = self.criterion(predict, labels, self.net)
            loss = loss.cpu().item()
            # print(loss)
            y_pred_tensor = torch.tensor(y_pred, device=self.args.device)
            same_count = torch.eq(y_pred_tensor, labels).sum().item()
            acc = same_count/l
            # print(acc)
            csv_lines.append([loss, acc])
            performance.append([loss, acc])

            # calculate averages for AUCs and pAUCs
            averaged_performance = np.mean(np.array(performance, dtype=float), axis=0)
            mean_loss, mean_acc = averaged_performance[0], averaged_performance[1]
            self.logger.info(f'{machine_type}\t\tloss: {mean_loss:.3f}\tacc: {mean_acc:.3f}')
            csv_lines.append(['Average'] + list(averaged_performance))
            sum_loss += mean_loss
            sum_acc += mean_acc
            num += 1
        avg_loss, avg_acc = sum_loss / num, sum_acc / num
        # print(num)
        csv_lines.append(['Total Average', avg_loss, avg_acc])
        self.logger.info(f'Total average:\t\tloss: {avg_loss:.3f}\tacc: {avg_acc:.3f}')
        result_path = os.path.join(result_dir, 'result.csv')
        if save:
            utils.save_csv(result_path, csv_lines)
        return avg_loss, avg_acc

    def evaluator(self, save=True, gmm_n=False):
        csv_lines = []
        sum_loss, sum_acc, num = 0, 0, 0
        result_dir = os.path.join('./evaluator/teams', self.args.version)
        os.makedirs(result_dir, exist_ok=True)

        self.net.eval()
        net = self.net.module if self.args.dp else self.net
        print('\n' + '=' * 20)
        for index, (target_dir, train_dir) in enumerate(zip(sorted(self.args.test_dirs), sorted(self.args.train_dirs))):
            machine_type = target_dir.split('/')[-2]
            csv_lines.append([machine_type])
            csv_lines.append(['LOSS', 'ACC'])
            performance = []
            label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
            current_label = label_map[machine_type]
            # 加载该类别目录下的文件和标签
            test_files, y_true = utils.create_test_file_list(target_dir, current_label)
            # test_files, y_true = utils.create_eval_file_list(target_dir, dir_name='test')
            # print(test_files)
            # print(test_files.shape)
            # test_files = utils.get_filename_list(target_dir)
            y_true = torch.tensor(y_true, dtype=torch.int32)
            # print(y_true)
            labels = y_true.reshape(-1).long().to(self.args.device)
            csv_path = os.path.join(result_dir, f'{machine_type}.csv')
            score_list = []
            y_pred = [0. for _ in test_files]
            l = len(test_files)
            predict = torch.zeros([l, 5], device=self.args.device)
            for file_idx, file_path in enumerate(test_files):
                x_mel, label = self.transform(file_path)
                x_mel = x_mel.unsqueeze(0).float().to(self.args.device)
                label = torch.tensor([label]).long().to(self.args.device)
                with torch.no_grad():
                    predict_ids = net(x_mel)
                    predict[file_idx] = predict_ids
                    probs = F.softmax(predict_ids, dim=1).squeeze().cpu().numpy()
                    result = np.argmax(probs)
                    y_pred[file_idx] = result
                score_list.append([os.path.basename(file_path), y_pred[file_idx]])
            if save:
                utils.save_csv(csv_path, score_list)
            # loss = self.criterion(predict, labels)
            loss = self.criterion(predict, labels, self.net)
            loss = loss.cpu().item()
            # print(loss)
            y_pred_tensor = torch.tensor(y_pred, device=self.args.device)
            same_count = torch.eq(y_pred_tensor, labels).sum().item()
            acc = same_count / l
            # print(acc)
            csv_lines.append([loss, acc])
            performance.append([loss, acc])

            averaged_performance = np.mean(np.array(performance, dtype=float), axis=0)
            mean_loss, mean_acc = averaged_performance[0], averaged_performance[1]
            self.logger.info(f'{machine_type}\t\tloss: {mean_loss:.3f}\tacc: {mean_acc:.3f}')
            csv_lines.append(['Average'] + list(averaged_performance))
            sum_loss += mean_loss
            sum_acc += mean_acc
            num += 1
        avg_loss, avg_acc = sum_loss / num, sum_acc / num
        # print(num)
        csv_lines.append(['Total Average', avg_loss, avg_acc])
        self.logger.info(f'Total average:\t\tloss: {avg_loss:.3f}\tacc: {avg_acc:.3f}')
        result_path = os.path.join(result_dir, 'result.csv')
        if save:
            utils.save_csv(result_path, csv_lines)
        return avg_loss, avg_acc
