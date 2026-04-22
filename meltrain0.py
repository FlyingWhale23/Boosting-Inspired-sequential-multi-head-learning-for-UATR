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
        self.freeze_epoch = 10
        self.criterion = ASDLoss().to(self.args.device)
        self.transform = kwargs['transform']
        self.pretrained = kwargs.get('pretrained', False)

        # 分步训练的配置：每一步的epoch数量
        self.step_epochs = [10, 10, 10, 10, 10, 10]  # 6个步骤
        self.current_step = 0

        # [新增] 用于记录 Loss 曲线的数据结构
        self.loss_history = {
            'global_epoch': [],  # 全局连贯的 epoch 计数
            'step': [],  # 当前处于哪个阶段 (1-6)
            'train_loss': [],
            'valid_loss': []
        }

    def freeze_heads_up_to_step(self, step):
        """
        冻结前面步骤的参数
        修改说明：自动适配 EfficientNetV2_MultiHead 的 ModuleList 结构，同时兼容旧模型
        """
        if hasattr(self.net, 'module'):
            real_net = self.net.module
        else:
            real_net = self.net

        # 先解冻所有参数 (重置状态)
        for param in self.net.parameters():
            param.requires_grad = True

        if hasattr(real_net, 'heads') and isinstance(real_net.heads, nn.ModuleList):
            frozen_indices = []
            for i in range(step):
                # [保留]：只冻结旧的 Head (分类头)，主干不冻结
                if i < len(real_net.heads):
                    for param in real_net.heads[i].parameters():
                        param.requires_grad = False
                frozen_indices.append(i + 1)
            self.logger.info(f'Step {step + 1}: Backbone active. Frozen ONLY heads indices: {frozen_indices}')
        else:
            model_type = 'Xception'
            head_names = []
            if 'resnet' in str(type(real_net)).lower():
                head_names = ['head_maxpool', 'head_layer1', 'head_layer2', 'head_layer3', 'head_layer4', 'fc']
            elif 'densenet' in str(type(real_net)).lower():
                head_names = ['head_stem', 'head_db1', 'head_db2', 'head_db3', 'head_db4', 'head_db4', 'classifier']
            elif 'xception' in str(type(real_net)).lower() or model_type == 'Xception':
                head_names = ['head1', 'head2', 'head3', 'head4', 'head5', 'head6']

            frozen_names = []
            for i in range(step):
                if i < len(head_names):
                    name = head_names[i]
                    if hasattr(real_net, name):
                        head = getattr(real_net, name)
                        for param in head.parameters():
                            param.requires_grad = False
                        frozen_names.append(name)
            self.logger.info(f'Step {step + 1}: Legacy Mode - Frozen heads: {frozen_names}')

    def train(self, train_loader):
        """分步优化训练"""
        model_dir = os.path.join(self.writer.log_dir, 'model')
        os.makedirs(model_dir, exist_ok=True)

        valid_every_epochs = self.args.valid_every_epochs
        early_stop_epochs = self.args.early_stop_epochs
        start_valid_epoch = self.args.start_valid_epoch
        num_steps = len(train_loader)
        self.sum_train_steps = 0

        global_epoch_counter = 0  # [新增] 全局 Epoch 计数器

        # 开始分步训练
        for step in range(6):  # 6个步骤
            self.logger.info(f'\n{"=" * 50}')
            self.logger.info(f'Starting Step {step + 1}/6: Training y1+...+y{step + 1} -> y6')
            self.logger.info(f'Epochs for this step: {self.step_epochs[step]}')
            self.logger.info(f'{"=" * 50}\n')

            # 冻结参数
            self.freeze_heads_up_to_step(step)

            best_metric = 100000000
            no_better_epoch = 0

            for epoch in range(self.step_epochs[step]):
                # train
                sum_loss = 0
                self.net.train()
                train_bar = tqdm(train_loader, total=num_steps, desc=f'Step-{step + 1} Epoch-{epoch}')

                for (x_mels, labels) in train_bar:
                    x_mels = x_mels.float().to(self.args.device)
                    labels = labels.reshape(-1).long().to(self.args.device)

                    y1, y2, y3, y4, y5, y6 = self.net(x_mels)

                    if step == 0:
                        y_pred = y1
                    elif step == 1:
                        y_pred = y1 + y2
                    elif step == 2:
                        y_pred = y1 + y2 + y3
                    elif step == 3:
                        y_pred = y1 + y2 + y3 + y4
                    elif step == 4:
                        y_pred = y1 + y2 + y3 + y4 + y5
                    else:
                        y_pred = y1 + y2 + y3 + y4 + y5 + y6

                    # loss = self.criterion(y_pred, labels)
                    loss = self.criterion(y_pred, labels, self.net)
                    train_bar.set_postfix(loss=f'{loss.item():.5f}', step=f'{step + 1}/6')

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    self.writer.add_scalar(f'step{step + 1}/train_loss', loss.item(), self.sum_train_steps)
                    sum_loss += loss.item()
                    self.sum_train_steps += 1

                current_train_loss = sum_loss / num_steps
                if self.scheduler is not None and epoch >= self.args.start_scheduler_epoch:
                    self.scheduler.step()
                self.logger.info(f'Step-{step + 1} Epoch-{epoch}\tloss:{current_train_loss:.5f}')

                # valid
                current_valid_loss = ""  # [新增] 初始化
                if (epoch - start_valid_epoch) % valid_every_epochs == 0 and epoch >= start_valid_epoch:
                    avg_loss, avg_acc = self.test(save=False, gmm_n=False, step=step)
                    current_valid_loss = avg_loss  # [新增] 记录验证集 loss

                    self.writer.add_scalar(f'step{step + 1}/loss', avg_loss, epoch)
                    self.writer.add_scalar(f'step{step + 1}/acc', avg_acc, epoch)

                    if avg_loss <= best_metric:
                        no_better_epoch = 0
                        best_metric = avg_loss
                        if step == 5:  # 只在最后一步保存 best checkpoint
                            best_model_path = os.path.join(model_dir, f'step{step + 1}_best_checkpoint.pth.tar')
                            utils.save_model_state_dict(best_model_path, epoch=epoch,
                                                        net=self.net.module if self.args.dp else self.net,
                                                        optimizer=None)
                            self.logger.info(f'Step-{step + 1} Best epoch now is: {epoch:4d}')
                    else:
                        no_better_epoch += 1
                        if no_better_epoch > early_stop_epochs > 0:
                            self.logger.info(f'Early stopping at step {step + 1}')
                            break

                # [新增] 将当前 Epoch 的数据记录到字典中
                self.loss_history['global_epoch'].append(global_epoch_counter)
                self.loss_history['step'].append(step + 1)
                self.loss_history['train_loss'].append(current_train_loss)
                self.loss_history['valid_loss'].append(current_valid_loss)
                global_epoch_counter += 1

            if step == 5:
                step_model_path = os.path.join(model_dir, f'step{step + 1}_final_checkpoint.pth.tar')
                utils.save_model_state_dict(step_model_path, epoch=self.step_epochs[step] - 1,
                                            net=self.net.module if self.args.dp else self.net,
                                            optimizer=None)
                self.logger.info(f'Step {step + 1} completed and model saved.')
            else:
                self.logger.info(f'Step {step + 1} completed (model not saved).')

        self.logger.info(f'\n{"=" * 50}')
        self.logger.info(f'All 6 steps completed!')
        self.logger.info(f'{"=" * 50}\n')

        # [新增] 所有的步骤跑完后，导出原版方法的 CSV 文件
        self._export_loss_curves()

    # [新增] 导出 CSV 文件的专属函数
    def _export_loss_curves(self):
        """将记录的 Loss 数据写入 CSV 文件"""
        csv_path = os.path.join(self.writer.log_dir, 'stepwise_freeze_loss_curves.csv')
        try:
            with open(csv_path, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['Global_Epoch', 'Step', 'Train_Loss', 'Valid_Loss'])
                for i in range(len(self.loss_history['global_epoch'])):
                    writer.writerow([
                        self.loss_history['global_epoch'][i],
                        self.loss_history['step'][i],
                        self.loss_history['train_loss'][i],
                        self.loss_history['valid_loss'][i]
                    ])
            self.logger.info(f'Loss curves data successfully saved to: {csv_path}')
        except Exception as e:
            self.logger.error(f'Failed to save loss curves: {e}')

    # Ensure all the outputs from the heads are of the same shape
    def test(self, save=False, gmm_n=False, step=5):
        csv_lines = []
        sum_loss, sum_acc, num = 0, 0, 0
        result_dir = os.path.join(self.args.result_dir, self.args.version)
        if gmm_n:
            result_dir = os.path.join(self.args.result_dir, self.args.version, f'GMM-{gmm_n}')
        os.makedirs(result_dir, exist_ok=True)

        self.net.eval()
        net = self.net.module if self.args.dp else self.net

        print('\n' + '=' * 20)
        for index, (target_dir, train_dir) in enumerate(
                zip(sorted(self.args.valid_dirs), sorted(self.args.train_dirs))):
            machine_type = target_dir.split('/')[-2]
            csv_lines.append([machine_type])
            csv_lines.append(['LOSS', 'ACC'])
            performance = []

            label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
            current_label = label_map[machine_type]
            test_files, y_true = utils.create_test_file_list(target_dir, current_label)

            y_true = torch.tensor(y_true, dtype=torch.int32)
            labels = y_true.reshape(-1).long().to(self.args.device)
            csv_path = os.path.join(result_dir, f'{machine_type}.csv')
            score_list = []

            l = len(test_files)
            # 【修正1】明确划分：y_pred 存最终的整数类别，predict 存未经 softmax 的 logits
            y_pred = torch.zeros(l, dtype=torch.long, device=self.args.device)
            predict = torch.zeros([l, 5], dtype=torch.float32, device=self.args.device)  # 假设有5个类别

            for file_idx, file_path in enumerate(test_files):
                x_mel, label = self.transform(file_path)
                x_mel = x_mel.unsqueeze(0).float().to(self.args.device)

                with torch.no_grad():
                    # 获取每个头的预测输出
                    y1, y2, y3, y4, y5, y6 = net(x_mel)

                    # 将所有头的输出相加得到最终的 Logits (形状应为 [1, 5])
                    combined_logits = y1 + y2 + y3 + y4 + y5 + y6

                    # 去除 batch 维度并存入 predict 矩阵，准备用于后续计算 loss
                    predict[file_idx] = combined_logits.squeeze()

                    # 计算 softmax 概率 (在 dim=1 上进行)
                    probs = F.softmax(combined_logits, dim=1).squeeze().cpu().numpy()

                    # 获取概率最大的索引作为类别预测
                    result = np.argmax(probs)
                    y_pred[file_idx] = result

                # 使用 result.item() 提取为普通的 Python 标量数值
                score_list.append([os.path.basename(file_path), result.item()])

            if save:
                utils.save_csv(csv_path, score_list)

            # 【修正2】计算 Loss 时，必须使用 predict (Logits)，而不是 y_pred (类别索引)
            loss = self.criterion(predict, labels, self.net)
            loss = loss.cpu().item()

            # y_pred 已经是 Tensor，直接用于计算准确率
            same_count = torch.eq(y_pred, labels).sum().item()
            acc = same_count / l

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
        csv_lines.append(['Total Average', avg_loss, avg_acc])
        self.logger.info(f'Total average:\t\tloss: {avg_loss:.3f}\tacc: {avg_acc:.3f}')
        result_path = os.path.join(result_dir, 'result.csv')
        if save:
            utils.save_csv(result_path, csv_lines)

        return avg_loss, avg_acc

    def evaluator(self, save=True, gmm_n=False):
        # evaluator 的逻辑和 test 基本一致，除了只用最后一步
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
            test_files, y_true = utils.create_test_file_list(target_dir, current_label)

            y_true = torch.tensor(y_true, dtype=torch.int32)
            labels = y_true.reshape(-1).long().to(self.args.device)
            csv_path = os.path.join(result_dir, f'{machine_type}.csv')
            score_list = []

            l = len(test_files)
            # 【修改点 1】将 y_pred 初始化为 Tensor，与 test 保持一致
            y_pred = torch.zeros(l, dtype=torch.long, device=self.args.device)
            predict = torch.zeros([l, 5], dtype=torch.float32, device=self.args.device)

            for file_idx, file_path in enumerate(test_files):
                x_mel, label = self.transform(file_path)
                x_mel = x_mel.unsqueeze(0).float().to(self.args.device)

                with torch.no_grad():
                    # 适配 Tuple 返回值
                    y1, y2, y3, y4, y5, y6 = net(x_mel)
                    combined_logits = y1 + y2 + y3 + y4 + y5 + y6

                    # 【修改点 2】加上 squeeze() 移除 batch 维度，记录 Logits
                    predict[file_idx] = combined_logits.squeeze()

                    # 提取概率并获取最大值索引作为分类结果
                    probs = F.softmax(combined_logits, dim=1).squeeze().cpu().numpy()
                    result = np.argmax(probs)
                    y_pred[file_idx] = result

                # 使用 .item() 获取原生 Python 数值存入 csv
                score_list.append([os.path.basename(file_path), result.item()])

            if save:
                utils.save_csv(csv_path, score_list)

            # 【修改点 3】计算 loss 必须传入 predict (Logits)，而不是类别索引 y_pred
            loss = self.criterion(predict, labels, self.net)
            loss = loss.cpu().item()

            # 【修改点 4】y_pred 已经是 Tensor，无需再次转换，直接比对计算准确率
            same_count = torch.eq(y_pred, labels).sum().item()
            acc = same_count / l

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
        csv_lines.append(['Total Average', avg_loss, avg_acc])
        self.logger.info(f'Total average:\t\tloss: {avg_loss:.3f}\tacc: {avg_acc:.3f}')
        result_path = os.path.join(result_dir, 'result.csv')
        if save:
            utils.save_csv(result_path, csv_lines)

        return avg_loss, avg_acc