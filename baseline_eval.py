# import os
# import torch
# import numpy as np
# import utils
# from loss import ASDLoss
#
# import yaml
# import argparse
# from dataset import ASDDataset
# import itertools
# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix
# from sklearn.metrics import precision_recall_fscore_support
# import torch.nn.functional as F
# from resnet18_net import ResNet18, ResBlock
#
# def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion Matrix', cmap=plt.cm.Blues):
#     if normalize:
#         cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
#
#     plt.imshow(cm, interpolation='nearest', cmap=cmap)
#     plt.title(title)
#     plt.colorbar()
#     tick_marks = np.arange(len(classes))
#     plt.xticks(tick_marks, classes, rotation=45)
#     plt.yticks(tick_marks, classes)
#
#     fmt = '.2f' if normalize else 'd'
#     thresh = cm.max() / 2.
#     for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
#         plt.text(j, i, format(cm[i, j], fmt),
#                  horizontalalignment="center",
#                  color="white" if cm[i, j] > thresh else "black")
#
#     plt.tight_layout()
#     plt.ylabel('True label')
#     plt.xlabel('Predicted label')
#
#
# def classification_report_pytorch(y_true, y_pred, class_names):
#     precision, recall, f1_score, _ = precision_recall_fscore_support(y_true, y_pred, average=None)
#
#     # 打印标题
#     print('{:10s} {:10s} {:10s} {:10s}'.format('Class', 'Precision', 'Recall', 'F1 Score'))
#     print('-' * 40)
#
#     # 打印每个类别的指标
#     for i, class_name in enumerate(class_names):
#         print(f'{class_name:10s} {precision[i]:10.5f} {recall[i]:10.5f} {f1_score[i]:10.5f}')
#
#     # 计算并打印平均值
#     avg_precision = torch.mean(torch.tensor(precision))
#     avg_recall = torch.mean(torch.tensor(recall))
#     avg_f1 = torch.mean(torch.tensor(f1_score))
#     print('-' * 40)
#     print(f'{"Average":10s} {avg_precision:10.5f} {avg_recall:10.5f} {avg_f1:10.5f}')
#
#
# config_path = './config1.yaml'
# with open(config_path) as f:
#     param = yaml.safe_load(f)
# parser = argparse.ArgumentParser(description='STgram_MFN')
# parser.add_argument('--m', default=param['m'], type=str, help='m')
# parser.add_argument('--s', default=param['s'], type=int, help='s')
# parser.add_argument('--sub_center', default=param['sub_center'], type=int, help='sub_center')
# parser.add_argument('--use_arcface', default=param['use_arcface'], type=str, help='use_arcface')
# parser.add_argument('--train_dirs', default=param['train_dirs'], type=str, help='train dirs')
# parser.add_argument('--test_dirs', default=param['test_dirs'], type=str, help='test_dirs')
# parser.add_argument('--device_ids', default=param['device_ids'], type=int, help='device_ids')
# parser.add_argument('--sr', default=param['sr'], type=int, help='sample rate of wav files')
# parser.add_argument('--secs', default=param['secs'], type=int, help='secs')
# parser.add_argument('--power', default=param['power'], type=int, help='power')
# parser.add_argument('--n_fft', default=param['n_fft'], type=int, help='n_fft')
# parser.add_argument('--n_mels', default=param['n_mels'], type=int, help='n_mels')
# parser.add_argument('--win_length', default=param['win_length'], type=int, help='win_length')
# parser.add_argument('--hop_length', default=param['hop_length'], type=int, help='hop_length')
# args = parser.parse_args()
# # 1. 定义网络结构
#
# device_ids = args.device_ids
# args.device = torch.device(f'cuda:{device_ids[0]}')
# # 确保这与您保存模型时的结构完全一致
# # net = MobileNetV3(num_classes=5)
# net = ResNet18(ResBlock, num_classes=5)
# # net = Xception(num_classes=5, in_channels=1)
# net = net.to(args.device)
#
# # 2. 加载模型
# file_path = './runs/baseline(resnet18)48-seed_48/model/best_checkpoint.pth.tar'  # 这是您保存模型的路径
# checkpoint = torch.load(file_path, map_location=args.device)
# # print(checkpoint)
# net.load_state_dict(checkpoint['model'])
#
# # 3. 设置为评估模式
# net.eval()
# print('\n' + '=' * 20)
# # time_str = time.strftime('%Y-%m-%d-%H', time.localtime(time.time()))
# # args.version = f'STgram-MFN(m={args.m},s={args.s})'
# # args.version = f'{time_str}-{args.version}'
# # log_dir = f'runs/{args.version}'
# csv_lines = []
# all_preds = []
# all_labels = []
# sum_loss, sum_acc, num = 0, 0, 0
# result_dir = './evaluator/baseline(resnet18)/48'
# os.makedirs(result_dir, exist_ok=True)
# # logger = utils.get_logger(filename=os.path.join(log_dir, 'running.log'))
# # logger = args.logger
# args.meta2label, args.label2meta = utils.metadata_to_label(args.test_dirs)
# criterion = ASDLoss().to(args.device)
# for index, (target_dir, train_dir) in enumerate(zip(sorted(args.test_dirs), sorted(args.train_dirs))):
#     machine_type = target_dir.split('/')[-2]
#     csv_lines.append([machine_type])
#     csv_lines.append(['LOSS', 'ACC'])
#     performance = []
#     label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
#     current_label = label_map[machine_type]
#     # 加载该类别目录下的文件和标签
#     test_files, y_true = utils.create_test_file_list(target_dir, current_label)
#     # test_files, y_true = utils.create_eval_file_list(target_dir, dir_name='test')
#     y_true = torch.tensor(y_true, dtype=torch.int32)
#     labels = y_true.reshape(-1).long().to(args.device)
#     csv_path = os.path.join(result_dir, f'{machine_type}.csv')
#     score_list = []
#     y_pred = [0. for _ in test_files]
#     l = len(test_files)
#     print(l)
#     predict = torch.zeros([l, 5], device=args.device)
#     test_dataset = ASDDataset(args, target_dir, load_in_memory=False)
#     for file_idx, file_path in enumerate(test_files):
#         x_mel, label = test_dataset.transform(file_path)
#         x_mel = x_mel.unsqueeze(0).float().to(args.device)
#         label = torch.tensor([label]).long().to(args.device)
#         with torch.no_grad():
#             predict_ids = net(x_mel)
#             predict[file_idx] = predict_ids
#             probs = F.softmax(predict_ids, dim=1).squeeze().cpu().numpy()
#             result = np.argmax(probs)
#             y_pred[file_idx] = result
#             all_preds.append(result)  # 收集预测值
#             all_labels.append(label.item())
#         score_list.append([os.path.basename(file_path), y_pred[file_idx]])
#         utils.save_csv(csv_path, score_list)
#
#     cm = confusion_matrix(all_labels, all_preds)
#     # 类别名称 - 根据您的数据集进行调整
#     class_names = ['A', 'B', 'C', 'D', 'E']
#     # 显示混淆矩阵
#     plt.figure(figsize=(10, 10))
#     plot_confusion_matrix(cm, classes=class_names, title='Confusion Matrix')
#     plt.show()
#     # loss = criterion(predict, labels)
#     loss = criterion(predict, labels, net).cpu().item()
#     # loss = loss.cpu().item()
#             # print(loss)
#     y_pred_tensor = torch.tensor(y_pred, device=args.device)
#     same_count = torch.eq(y_pred_tensor, labels).sum().item()
#     acc = same_count / l
#             # print(acc)
#     csv_lines.append([loss, acc])
#     performance.append([loss, acc])
#
#     averaged_performance = np.mean(np.array(performance, dtype=float), axis=0)
#     mean_loss, mean_acc = averaged_performance[0], averaged_performance[1]
#     # logger.info(f'{machine_type}\t\tloss: {mean_loss:.3f}\tacc: {mean_acc:.3f}')
#     csv_lines.append(['Average'] + list(averaged_performance))
#     sum_loss += mean_loss
#     sum_acc += mean_acc
#     num += 1
#
#
# avg_loss, avg_acc = sum_loss / num, sum_acc / num
# # print(num)
# # print(avg_loss)
# # print(avg_acc)
# all_preds_tensor = torch.tensor(all_preds, device=args.device)
# all_labels_tensor = torch.tensor(all_labels, device=args.device)
# same_count_all = torch.eq(all_preds_tensor, all_labels_tensor).sum().item()
# avg_acc = same_count_all / 767
# csv_lines.append(['Total Average', avg_loss, avg_acc])
# result_path = os.path.join(result_dir, 'result.csv')
# utils.save_csv(result_path, csv_lines)
# print(avg_loss)
# print(avg_acc)
#
# classification_report_pytorch(all_labels, all_preds, class_names)

import os
import torch
import numpy as np
import torch.nn.functional as F
import utils
from loss import ASDLoss
import yaml
import argparse
from dataset import ASDDataset
import itertools
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support
from resnet18_net import ResNet18, ResBlock

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion Matrix', cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')


def classification_report_pytorch(y_true, y_pred, class_names, save_path="classification_report.txt"):
    precision, recall, f1_score, _ = precision_recall_fscore_support(y_true, y_pred, average=None)

    # 打印标题
    report = '{:10s} {:10s} {:10s} {:10s}\n'.format('Class', 'Precision', 'Recall', 'F1 Score')
    report += '-' * 40 + '\n'

    # 打印每个类别的指标
    for i, class_name in enumerate(class_names):
        report += f'{class_name:10s} {precision[i]:10.5f} {recall[i]:10.5f} {f1_score[i]:10.5f}\n'

    # 计算并打印平均值
    avg_precision = torch.mean(torch.tensor(precision))
    avg_recall = torch.mean(torch.tensor(recall))
    avg_f1 = torch.mean(torch.tensor(f1_score))
    report += '-' * 40 + '\n'
    report += f'{"Average":10s} {avg_precision:10.5f} {avg_recall:10.5f} {avg_f1:10.5f}\n'

    # 打印到控制台
    print(report)

    # 保存到文件
    with open(save_path, 'w') as f:
        f.write(report)

    return report  # 返回报告内容


def main():
    # 1. 读 config.yaml
    config_path = './config1.yaml'
    with open(config_path, 'r') as f:
        param = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description='STgram_MFN')
    parser.add_argument('--m', default=param['m'], type=str, help='m')
    parser.add_argument('--s', default=param['s'], type=int, help='s')
    parser.add_argument('--sub_center', default=param['sub_center'], type=int, help='sub_center')
    parser.add_argument('--use_arcface', default=param['use_arcface'], type=str, help='use_arcface')
    parser.add_argument('--train_dirs', default=param['train_dirs'], type=str, help='train dirs')
    parser.add_argument('--test_dirs', default=param['test_dirs'], type=str, help='test_dirs')
    parser.add_argument('--device_ids', default=param['device_ids'], type=int, help='device_ids')
    parser.add_argument('--sr', default=param['sr'], type=int, help='sample rate of wav files')
    parser.add_argument('--secs', default=param['secs'], type=int, help='secs')
    parser.add_argument('--power', default=param['power'], type=int, help='power')
    parser.add_argument('--n_fft', default=param['n_fft'], type=int, help='n_fft')
    parser.add_argument('--n_mels', default=param['n_mels'], type=int, help='n_mels')
    parser.add_argument('--win_length', default=param['win_length'], type=int, help='win_length')
    parser.add_argument('--hop_length', default=param['hop_length'], type=int, help='hop_length')
    args = parser.parse_args()

    # 2. 基本设置
    device_ids = args.device_ids
    args.device = torch.device(f'cuda:{device_ids[0]}') if torch.cuda.is_available() else torch.device('cpu')

    # 类别信息
    label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
    class_names = ['A', 'B', 'C', 'D', 'E']
    num_classes = len(class_names)

    # 3. 构建网络并加载权重
    net = ResNet18(ResBlock, num_classes=num_classes).to(args.device)
    # net = MobileNetV3(num_classes=num_classes).to(args.device)
    # net = Xception(num_classes=num_classes, in_channels=1).to(args.device)
    checkpoint_path = './runs/baseline(resnet18)-seed_48/model/best_checkpoint.pth.tar'
    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    net.load_state_dict(checkpoint['model'])
    net.eval()

    # 4. 设置评估目录
    result_dir = './evaluator/baseline(resnet18)/48'
    os.makedirs(result_dir, exist_ok=True)

    # 5. 初始化变量
    csv_lines = []
    all_preds = []
    all_labels = []
    sum_loss, sum_acc, num = 0, 0, 0
    criterion = ASDLoss().to(args.device)

    # 6. 加载数据集并进行推理
    args.meta2label, args.label2meta = utils.metadata_to_label(args.test_dirs)

    for target_dir, train_dir in zip(sorted(args.test_dirs), sorted(args.train_dirs)):
        machine_type = target_dir.split('/')[-2]
        print(f"[INFO] Eval machine_type = {machine_type}")
        csv_lines.append([machine_type])
        csv_lines.append(['LOSS', 'ACC'])
        performance = []

        current_label = label_map[machine_type]
        test_files, y_true = utils.create_test_file_list(target_dir, current_label)
        y_true = torch.tensor(y_true, dtype=torch.int32)
        labels = y_true.reshape(-1).long().to(args.device)

        csv_path = os.path.join(result_dir, f'{machine_type}.csv')
        score_list = []
        l = len(test_files)
        # 初始化 predict 为一个张量来存储所有预测结果
        # 假设每个预测输出的类别数量为 `num_classes`，你需要在此初始化一个适当的形状
        predict = torch.zeros([l, num_classes], device=args.device)
        y_pred = [0. for _ in test_files]
        predict_logits = torch.zeros([l, num_classes], device=args.device)

        test_dataset = ASDDataset(args, target_dir, load_in_memory=False)

        for file_idx, file_path in enumerate(test_files):
            x_mel, label = test_dataset.transform(file_path)
            x_mel = x_mel.unsqueeze(0).float().to(args.device)
            label = torch.tensor([label]).long().to(args.device)

            with torch.no_grad():
                # 仅单个输出头 (单一预测)
                predict_ids = net(x_mel)
                predict[file_idx] = predict_ids
                probs = F.softmax(predict_ids, dim=1).squeeze().cpu().numpy()
                result = int(np.argmax(probs))
                y_pred[file_idx] = result

                all_preds.append(result)
                all_labels.append(label.item())

            score_list.append([os.path.basename(file_path), y_pred[file_idx]])

        utils.save_csv(csv_path, score_list)

        # 计算该类型的 loss / acc
        # loss = criterion(predict_logits, labels).cpu().item()
        loss = criterion(predict_logits, labels, net).cpu().item()
        y_pred_tensor = torch.tensor(y_pred, device=args.device)
        same_count = torch.eq(y_pred_tensor, labels).sum().item()
        acc = same_count / l

        csv_lines.append([loss, acc])
        performance.append([loss, acc])

        averaged_performance = np.mean(np.array(performance, dtype=float), axis=0)
        mean_loss, mean_acc = averaged_performance[0], averaged_performance[1]
        csv_lines.append(['Average'] + list(averaged_performance))

        sum_loss += mean_loss
        sum_acc += mean_acc
        num += 1

    avg_loss, avg_acc = sum_loss / num, sum_acc / num
    all_preds_tensor = torch.tensor(all_preds, device=args.device)
    all_labels_tensor = torch.tensor(all_labels, device=args.device)
    same_count_all = torch.eq(all_preds_tensor, all_labels_tensor).sum().item()
    avg_acc = same_count_all / 767 # 总样本数
    csv_lines.append(['Total Average', avg_loss, avg_acc])
    result_path = os.path.join(result_dir, 'result.csv')
    utils.save_csv(result_path, csv_lines)

    print(f"Avg loss: {avg_loss}")
    print(f"Avg acc: {avg_acc}")

    # 绘制混淆矩阵和分类报告
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 10))
    plot_confusion_matrix(cm, classes=class_names, title='Confusion Matrix')
    plt.show()

    classification_report_path = os.path.join(result_dir, "classification_report.txt")
    classification_report = classification_report_pytorch(all_labels, all_preds, class_names,
                                                          save_path=classification_report_path)

    # 将报告保存到 avg_acc
    avg_acc = f"{avg_acc} \n{classification_report}"
    csv_lines.append(['Total Average', avg_loss, avg_acc])



if __name__ == '__main__':
    main()
