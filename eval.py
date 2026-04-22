import os
import time
import yaml
import argparse
import itertools

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from sklearn.metrics import precision_recall_fscore_support

from loss import ASDLoss
from dataset import ASDDataset
from resnet18_net1 import ResNet18, ResBlock

import utils


def plot_confusion_matrix(cm, classes, normalize=False,
                          title='Confusion Matrix', cmap=plt.cm.Blues):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')


def classification_report_pytorch(y_true, y_pred, class_names, save_path="classification_report.txt"):
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None
    )

    # 打印并保存分类报告
    report = '{:10s} {:10s} {:10s} {:10s}\n'.format(
        'Class', 'Precision', 'Recall', 'F1 Score'
    )
    report += '-' * 40 + '\n'

    for i, class_name in enumerate(class_names):
        report += f'{class_name:10s} {precision[i]:10.5f} '
        report += f'{recall[i]:10.5f} {f1_score[i]:10.5f}\n'

    avg_precision = torch.mean(torch.tensor(precision))
    avg_recall = torch.mean(torch.tensor(recall))
    avg_f1 = torch.mean(torch.tensor(f1_score))
    report += '-' * 40 + '\n'
    report += f'{"Average":10s} {avg_precision:10.5f} '
    report += f'{avg_recall:10.5f} {avg_f1:10.5f}\n'

    # 打印到控制台
    print(report)

    # 保存到文件
    with open(save_path, 'w') as f:
        f.write(report)



# ---------- 主评估脚本 ----------

def main():
    # 1. 读 config.yaml
    config_path = './config1.yaml'
    with open(config_path, 'r') as f:
        param = yaml.safe_load(f)

    parser = argparse.ArgumentParser(description='AdaBoost-ResNet Evaluator')

    # 这里按你原来脚本的字段来
    parser.add_argument('--m', default=param['m'], type=str)
    parser.add_argument('--s', default=param['s'], type=int)
    parser.add_argument('--sub_center', default=param['sub_center'], type=int)
    parser.add_argument('--use_arcface', default=param['use_arcface'], type=str)
    parser.add_argument('--train_dirs', default=param['train_dirs'], type=str)
    parser.add_argument('--test_dirs', default=param['test_dirs'], type=str)
    parser.add_argument('--valid_dirs', default=param['valid_dirs'], type=str)
    parser.add_argument('--device_ids', default=param['device_ids'], type=int)
    parser.add_argument('--sr', default=param['sr'], type=int)
    parser.add_argument('--secs', default=param['secs'], type=int)
    parser.add_argument('--power', default=param['power'], type=int)
    parser.add_argument('--n_fft', default=param['n_fft'], type=int)
    parser.add_argument('--n_mels', default=param['n_mels'], type=int)
    parser.add_argument('--win_length', default=param['win_length'], type=int)
    parser.add_argument('--hop_length', default=param['hop_length'], type=int)

    args = parser.parse_args()

    # 2. 基本设置
    device_ids = args.device_ids
    args.device = torch.device(f'cuda:{device_ids[0]}' if torch.cuda.is_available() else 'cpu')

    # 类别信息
    label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
    class_names = ['A', 'B', 'C', 'D', 'E']
    num_classes = len(class_names)
    num_heads = 6

    # 3. 构建网络并加载权重
    net = ResNet18(ResBlock, num_classes=num_classes).to(args.device)
    # net = MobileNetV3(num_classes=num_classes).to(args.device)
    # net = Xception(num_classes=num_classes, in_channels=1).to(args.device)
    # net = DenseNet121_MO(num_classes=num_classes, in_channels=1).to(args.device)
    # net = ResNet18(ResBlock, num_classes=num_classes).to(args.device)
    # net = efficientnetv2_s_multihead(num_classes=5, in_channels=1).to(args.device)
    # net = shufflenet_v2_x2_0_multihead(num_classes=5).to(args.device)
    # net = MobileNetV3(num_classes=5).to(args.device)

    # 你保存的模型路径
    checkpoint_path = './runs/SMHL_SEED48/model/step6_best_checkpoint.pth.tar'
    # checkpoint_path = './runs/MO_efficientnet(Sensitive4096_1024)-seed_47/model/step6_best_checkpoint.pth.tar'
    checkpoint = torch.load(checkpoint_path, map_location=args.device)
    net.load_state_dict(checkpoint['model'])
    net.eval()
    # alphas = [1.0] * num_heads
    # 读取 AdaBoost 的 alphas，如果有的话
    # ---------- 读取 AdaBoost 的 alphas ----------
    ckpt_dir = os.path.dirname(checkpoint_path)
    alpha_path = os.path.join(ckpt_dir, "adaboost_alphas.npy")

    if os.path.exists(alpha_path):
        alphas = np.load(alpha_path).astype(float).tolist()
        print("[INFO] Load alphas from", alpha_path, ":", alphas)
    elif 'alphas' in checkpoint:
        alphas = checkpoint['alphas']
        # 如果存的时候是 numpy，也转一下
        if isinstance(alphas, np.ndarray):
            alphas = alphas.astype(float).tolist()
        print("[INFO] Load alphas from checkpoint['alphas']:", alphas)
    else:
        # 实在没有，退化为均匀权重
        alphas = [1.0] * num_heads
        print("[WARN] 未找到 AdaBoost alphas，使用均匀权重:", alphas)

    assert len(alphas) == num_heads, f"alphas 长度 {len(alphas)} 与 num_heads={num_heads} 不一致"

    # 4. 一些统计量
    result_dir = './evaluator/SMHL/48'
    # result_dir = './evaluator/MO_efficientnet(Sensitive4096_1024)/47'
    os.makedirs(result_dir, exist_ok=True)

    csv_lines = []
    all_preds = []
    all_labels = []
    sum_loss, sum_acc, num_types = 0.0, 0.0, 0

    criterion = ASDLoss().to(args.device)

    # 把 train_dirs / test_dirs 处理成 list
    if isinstance(args.train_dirs, str):
        train_dirs = args.train_dirs.split(',')
    else:
        train_dirs = args.train_dirs

    if isinstance(args.test_dirs, str):
        test_dirs = args.test_dirs.split(',')
    else:
        test_dirs = args.test_dirs

    # 这一句和你原来一样，给 ASDDataset 用
    args.meta2label, args.label2meta = utils.metadata_to_label(test_dirs)

    print('\n' + '=' * 20)

    # 5. 遍历每个 machine_type 目录
    for target_dir, train_dir in zip(sorted(test_dirs), sorted(train_dirs)):
        machine_type = target_dir.split('/')[-2]
        print(f"[INFO] Eval machine_type = {machine_type}")

        csv_lines.append([machine_type])
        csv_lines.append(['LOSS', 'ACC'])
        performance = []

        current_label = label_map[machine_type]

        # 为该类型构造测试文件列表和标签
        test_files, y_true = utils.create_test_file_list(target_dir, current_label)
        y_true = torch.tensor(y_true, dtype=torch.int32)
        labels = y_true.reshape(-1).long().to(args.device)

        csv_path = os.path.join(result_dir, f'{machine_type}.csv')
        score_list = []

        l = len(test_files)
        y_pred = [0.0 for _ in range(l)]
        predict_logits = torch.zeros([l, num_classes], device=args.device)

        test_dataset = ASDDataset(args, target_dir, load_in_memory=False)

        # ---------- 对该类型的所有文件做推理 ----------
        for file_idx, file_path in enumerate(test_files):
            x_mel, label = test_dataset.transform(file_path)
            x_mel = x_mel.unsqueeze(0).float().to(args.device)
            label = torch.tensor([label]).long().to(args.device)

            with torch.no_grad():
                # 多 head 输出：(y1,...,y6)
                ys = net(x_mel)
                if isinstance(ys, (list, tuple)):
                    ys = list(ys)
                else:
                    raise RuntimeError("net(x) 必须返回 6 个 head (tuple/list)")

                # AdaBoost 集成：F(x) = sum_m alpha_m * y_m(x)
                logits = 0.0
                for m in range(num_heads):
                    logits = logits + float(alphas[m]) * ys[m]

                predict_logits[file_idx] = logits

                probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
                result = int(np.argmax(probs))
                y_pred[file_idx] = result

                all_preds.append(result)
                all_labels.append(label.item())

            score_list.append([os.path.basename(file_path), y_pred[file_idx]])

        # 保存该类型的单文件预测结果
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

        print(f"{machine_type}\t loss: {mean_loss:.3f}\t acc: {mean_acc:.3f}")

        sum_loss += mean_loss
        sum_acc += mean_acc
        num_types += 1

    # 6. 总平均
    avg_loss, avg_acc = sum_loss / num_types, sum_acc / num_types
    csv_lines.append(['Total Average', avg_loss, avg_acc])
    result_path = os.path.join(result_dir, 'result.csv')
    utils.save_csv(result_path, csv_lines)

    print('=' * 20)
    print("Num machine types:", num_types)
    print("Avg loss:", avg_loss)
    print("Avg acc :", avg_acc)


    all_preds_tensor = torch.tensor(all_preds, device=args.device)
    all_labels_tensor = torch.tensor(all_labels, device=args.device)
    total_samples = len(all_labels)
    global_acc = torch.eq(all_preds_tensor, all_labels_tensor).sum().item() / total_samples if total_samples > 0 else 0

    print(f"\n[RESULT] Total Samples: {total_samples}")
    print(f"[RESULT] Macro Avg Loss: {avg_loss:.4f}")
    print(f"[RESULT] Macro Avg Acc:  {avg_acc:.4f}")
    print(f"[RESULT] Global Acc:     {global_acc:.4f}")


    # 7. 全部样本的混淆矩阵 & 分类报告
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 8))
    # plot_confusion_matrix(cm, classes=class_names, title='Confusion Matrix')
    plot_confusion_matrix(cm, classes=class_names, normalize=True, title='Normalized Confusion Matrix')
    plt.savefig(os.path.join(result_dir, 'confusion_matrix.png'))
    plt.show()

    all_preds_tensor = torch.tensor(all_preds, device=args.device)
    all_labels_tensor = torch.tensor(all_labels, device=args.device)
    same_count_all = torch.eq(all_preds_tensor, all_labels_tensor).sum().item()
    avg_acc = same_count_all / 767
    csv_lines.append(['Total Average', avg_loss, avg_acc])
    result_path = os.path.join(result_dir, 'result.csv')
    utils.save_csv(result_path, csv_lines)
    print(avg_loss)
    print(avg_acc)
    # 保存总的准确率到一个文件中
    accuracy_file_path = os.path.join(result_dir, 'accuracy.txt')

    with open(accuracy_file_path, 'w') as f:
        f.write(f"Total Average Accuracy: {avg_acc:.6f}\n")

    print(f"Average accuracy saved to {accuracy_file_path}")

    classification_report_pytorch(all_labels, all_preds, class_names, save_path=os.path.join(result_dir, "classification_report.txt"))


if __name__ == '__main__':
    main()
