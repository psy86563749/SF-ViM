import os
import sys

# 设置项目根目录，确保可以导入 imageLoader 和 models
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import random
import math
from datetime import datetime

# 导入自定义模块
from imageLoader import datasetloader, get_full_dataset
from models import networkbase, spatialbase

# 导入绘图库，并设置非交互式后端
import matplotlib

matplotlib.use('Agg')  # 确保在无图形界面的服务器上也能保存图片
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import pickle
from visualization import FeatureAttentionVisualizer

from sklearn.model_selection import KFold
from imageLoader import datasetloader, get_full_dataset
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt



def parse_args():
    parser = argparse.ArgumentParser(description='双分支网络融合模型训练')

    # 数据集参数
    parser.add_argument('--dataset', type=str, default='gtos-mobile', choices=['dtd', 'kth', 'fmd', 'gtos-mobile', 'sem', 'minc-2500'],
                        help='使用的数据集')
    parser.add_argument('--data_dir', type=str, default='./datasets',
                        help='数据集根目录路径')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='训练的批大小')
    parser.add_argument('--test_batch_size', type=int, default=8,
                        help='测试的批大小')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载器的工作进程数')

    parser.add_argument('--input_size', type=int, default=256,
                        help='输入图像尺寸，如果为None则根据backbone自动设置')

    # 交叉验证参数（仅用于FMD）
    parser.add_argument('--k_folds', type=int, default=10,
                        help='K折交叉验证的折数')
    parser.add_argument('--iterations', type=int, default=1,
                        help='重复实验次数')

    # KTH数据集参数
    parser.add_argument('--fold', default=1, type=int,
                        help='KTH数据集的折数（1-4）')

    # 模型参数
    parser.add_argument('--backbone', type=str, default='vim_small',
                        choices=['resnet18', 'resnet50', 'mobilenetv2', 'vim_tiny', 'vim_small', 'vim_base', 'deit3_small', 'deit3_small_384','mobilevit_xs'],
                        help='骨干网络架构')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='使用预训练的骨干网络')
    parser.add_argument('--mobilevit_pretrained', type=str, default='./checkpoints/checkpoint_ema_best.pt',
                        help='MobileViT预训练权重路径')
    # 训练参数
    parser.add_argument('--epochs', type=int, default=300,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.0005,
                        help='初始学习率')
    parser.add_argument('--momentum', type=float, default=0.5,
                        help='SGD动量')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout概率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='权重衰减')
    parser.add_argument('--accumulation_steps', type=int, default=8,
                        help='梯度累积步数')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='学习率预热的轮数')
    parser.add_argument('--eta_min', type=float, default=1e-6,
                        help='余弦退火的最小学习率')

    # 损失函数权重
    parser.add_argument('--a', default=0.4, type=float,
                        help='主分支损失权重')
    parser.add_argument('--b', default=0.2, type=float,
                        help='空间分支损失权重')
    parser.add_argument('--c', default=0.4, type=float,
                        help='频率分支损失权重')

    # 数据增强参数
    parser.add_argument('--mixup', action='store_true', default=False,
                        help='启用mixup数据增强')
    parser.add_argument('--alpha', default=0.8, type=float,
                        help='mixup插值强度 (均匀=1., ERM=0.)')
    parser.add_argument('--labelsmoothing', action='store_true', default=False,
                        help='启用标签平滑')
    parser.add_argument('--smooth', default=0.2, type=float,
                        help='标签平滑因子')

    # 设备与随机种子
    parser.add_argument('--device', type=str, default='cuda',
                        help='使用的设备 (cuda 或 cpu)')
    parser.add_argument('--seed', action='store_true', default=True,
                        help='固定随机种子')
    parser.add_argument('--seed_val', type=int, default=42,
                        help='随机种子值')

    # 日志与保存
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='保存检查点的目录')
    parser.add_argument('--log_dir', type=str, default='./logs',
                        help='保存训练日志的目录')
    parser.add_argument('--log_interval', type=int, default=1,
                        help='打印日志的间隔批次数')
    parser.add_argument('--saveweight', action='store_true', default=True,
                        help='是否保存模型权重')

    # 早停参数
    parser.add_argument('--early_stop', action='store_true', default=True,
                        help='启用早停机制')
    parser.add_argument('--early_stop_patience', type=int, default=15,
                        help='早停耐心值（没有改善的epoch数）')
    parser.add_argument('--early_stop_delta', type=float, default=0.001,
                        help='视为改善的最小精度提升')

    parser.add_argument('--vim_pretrained', type=str, default='./checkpoints/vim_s_midclstok_80p5acc.pth',
                        help='ViM预训练权重路径')
    parser.add_argument('--cross_attn_mode', type=str, default='both',
                        choices=['both', 's2f', 'f2s','none'],
                        help='交叉注意力消融模式: both(完整双向), s2f(只有S2F路径), f2s(只有F2S路径)')
    parser.add_argument('--mode',type=str,default='full',
                        choices=['full','vim_only','spatial_only','frequency_only','full_no_crossattn','dual_spatial','dual_frequency'])
    parser.add_argument('--phase_mode', type=str, default='direct',
                        choices=['direct', 'circular'],
                        help='相位表示: direct为原始主值相位，circular为(cos P, sin P)周期表示')

    parser.add_argument('--generate_tsne', action='store_true', default=False,
                        help='是否生成t-SNE可视化图')
    parser.add_argument('--tsne_samples', type=int, default=1000,
                        help='用于t-SNE可视化的样本数量')

    return parser.parse_args()


class AverageMeter(object):
    """计算并存储平均值和当前值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def setup_seed(seed):
    """设置随机种子以确保可重复性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_class_names(dataset, num_classes):
    """根据数据集获取类别名称"""
    if dataset.lower() == 'dtd':
        # DTD数据集的47个纹理类别
        class_names = [
                          'banded', 'blotchy', 'braided', 'bubbly', 'bumpy', 'chequered', 'cobwebbed',
                          'cracked', 'crosshatched', 'crystalline', 'dotted', 'fibrous', 'flecked',
                          'freckled', 'frilly', 'gauzy', 'grid', 'grooved', 'honeycombed', 'interlaced',
                          'knitted', 'lacelike', 'lined', 'marbled', 'matted', 'meshed', 'paisley',
                          'perforated', 'pitted', 'pleated', 'polka-dotted', 'porous', 'potholed',
                          'scaly', 'smeared', 'spiralled', 'sprinkled', 'stained', 'stratified',
                          'striped', 'studded', 'swirly', 'veined', 'waffled', 'woven', 'wrinkled', 'zigzagged'
                      ][:num_classes]
    elif dataset.lower() == 'kth':
        # KTH-TIPS数据集的10个类别
        class_names = [
                          'aluminium_foil', 'brown_bread', 'corduroy','cork', 'cotton', 'cracker','lettuce_leaf',
                          'linen', 'white_bread', 'wood', 'wool'
                      ][:num_classes]
    elif dataset.lower() == 'fmd':
        # FMD数据集的10个类别
        class_names = [
                          'fabric', 'foliage', 'glass', 'leather', 'metal',
                          'paper', 'plastic', 'stone', 'water', 'wood'
                      ][:num_classes]
    elif dataset.lower() == 'gtos-mobile':
        # GTOS-Mobile数据集的40个类别
        class_names = [f"Class_{i + 1}" for i in range(num_classes)]
    elif dataset.lower() == 'sem':
        # SEM数据集
        class_names = [f"Class_{i + 1}" for i in range(num_classes)]
    else:
        # 默认类别名称
        class_names = [f"Class_{i + 1}" for i in range(num_classes)]

    # 确保类别名称数量正确
    if len(class_names) != num_classes:
        class_names = [f"Class_{i + 1}" for i in range(num_classes)]

    return class_names


def plot_confusion_matrix(y_true, y_pred, class_names, save_path, dataset_name, title=None):
    """绘制混淆矩阵"""
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 修改类别名称，从1开始显示
    if dataset_name.lower() == 'kth':
        class_names_display = class_names
        # 为KTH数据集调整图像大小和X轴标签旋转,以防重叠
        figsize = (14, 12)  # 增加图像大小
        x_rotation = 45
        x_ha = 'right'  # 水平对齐方式
        tick_fontsize = 14  # KTH数据集使用较大字体
    else:
        # 其他数据集保持原来的数字标签
        class_names_display = [f"{i + 1}" for i in range(len(class_names))]
        figsize = (12, 10)
        x_rotation = 0
        x_ha = 'center'
        tick_fontsize = 12

    # 设置图像大小
    plt.figure(figsize=figsize)

    # 绘制热力图
    ax = sns.heatmap(
        cm,
        annot=False,  # 不显示数字
        fmt='d',
        cmap='PuBu',  # 使用紫色-蓝色渐变
        xticklabels=class_names_display,
        yticklabels=class_names_display,
        cbar_kws={'label': 'Samples'},
        square=True
    )

    # 确保不显示任何文本注释
    for text in ax.texts:
        text.set_visible(False)

    # 设置colorbar标签和刻度的字体
    cbar = ax.collections[0].colorbar
    cbar.set_label('Samples', fontsize=14, fontweight='bold')
    cbar.ax.tick_params(labelsize=12)
    # 设置colorbar刻度标签加粗
    for label in cbar.ax.get_yticklabels():
        label.set_fontweight('bold')

    # 设置标签，不设置标题
    plt.xlabel('Predicted Label', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=14, fontweight='bold')

    # 调整刻度标签 - 增加字体大小和粗细
    plt.xticks(rotation=x_rotation, ha=x_ha, fontsize=tick_fontsize, fontweight='bold')
    plt.yticks(rotation=0, fontsize=tick_fontsize, fontweight='bold')

    # 移除标题
    ax.set_title('')
    plt.suptitle('')

    # 调整布局，为旋转的标签留出空间
    plt.tight_layout()

    # 保存图像
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"混淆矩阵已保存到: {save_path}")

    # 计算并打印分类报告
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\n分类报告:")
    print(report)

    # 保存分类报告
    report_path = save_path.replace('.png', '_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("分类报告:\n")
        f.write(report)
        f.write(f"\n\n混淆矩阵:\n{cm}")

    return cm, report






def test_and_plot_confusion_matrix(model, test_loader, args, num_classes):
    """测试模型并绘制混淆矩阵"""
    model.eval()

    all_predictions = []
    all_targets = []
    correct = 0
    total = 0

    print("\n开始测试并收集预测结果...")

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(args.device), target.to(args.device)
            outputs = model(data)

            # 处理不同模式下的输出
            if isinstance(outputs, (list, tuple)):
                ensemble_output = args.a * outputs[0]
                if len(outputs) > 1:
                    ensemble_output += args.b * outputs[1]
                if len(outputs) > 2:
                    ensemble_output += args.c * outputs[2]
            else:
                ensemble_output = outputs

            # 确保形状匹配
            if ensemble_output.size(0) != target.size(0):
                if ensemble_output.dim() == 2 and ensemble_output.size(0) == 1:
                    ensemble_output = ensemble_output.expand(target.size(0), -1)

            _, predicted = torch.max(ensemble_output.data, 1)

            # 收集预测结果和真实标签
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

            total += target.size(0)
            correct += (predicted == target).sum().item()

            if batch_idx % 50 == 0:
                print(f'测试进度: [{batch_idx * len(data)}/{len(test_loader.dataset)} '
                      f'({100. * batch_idx / len(test_loader):.0f}%)]')

    test_acc = 100.0 * correct / total
    print(f'最终测试集准确率: {test_acc:.2f}%')

    # 转换为numpy数组
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)

    # 获取类别名称
    class_names = get_class_names(args.dataset, num_classes)

    # 绘制混淆矩阵并保存到log_dir
    confusion_matrix_path = os.path.join(args.log_dir,
                                         f"confusion_matrix_{args.dataset}_{args.backbone}_fold{args.fold}.png")

    # 修改这里：传递 args.dataset 而不是整个 args
    cm, report = plot_confusion_matrix(
        all_targets,
        all_predictions,
        class_names,
        confusion_matrix_path,
        args.dataset  # 新增参数
    )

    return test_acc, cm, report



def visualize_feature_attention(model, test_loader, args, num_classes, num_samples=10):
    """可视化特征注意力图"""
    print("\n开始生成特征注意力可视化...")

    # 创建可视化器
    visualizer = FeatureAttentionVisualizer(model, args.device,
                                            save_dir=os.path.join(args.log_dir, 'attention_maps'))

    # 注册钩子
    visualizer.register_hooks()

    model.eval()
    complementarity_scores = []
    class_names = get_class_names(args.dataset, num_classes)

    sample_count = 0
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            if sample_count >= num_samples:
                break

            data, target = data.to(args.device), target.to(args.device)

            # 对批次中的每个样本进行可视化
            for i in range(data.size(0)):
                if sample_count >= num_samples:
                    break

                single_data = data[i:i + 1]  # 保持批次维度
                single_target = target[i]

                # 生成可视化
                image_name = f"sample_{sample_count:03d}_class_{single_target.item()}"
                class_name = class_names[single_target.item()] if single_target.item() < len(
                    class_names) else f"Class_{single_target.item()}"

                complementarity = visualizer.visualize_attention_maps(
                    single_data, image_name, class_name
                )
                complementarity_scores.append(complementarity)

                sample_count += 1
                print(f"处理样本 {sample_count}/{num_samples}: {class_name}, 互补性: {complementarity:.3f}")

    # 创建总结图
    visualizer.create_complementarity_summary(
        complementarity_scores,
        [class_names[i] if i < len(class_names) else f"Class_{i}" for i in range(len(complementarity_scores))],
        f'{args.dataset}_{args.backbone}_complementarity_summary'
    )

    # 移除钩子
    visualizer.remove_hooks()

    print(f"特征注意力可视化完成！")
    print(f"平均互补性得分: {np.mean(complementarity_scores):.3f} ± {np.std(complementarity_scores):.3f}")

    return np.mean(complementarity_scores)

def mixup_data(x, y, alpha=1.0, use_cuda=True):
    """执行mixup数据增强"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(y_a, y_b, lam):
    """mixup损失函数 - 返回一个接受(criterion, pred)的函数"""
    return lambda criterion, pred: lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def train_one_epoch(train_loader, model, criterion, optimizer, epoch, args):
    """训练一个epoch"""
    losses = AverageMeter()  # 总损失
    main_losses = AverageMeter()
    spatial_losses = AverageMeter()
    frequency_losses = AverageMeter()

    # 切换到训练模式
    model.train()

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(args.device), target.to(args.device)

        # 清除梯度
        if (batch_idx % args.accumulation_steps == 0) or (batch_idx == 0):  # 第一个批次或者达到累积步数时清零
            optimizer.zero_grad()

        # Mixup数据增强
        if args.mixup:
            inputs, targets_a, targets_b, lam = mixup_data(data, target, args.alpha, args.device == 'cuda')
            outputs = model(inputs)
            # 正确使用 mixup_criterion
            mixup_loss_calculator = mixup_criterion(targets_a, targets_b, lam)
            main_loss = mixup_loss_calculator(criterion, outputs[0])
            spatial_loss = mixup_loss_calculator(criterion, outputs[1])
            frequency_loss = mixup_loss_calculator(criterion, outputs[2])
        else:
            # 正常前向传播
            outputs = model(data)
            # outputs 应该是一个 (主, 空间, 频率) 的元组
            main_loss = criterion(outputs[0], target)
            spatial_loss = criterion(outputs[1], target)
            frequency_loss = criterion(outputs[2], target)

        # 总损失 = a*主损失 + b*空间损失 + c*频率损失
        loss = args.a * main_loss + args.b * spatial_loss + args.c * frequency_loss

        gamma_reg = 0.0
        for module in model.modules():
            if isinstance(module, networkbase.CrossAttention):
                gamma_reg += module.gamma_penalty()
        loss += 5e-4 * gamma_reg
        loss = loss / args.accumulation_steps
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # 更新参数（如果达到累积步数或最后一个批次）
        if ((batch_idx + 1) % args.accumulation_steps == 0) or (batch_idx + 1 == len(train_loader)):
            optimizer.step()

        # 更新指标
        # 这里的 losses.update 是原始的、未归一化的批次损失
        losses.update(loss.item() * args.accumulation_steps, data.size(0))
        main_losses.update(main_loss.item(), data.size(0))
        spatial_losses.update(spatial_loss.item(), data.size(0))
        frequency_losses.update(frequency_loss.item(), data.size(0))

    return losses.avg, main_losses.avg, spatial_losses.avg, frequency_losses.avg


def evaluate_model(loader, model, criterion, args):
    """评估模型在给定数据集上的性能，返回平均损失和准确率"""
    model.eval()  # 切换到评估模式
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(args.device), target.to(args.device)

            outputs = model(data)

            # 处理不同模式下的输出
            if isinstance(outputs, (list, tuple)):
                # 这里假设模型的输出是一个包含三个分支预测的元组/列表
                # 在评估时，我们取加权平均作为最终预测
                ensemble_output = args.a * outputs[0]
                if len(outputs) > 1:  # 确保有空间分支输出
                    ensemble_output += args.b * outputs[1]
                if len(outputs) > 2:  # 确保有频率分支输出
                    ensemble_output += args.c * outputs[2]
            else:
                # 如果模型只返回一个输出 (例如，在某些配置下)
                ensemble_output = outputs

            # 确保 ensemble_output 和 target 的批次大小一致
            # 有时模型会输出形状 (1, num_classes) 而不是 (batch_size, num_classes)
            if ensemble_output.dim() == 2 and ensemble_output.size(0) == 1 and target.size(0) > 1:
                ensemble_output = ensemble_output.expand(target.size(0), -1)
            elif ensemble_output.dim() == 1 and target.size(0) > 1:  # 如果是 (num_classes,) 且 target 有多个样本
                ensemble_output = ensemble_output.unsqueeze(0).expand(target.size(0), -1)

            loss = criterion(ensemble_output, target)
            total_loss += loss.item() * data.size(0)

            _, predicted = torch.max(ensemble_output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    avg_loss = total_loss / total
    avg_acc = 100.0 * correct / total
    return avg_loss, avg_acc


def plot_curves(train_losses, val_losses, train_accs, val_accs, save_path_prefix, title_suffix=""):
    """绘制训练和验证损失/准确率曲线（分别保存）"""
    epochs = range(1, len(train_losses) + 1)

    # 设置全局字体大小
    plt.rcParams.update({'font.size': 14})

    # ========== 绘制损失曲线 ==========
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2.5)  # 增加线宽
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2.5)
    plt.title(f'Training and Validation Loss {title_suffix}', fontsize=16, fontweight='bold')
    plt.xlabel('Epochs', fontsize=14, fontweight='bold')
    plt.ylabel('Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tick_params(labelsize=12)  # 刻度标签大小

    plt.tight_layout()
    loss_path = f"{save_path_prefix}_loss.png"
    plt.savefig(loss_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"损失曲线已保存到: {loss_path}")

    # ========== 绘制准确率曲线 ==========
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2.5)
    plt.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2.5)
    plt.title(f'Training and Validation Accuracy {title_suffix}', fontsize=16, fontweight='bold')
    plt.xlabel('Epochs', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=12, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tick_params(labelsize=12)

    plt.tight_layout()
    acc_path = f"{save_path_prefix}_accuracy.png"
    plt.savefig(acc_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"准确率曲线已保存到: {acc_path}")

    # 恢复默认字体设置（可选）
    plt.rcParams.update(plt.rcParamsDefault)


def train_single_fold(train_loader, val_loader, num_classes, args, fold_idx=0, iteration=0):
    """训练单个折或单次训练"""
    if args.dataset.lower() == 'fmd':
        print(f"\n===== 迭代 {iteration + 1}/{args.iterations}, 折 {fold_idx + 1}/{args.k_folds} =====")
        log_suffix = f"_iter{iteration + 1}_fold{fold_idx + 1}"
    else:
        print(f"\n===== 训练 {args.dataset.upper()} 数据集，折 {args.fold} =====")
        log_suffix = f"_fold{args.fold}"

    # 初始化模型
    model = networkbase.DualBranchFusionNet(
        num_classes=num_classes,
        backbone=args.backbone,
        pretrained=args.pretrained,
        use_bfam=False,  # 使用BFAM聚合多层特征
        freeze_vim_layers=6 if args.backbone.startswith('vim') else 0,  # 只对ViM冻结层
        vim_pretrained=args.vim_pretrained if args.backbone.startswith('vim') else None,
        mobilevit_pretrained=args.mobilevit_pretrained if args.backbone.startswith('mobilevit_') else None,
        cross_attn_mode=args.cross_attn_mode,
        mode=args.mode,
        phase_mode=args.phase_mode
    ).to(args.device)

    # 损失函数
    if args.labelsmoothing:
        criterion = LabelSmoothingLoss(num_classes=num_classes, smoothing=args.smooth)
    else:
        criterion = nn.CrossEntropyLoss()

    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=args.lr*0.5, betas=(0.9, 0.999), weight_decay=args.weight_decay,
        eps=1e-8)

    scheduler = None
    best_val_acc = 0.0
    best_epoch = 0
    early_stop_counter = 0

    # 初始化历史记录列表
    history_train_losses = []
    history_val_losses = []
    history_train_accs = []
    history_val_accs = []

    tsne_dir = os.path.join(args.log_dir, f"tsne_fold{args.fold}")
    os.makedirs(tsne_dir, exist_ok=True)

    # 训练循环
    for epoch in range(1, args.epochs + 1):
        # 学习率调度
        if epoch <= args.warmup_epochs:
            current_lr = args.lr * epoch / args.warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        elif epoch == args.warmup_epochs + 1:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr
            scheduler = CosineAnnealingLR(optimizer,
                                          T_max=args.epochs - args.warmup_epochs,
                                          eta_min=args.eta_min)
        elif scheduler is not None:
            scheduler.step()

        # 训练一个epoch
        train_loss_epoch, _, _, _ = train_one_epoch(
            train_loader, model, criterion, optimizer, epoch, args)

        # 评估训练集和验证集 (使用 evaluate_model 函数)
        val_loss, val_acc = evaluate_model(val_loader, model, criterion, args)
        train_loss_eval, train_acc = evaluate_model(train_loader, model, criterion, args)  # 评估训练集

        # 切换回训练模式，以便下一个epoch的训练 (evaluate_model 会将模型设为eval模式)
        model.train()

        # 记录历史数据
        history_train_losses.append(train_loss_eval)  # 记录评估后的训练损失
        history_val_losses.append(val_loss)
        history_train_accs.append(train_acc)
        history_val_accs.append(val_acc)

        if args.dataset.lower() == 'gtos-mobile' and args.generate_tsne:
            print(f"为epoch {epoch}生成t-SNE图...")
            try:
                # 使用验证集生成t-SNE
                features, labels = extract_features_for_tsne(model, val_loader, args, max_samples=args.tsne_samples)
                class_names = get_class_names(args.dataset, num_classes)

                # 保存t-SNE图
                tsne_save_path = os.path.join(tsne_dir, f"tsne_epoch_{epoch:03d}.png")
                plot_tsne(features, labels, f"Epoch {epoch}", tsne_save_path, num_classes, class_names)
                print(f"t-SNE图已保存: {tsne_save_path}")
            except Exception as e:
                print(f"生成t-SNE图时出错: {e}")

        # 记录最佳结果 (基于验证准确率)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            early_stop_counter = 0

            # 保存最佳模型
            if args.saveweight:
                save_path = os.path.join(
                    args.save_dir,
                    f"{args.dataset}_{args.backbone}_{args.phase_mode}{log_suffix}_best.pth"
                )
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_val_acc,
                    'phase_mode': args.phase_mode,
                }, save_path)
        else:
            early_stop_counter += 1

        # 早停检查
        if args.early_stop and early_stop_counter >= args.early_stop_patience:
            print(f"早停触发！最佳验证准确率: {best_val_acc:.2f}% @ epoch {best_epoch}")
            break

        # 每隔一定轮数打印进度
        if epoch % args.log_interval == 0 or epoch == 1 or epoch == args.epochs:
            print(f"Epoch {epoch}/{args.epochs} - "
                  f"Train Loss: {train_loss_eval:.4f}, Train Acc: {train_acc:.2f}% | "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% (Best: {best_val_acc:.2f}%)")

    if args.dataset.lower() == 'fmd':
        print(f"折 {fold_idx + 1} 完成 - 最佳验证准确率: {best_val_acc:.2f}% @ epoch {best_epoch}")
    else:
        print(f"{args.dataset.upper()} 训练完成 - 最佳验证准确率: {best_val_acc:.2f}% @ epoch {best_epoch}")

    return best_val_acc, history_train_losses, history_val_losses, history_train_accs, history_val_accs


def train_fmd_crossval(args):
    """训练FMD数据集（10折交叉验证）"""
    print("FMD数据集 - 10折交叉验证模式")

    try:
        # 获取完整数据集
        full_dataset, num_classes = get_full_dataset(args)
        print(f"数据集已加载: {len(full_dataset)}个样本, {num_classes}个类别")

        # 检查数据集是否为空
        if len(full_dataset) == 0:
            raise ValueError("数据集为空，请检查数据集路径和文件结构")

    except Exception as e:
        print(f"数据集加载失败: {e}")
        print("\n请检查以下事项:")
        print("1. 确保FMD数据集已下载并解压")
        print("2. 检查数据集路径是否正确")
        print("3. 确保数据集文件夹结构如下:")
        print("   datasets/FMD/")
        print("   ├── fabric/")
        print("   ├── foliage/")
        print("   ├── glass/")
        print("   └── ...")
        print(f"4. 当前data_dir设置为: {args.data_dir}")
        raise

    # 收集所有结果
    all_fold_accuracies = []
    iteration_accuracies = []
    all_histories = []  # 用于存储所有折的历史记录

    # 开始交叉验证
    start_time = time.time()

    for iteration in range(args.iterations):
        print(f"\n========== 迭代 {iteration + 1}/{args.iterations} ==========")

        # 设置随机种子（每次迭代使用不同的种子）
        base_seed = args.seed_val
        seed = base_seed * (iteration + 1)
        if args.seed:
            setup_seed(seed)

        # 准备交叉验证
        X = np.arange(len(full_dataset))  # 样本索引
        y = [full_dataset[i][1] for i in range(len(full_dataset))]  # 标签

        print(f"准备交叉验证: {len(X)}个样本, {len(set(y))}个唯一类别")

        skf = StratifiedKFold(n_splits=args.k_folds, shuffle=True, random_state=seed)
        fold_accuracies = []

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"折 {fold_idx + 1}: 训练集 {len(train_idx)} 样本, 验证集 {len(val_idx)} 样本")

            # 创建当前折的数据加载器
            train_loader, val_loader = datasetloader(args, full_dataset, train_idx, val_idx)

            # 训练当前折
            fold_acc, hist_train_l, hist_val_l, hist_train_a, hist_val_a = \
                train_single_fold(train_loader, val_loader, num_classes,
                                  args, fold_idx, iteration)
            fold_accuracies.append(fold_acc)
            all_fold_accuracies.append(fold_acc)
            all_histories.append({
                'train_losses': hist_train_l,
                'val_losses': hist_val_l,
                'train_accs': hist_train_a,
                'val_accs': hist_val_a,
                'iteration': iteration + 1,
                'fold': fold_idx + 1
            })

            # 绘制当前折的训练曲线
            # 为了文件名唯一性，加上时间戳
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            plot_curves(hist_train_l, hist_val_l, hist_train_a, hist_val_a,
                        os.path.join(args.log_dir,
                                     f"{args.dataset}_{args.backbone}_iter{iteration + 1}_fold{fold_idx + 1}_{timestamp}"),
                        f"(FMD Iter {iteration + 1} Fold {fold_idx + 1})")

        # 计算当前迭代的平均准确率
        iter_mean_acc = np.mean(fold_accuracies)
        iteration_accuracies.append(iter_mean_acc)

        print(f"迭代 {iteration + 1} 平均准确率: {iter_mean_acc:.2f}% (±{np.std(fold_accuracies):.2f}%)")

    final_mean = np.mean(iteration_accuracies)
    final_std = np.std(iteration_accuracies)

    print(f"\n========== FMD最终结果 ==========")
    print(f"所有折准确率: {len(all_fold_accuracies)} 次结果")
    print(f"迭代间准确率: {final_mean:.2f}% (±{final_std:.2f}%)")
    print(f"总用时: {time.time() - start_time:.2f} 秒")

    return {
        'dataset': args.dataset,
        'backbone': args.backbone,
        'k_folds': args.k_folds,
        'iterations': args.iterations,
        'all_fold_accuracies': all_fold_accuracies,
        'iteration_accuracies': iteration_accuracies,
        'final_mean': final_mean,
        'final_std': final_std,
        'all_histories': all_histories,  # 保存所有历史数据
        'args': vars(args)
    }


def extract_features_for_tsne(model, data_loader, args, max_samples=1000):
    """提取特征用于t-SNE可视化"""
    model.eval()
    features_list = []
    labels_list = []

    print(f"提取特征用于t-SNE可视化（最多{max_samples}个样本）...")

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(data_loader):
            if len(features_list) >= max_samples:
                break

            data = data.to(args.device)

            # 前向传播到全局池化之前
            if model.backbone_name.startswith('vim'):
                if data.shape[1] == 1:
                    data = data.repeat(1, 3, 1, 1)
                elif data.shape[1] == 4:
                    data = data[:, :3, :, :]

                vim_feats = model.vim(data)
                x = model.vim_aggregator(vim_feats)
                x = model.pos_encoder(x)
                bfam_feature = model.residual_transfer_low(x)
                bfam_feature = bfam_feature + x * 0.1
            else:
                # ResNet的处理流程
                x = model.conv1(data)
                x = model.bn1(x)
                x = model.relu(x)
                x = model.maxpool(x)
                f1 = model.layer1(x)
                f2 = model.layer2(f1)
                f3 = model.layer3(f2)
                f4 = model.layer4(f3)

                if model.use_bfam:
                    adapted = [adapter(f) for adapter, f in zip(model.feature_adapters, [f1, f2, f3, f4])]
                    a1, a2, a3, a4 = adapted
                    a2 = F.interpolate(a2, a1.shape[2:], mode='bilinear')
                    fused_1_2 = model.bfam_1_2(a1, a2)
                    a3 = F.interpolate(a3, a4.shape[2:], mode='bilinear')
                    fused_3_4 = model.bfam_3_4(a3, a4)
                    fused_3_4 = F.interpolate(fused_3_4, fused_1_2.shape[2:], mode='bilinear')
                    final_fused = model.final_bfam(fused_1_2, fused_3_4)
                    x = model.residual_transfer_low(final_fused)
                    x = model.pos_encoder(x)
                    bfam_feature = x
                else:
                    x = model.residual_transfer_high(f4)
                    x = model.reduce_dim(x)
                    x = model.pos_encoder(x)
                    bfam_feature = x

            # 根据模式提取最终特征
            if model.mode == 'vim_only':
                final_features = bfam_feature
            elif model.mode == 'spatial_only':
                spatial_features = model.spatial_branch(bfam_feature)
                if spatial_features.shape[2:] != bfam_feature.shape[2:]:
                    spatial_features = F.interpolate(spatial_features, size=bfam_feature.shape[2:],
                                                     mode='bilinear', align_corners=False)
                final_features = spatial_features + bfam_feature
            elif model.mode == 'frequency_only':
                frequency_features = model.frequency_branch(bfam_feature)
                if frequency_features.shape[2:] != bfam_feature.shape[2:]:
                    frequency_features = F.interpolate(frequency_features, size=bfam_feature.shape[2:],
                                                       mode='bilinear', align_corners=False)
                final_features = frequency_features + bfam_feature
            elif model.mode in ['full', 'full_no_crossattn']:
                spatial_features = model.spatial_branch(bfam_feature)
                frequency_features = model.frequency_branch(bfam_feature)

                if spatial_features.shape[2:] != frequency_features.shape[2:]:
                    spatial_features = F.interpolate(spatial_features, size=frequency_features.shape[2:],
                                                     mode='bilinear', align_corners=False)

                if model.mode == 'full':
                    fused_features = model.cross_attention(spatial_features, frequency_features)
                else:
                    fused_features = spatial_features + frequency_features

                if fused_features.shape[2:] != bfam_feature.shape[2:]:
                    fused_features = F.interpolate(fused_features, size=bfam_feature.shape[2:],
                                                   mode='bilinear', align_corners=False)
                final_features = fused_features + bfam_feature

            # 全局池化
            pooled_features = model.global_pool(final_features).view(data.size(0), -1)

            features_list.append(pooled_features.cpu().numpy())
            labels_list.append(target.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"已处理 {len(features_list)} / {max_samples} 个样本")

    features = np.vstack(features_list)
    labels = np.hstack(labels_list)

    print(f"特征提取完成: {features.shape}")
    return features, labels


def plot_tsne(features, labels, setting_name, save_path, num_classes, class_names=None):
    """绘制t-SNE图"""
    from sklearn.manifold import TSNE
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    matplotlib.rcParams.update(matplotlib.rcParamsDefault)
    plt.style.use('default')

    print(f"\n开始计算t-SNE for {setting_name}...")

    # 计算t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    features_2d = tsne.fit_transform(features)

    print(f"t-SNE计算完成，开始绘图...")

    # 设置配色方案
    plt.figure(figsize=(12, 10), facecolor='white')

    # 创建基于类别名称的固定颜色映射
    if class_names is None:
        class_names = [f'Class {i + 1}' for i in range(num_classes)]

    # 对类别名称排序以确保一致性
    sorted_class_names = sorted(class_names)

    # 为KTH数据集（11个类别）使用高度区分的颜色
    if num_classes == 11:  # KTH数据集有11个类别
        # 使用高度区分的颜色（11种）
        kth_colors = [
            '#e6194B', '#3cb44b', '#ffe119', '#4363d8', '#f58231',
            '#911eb4', '#42d4f4', '#f032e6', '#bfef45', '#fabed4', '#469990'
        ]
        color_map = {}
        for i, class_name in enumerate(sorted_class_names):
            color_map[class_name] = kth_colors[i]
    else:
        # 对于其他数据集，使用Set3或tab20色彩映射
        color_map = {}
        if num_classes <= 12:
            color_scheme = plt.cm.Set3(np.linspace(0, 1, max(12, num_classes)))
        else:
            color_scheme = plt.cm.tab20(np.linspace(0, 1, max(20, num_classes)))

        for i, class_name in enumerate(sorted_class_names):
            color_map[class_name] = color_scheme[i % len(color_scheme)]

    # 绘制每个类别
    for i, class_name in enumerate(sorted_class_names):
        # 找到对应的标签索引
        if class_names is not None:
            original_index = class_names.index(class_name)
        else:
            original_index = i

        mask = labels == original_index

        plt.scatter(features_2d[mask, 0], features_2d[mask, 1],
                    c=[color_map[class_name]], label=class_name, alpha=0.8, s=50)

    # 隐藏坐标轴标签
    plt.xlabel('')
    plt.ylabel('')

    # 设置坐标轴刻度线样式
    ax = plt.gca()

    # 隐藏刻度数字
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    # 加粗刻度线
    ax.tick_params(
        axis='both',  # 同时设置x和y轴
        which='major',  # 设置主刻度
        width=2,  # 刻度线宽度设为2（默认是1）
        length=8,  # 刻度线长度设为8（默认是3.5）
        direction='in'  # 刻度线朝内
    )

    # 设置坐标轴边框线宽
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    # 隐藏标题
    plt.title('', fontsize=18, fontweight='bold')
    plt.suptitle('')

    # 图例处理
    if num_classes > 20:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2,
                   prop={'size': 9, 'weight': 'bold'})
    else:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left',
                   prop={'size': 11, 'weight': 'bold'})

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', transparent=True, facecolor='white')
    plt.close()

    print(f"t-SNE图已保存到: {save_path}")


def generate_tsne_for_settings(args, test_loader, num_classes):
    """为多个设置生成t-SNE图"""
    # 定义不同设置的配置
    settings_config = {
        'Setting9': {'mode': 'full', 'cross_attn_mode': 'both'}
    }

    class_names = get_class_names(args.dataset, num_classes)

    for setting_name, config in settings_config.items():
        print(f"\n{'=' * 60}")
        print(f"处理 {setting_name}: mode={config['mode']}, cross_attn_mode={config['cross_attn_mode']}")
        print(f"{'=' * 60}")

        # 创建模型
        model = networkbase.DualBranchFusionNet(
            num_classes=num_classes,
            backbone=args.backbone,
            pretrained=args.pretrained,
            use_bfam=False,
            freeze_vim_layers=6 if args.backbone.startswith('vim') else 0,  # 只对ViM冻结层
            vim_pretrained=args.vim_pretrained if args.backbone.startswith('vim') else None,
            mobilevit_pretrained=args.mobilevit_pretrained if args.backbone.startswith('mobilevit_') else None,
            cross_attn_mode=config['cross_attn_mode'],
            mode=config['mode'],
            phase_mode=args.phase_mode
        ).to(args.device)

        # 加载对应设置的最佳模型权重
        model_path = os.path.join(args.save_dir,
                                  f"{args.dataset}_{args.backbone}_fold{args.fold}_best.pth")

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=args.device)
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            print(f"已加载模型权重: {model_path}")
        else:
            print(f"警告: 找不到模型权重文件 {model_path}，使用随机初始化的模型")

        # 提取特征
        features, labels = extract_features_for_tsne(model, test_loader, args, max_samples=1000)

        # 绘制t-SNE图
        save_path = os.path.join(args.log_dir, f"tsne_{setting_name}_{args.dataset}.png")
        plot_tsne(features, labels, setting_name, save_path, num_classes, class_names)

        # 清理内存
        del model
        torch.cuda.empty_cache()

    print(f"\n{'=' * 60}")
    print("所有t-SNE图生成完成！")
    print(f"{'=' * 60}")


def main():
    args = parse_args()

    # 创建保存目录和日志目录
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # 确定设备
    args.device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"使用设备: {args.device}")
    print(f"数据集: {args.dataset.upper()}")

    # 设置随机种子
    if args.seed:
        setup_seed(args.seed_val)

    if args.dataset.lower() == 'kth' and not args.generate_tsne:
        print("KTH数据集：启用每个epoch的t-SNE生成")
        args.generate_tsne = True
        if args.tsne_samples <= 0:
            args.tsne_samples = 1100  # 设置默认样本数

    # 确定结果和曲线保存文件的前缀
    if args.dataset.lower() == 'fmd':
        result_prefix = f"{args.dataset}_{args.backbone}_{args.phase_mode}_cv"
    else:
        result_prefix = f"{args.dataset}_{args.backbone}_{args.phase_mode}_fold{args.fold}"

    # 根据数据集类型选择训练模式
    if args.dataset.lower() == 'fmd':
        # FMD使用交叉验证
        results = train_fmd_crossval(args)

    elif args.dataset.lower() in ['dtd', 'kth', 'gtos-mobile', 'minc-2500', 'sem']:
        # 获取数据加载器
        train_loader, val_loader, test_loader, num_classes = datasetloader(args)

        # 如果验证集为空，使用测试集作为验证集
        if val_loader is None:
            val_loader = test_loader
            print("Warning: Validation set is empty, using test set for validation during training.")

        # 单次训练
        best_val_acc, history_train_losses, history_val_losses, history_train_accs, history_val_accs = \
            train_single_fold(train_loader, val_loader, num_classes, args)

        # 绘制训练曲线
        plot_curves(history_train_losses, history_val_losses, history_train_accs, history_val_accs,
                    os.path.join(args.log_dir, f"{result_prefix}_{timestamp}"),  # 加上时间戳以区分每次运行
                    f"({args.dataset.upper()} Fold {args.fold})")

        # 最后在测试集上评估并绘制混淆矩阵
        print(f"使用{args.backbone}骨干网络")
        model = networkbase.DualBranchFusionNet(
            num_classes=num_classes,
            backbone=args.backbone,
            pretrained=args.pretrained,
            use_bfam=False,  # 使用BFAM聚合多层特征
            freeze_vim_layers=6 if args.backbone.startswith('vim') else 0,  # 只对ViM冻结层
            vim_pretrained=args.vim_pretrained if args.backbone.startswith('vim') else None,
            mobilevit_pretrained=args.mobilevit_pretrained if args.backbone.startswith('mobilevit_') else None,
            cross_attn_mode=args.cross_attn_mode,
            mode=args.mode,
            phase_mode=args.phase_mode
        ).to(args.device)

        # 加载最佳模型
        if args.saveweight:
            best_model_path = os.path.join(
                args.save_dir,
                f"{args.dataset}_{args.backbone}_{args.phase_mode}_fold{args.fold}_best.pth"
            )
            if os.path.exists(best_model_path):
                checkpoint = torch.load(best_model_path)
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"加载最佳模型: {best_model_path}")
            else:
                print(f"Warning: Best model checkpoint not found at {best_model_path}. "
                      f"Using current model state for final test.")

        # 在测试集上评估
        criterion = nn.CrossEntropyLoss()
        test_loss, test_acc = evaluate_model(test_loader, model, criterion, args)  # 使用新的evaluate_model

        # ======= 测试并绘制混淆矩阵 =======
        #print("\n开始测试并绘制混淆矩阵...")
        final_test_acc, confusion_matrix_result, classification_report_result = test_and_plot_confusion_matrix(
            model, test_loader, args, num_classes
        )

        # ======= 新增：特征注意力可视化 =======
        #print("\n开始特征注意力可视化...")
        #avg_complementarity = visualize_feature_attention(
         #   model, test_loader, args, num_classes, num_samples=1000 # 可视化20个样本
        #)

        results = {
            'dataset': args.dataset,
            'backbone': args.backbone,
            'best_val_acc': best_val_acc,
            'test_acc': test_acc,  # 从 evaluate_model 获得
            'final_test_acc': final_test_acc,  # 从 test_and_plot_confusion_matrix 获得
            'confusion_matrix': confusion_matrix_result.tolist(),
            'classification_report': classification_report_result,
            'history_train_losses': history_train_losses,
            'history_val_losses': history_val_losses,
            'history_train_accs': history_train_accs,
            'history_val_accs': history_val_accs,
            'args': vars(args)
        }

        print(f"\n{args.dataset.upper()}最终结果:")
        print(f"验证集最佳准确率: {best_val_acc:.2f}%")
        print(f"测试集准确率 (epoch末评估): {test_acc:.2f}%")
        print(f"最终测试准确率 (混淆矩阵评估): {final_test_acc:.2f}%")

    else:
        raise ValueError(f"不支持的数据集: {args.dataset}")

    # 保存结果
    result_file = os.path.join(args.save_dir, f"{result_prefix}_results_{timestamp}.pkl")
    with open(result_file, 'wb') as f:
        pickle.dump(results, f)

    # 保存文本结果
    result_txt = os.path.join(args.save_dir, f"{result_prefix}_results_{timestamp}.txt")
    with open(result_txt, 'w', encoding='utf-8') as f:
        f.write(f"数据集: {args.dataset}\n")
        f.write(f"骨干网络: {args.backbone}\n")
        if args.dataset.lower() == 'fmd':
            f.write(f"交叉验证: {args.k_folds}折 x {args.iterations}次迭代\n")
            f.write(f"最终结果: {results['final_mean']:.2f}% (±{results['final_std']:.2f}%)\n")
            f.write(f"所有折结果: {[f'{acc:.2f}' for acc in results['all_fold_accuracies']]}\n")
            f.write(f"各迭代平均: {[f'{acc:.2f}' for acc in results['iteration_accuracies']]}\n")
        else:
            f.write(f"验证集最佳准确率: {results['best_val_acc']:.2f}%\n")
            f.write(f"测试集准确率 (epoch末评估): {results['test_acc']:.2f}%\n")
            f.write(f"最终测试准确率 (混淆矩阵评估): {results['final_test_acc']:.2f}%\n")
            if 'classification_report' in results:
                f.write(f"\n分类报告:\n{results['classification_report']}\n")

    print(f"结果已保存到: {result_file}")
    print(f"文本结果已保存到: {result_txt}")
    if args.dataset.lower() not in ['fmd']:  # FMD使用交叉验证，不适合直接生成t-SNE
        print("\n" + "=" * 60)
        print("开始生成t-SNE可视化...")
        print("=" * 60)

        generate_tsne_for_settings(args, test_loader, num_classes)


# 标签平滑损失函数
class LabelSmoothingLoss(nn.Module):
    def __init__(self, num_classes, smoothing=0.1):
        super(LabelSmoothingLoss, self).__init__()
        self.smoothing = smoothing
        self.cls = num_classes
        self.confidence = 1.0 - smoothing

    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            true_dist.scatter_(1, target.data.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


if __name__ == '__main__':
    main()
