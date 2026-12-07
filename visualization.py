import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity


class FeatureAttentionVisualizer:
    def __init__(self, model, device, save_dir='./visualizations'):
        self.model = model
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # 存储特征的钩子
        self.spatial_features = []
        self.frequency_features = []
        self.fused_features = []
        self.hooks = []

    def register_hooks(self):
        """注册前向钩子来捕获特征"""

        def spatial_hook(module, input, output):
            self.spatial_features.append(output.detach())

        def frequency_hook(module, input, output):
            self.frequency_features.append(output.detach())

        def fusion_hook(module, input, output):
            self.fused_features.append(output.detach())

        # 注册钩子
        if hasattr(self.model, 'spatial_branch'):
            hook1 = self.model.spatial_branch.register_forward_hook(spatial_hook)
            self.hooks.append(hook1)

        if hasattr(self.model, 'frequency_branch'):
            hook2 = self.model.frequency_branch.register_forward_hook(frequency_hook)
            self.hooks.append(hook2)

        if hasattr(self.model, 'cross_attention'):
            hook3 = self.model.cross_attention.register_forward_hook(fusion_hook)
            self.hooks.append(hook3)

    def remove_hooks(self):
        """移除钩子"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def clear_features(self):
        """清空存储的特征"""
        self.spatial_features = []
        self.frequency_features = []
        self.fused_features = []

    def generate_attention_map(self, features, method='grad_cam'):
        """生成注意力图"""
        if len(features.shape) == 4:  # [B, C, H, W]
            if method == 'channel_mean':
                # 方法1：通道平均
                attention = torch.mean(features, dim=1, keepdim=True)
            elif method == 'channel_max':
                # 方法2：通道最大值
                attention = torch.max(features, dim=1, keepdim=True)[0]
            elif method == 'variance':
                # 方法3：通道方差（显示激活的多样性）
                attention = torch.var(features, dim=1, keepdim=True)
            else:
                # 默认使用通道平均
                attention = torch.mean(features, dim=1, keepdim=True)

            # 归一化到[0,1]
            attention = F.interpolate(attention, size=(224, 224), mode='bilinear', align_corners=False)
            attention = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)

        return attention.squeeze().cpu().numpy()

    def compute_complementarity_score(self, spatial_feat, frequency_feat):
        """计算互补性得分"""
        # 将特征展平
        spatial_flat = spatial_feat.view(spatial_feat.size(0), -1).cpu().numpy()
        frequency_flat = frequency_feat.view(frequency_feat.size(0), -1).cpu().numpy()

        # 计算余弦相似度
        similarity = cosine_similarity(spatial_flat, frequency_flat)

        # 互补性 = 1 - 相似度（相似度越低，互补性越强）
        complementarity = 1 - np.mean(np.diag(similarity))

        return complementarity

    def visualize_attention_maps(self, image, image_name, class_name):
        """可视化注意力图"""
        self.clear_features()

        # 前向传播
        with torch.no_grad():
            _ = self.model(image)

        if not self.spatial_features or not self.frequency_features:
            print("Warning: No features captured. Check if hooks are registered correctly.")
            return

        # 获取最新的特征
        spatial_feat = self.spatial_features[-1]
        frequency_feat = self.frequency_features[-1]

        # 生成注意力图
        spatial_attention = self.generate_attention_map(spatial_feat, method='channel_mean')
        frequency_attention = self.generate_attention_map(frequency_feat, method='channel_mean')

        # 计算互补性
        complementarity = self.compute_complementarity_score(spatial_feat, frequency_feat)

        # 原始图像预处理（用于显示）
        orig_image = image.squeeze().cpu()
        if orig_image.shape[0] == 3:  # RGB
            orig_image = orig_image.permute(1, 2, 0)
            # 反归一化
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])
            orig_image = orig_image * std + mean
            orig_image = torch.clamp(orig_image, 0, 1)
        orig_image = orig_image.numpy()

        # 创建可视化图
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))

        # 第一行：原图和注意力图
        axes[0, 0].imshow(orig_image)
        axes[0, 0].set_title(f'Original Image\n{class_name}', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')

        # 空间分支注意力图
        im1 = axes[0, 1].imshow(spatial_attention, cmap='jet', alpha=0.8)
        axes[0, 1].set_title('Spatial Branch\nAttention Map', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

        # 频率分支注意力图
        im2 = axes[0, 2].imshow(frequency_attention, cmap='jet', alpha=0.8)
        axes[0, 2].set_title('Frequency Branch\nAttention Map', fontsize=12, fontweight='bold')
        axes[0, 2].axis('off')
        plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

        # 互补性可视化（差异图）
        diff_map = np.abs(spatial_attention - frequency_attention)
        im3 = axes[0, 3].imshow(diff_map, cmap='viridis', alpha=0.8)
        axes[0, 3].set_title(f'Complementarity Map\nScore: {complementarity:.3f}',
                             fontsize=12, fontweight='bold')
        axes[0, 3].axis('off')
        plt.colorbar(im3, ax=axes[0, 3], fraction=0.046, pad=0.04)

        # 第二行：叠加图
        # 原图+空间注意力
        axes[1, 0].imshow(orig_image)
        axes[1, 0].imshow(spatial_attention, cmap='jet', alpha=0.4)
        axes[1, 0].set_title('Original + Spatial\nAttention Overlay', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')

        # 原图+频率注意力
        axes[1, 1].imshow(orig_image)
        axes[1, 1].imshow(frequency_attention, cmap='jet', alpha=0.4)
        axes[1, 1].set_title('Original + Frequency\nAttention Overlay', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')

        # 注意力强度对比
        spatial_intensity = np.mean(spatial_attention)
        frequency_intensity = np.mean(frequency_attention)

        bars = axes[1, 2].bar(['Spatial', 'Frequency'],
                              [spatial_intensity, frequency_intensity],
                              color=['skyblue', 'lightcoral'])
        axes[1, 2].set_title('Average Attention\nIntensity', fontsize=12, fontweight='bold')
        axes[1, 2].set_ylabel('Intensity')

        # 添加数值标签
        for bar, value in zip(bars, [spatial_intensity, frequency_intensity]):
            axes[1, 2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')

        # 注意力分布直方图
        axes[1, 3].hist(spatial_attention.flatten(), bins=50, alpha=0.7,
                        label='Spatial', color='skyblue', density=True)
        axes[1, 3].hist(frequency_attention.flatten(), bins=50, alpha=0.7,
                        label='Frequency', color='lightcoral', density=True)
        axes[1, 3].set_title('Attention Value\nDistribution', fontsize=12, fontweight='bold')
        axes[1, 3].set_xlabel('Attention Value')
        axes[1, 3].set_ylabel('Density')
        axes[1, 3].legend()

        plt.tight_layout()

        # 保存图像
        save_path = os.path.join(self.save_dir, f'{image_name}_attention_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Attention visualization saved: {save_path}")
        print(f"Complementarity score: {complementarity:.3f}")

        return complementarity

    def create_complementarity_summary(self, complementarity_scores, class_names, save_name='complementarity_summary'):
        """创建互补性总结图"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 互补性得分柱状图
        bars = ax1.bar(range(len(complementarity_scores)), complementarity_scores,
                       color='steelblue', alpha=0.7)
        ax1.set_xlabel('Sample Index')
        ax1.set_ylabel('Complementarity Score')
        ax1.set_title('Complementarity Scores Across Samples')
        ax1.grid(True, alpha=0.3)

        # 添加平均线
        mean_score = np.mean(complementarity_scores)
        ax1.axhline(y=mean_score, color='red', linestyle='--',
                    label=f'Mean: {mean_score:.3f}')
        ax1.legend()

        # 互补性分布直方图
        ax2.hist(complementarity_scores, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Complementarity Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Distribution of Complementarity Scores')
        ax2.axvline(x=mean_score, color='red', linestyle='--',
                    label=f'Mean: {mean_score:.3f}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        # 保存图像
        save_path = os.path.join(self.save_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Complementarity summary saved: {save_path}")
        print(f"Average complementarity score: {mean_score:.3f} ± {np.std(complementarity_scores):.3f}")
