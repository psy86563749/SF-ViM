import os
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
from torchvision import transforms
import glob
import sys
# 添加datasets模块的导入
sys.path.append(os.path.dirname(__file__))


class FullDataset(Dataset):
    """完整数据集类，从文件夹结构直接加载（用于FMD等需要交叉验证的数据集）"""

    def __init__(self, dataset_path, transform=None):
        self.dataset_path = dataset_path
        self.transform = transform
        self.samples = []
        self.class_to_idx = {}

        print(f"正在加载数据集，路径: {dataset_path}")

        # 检查路径是否存在
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"数据集路径不存在: {dataset_path}")

        # 扫描数据集文件夹
        self._load_dataset()

    def _load_dataset(self):
        """从文件夹结构加载数据集"""
        print(f"扫描文件夹: {self.dataset_path}")

        # 获取所有子文件夹
        all_items = os.listdir(self.dataset_path)
        class_folders = sorted([d for d in all_items
                                if os.path.isdir(os.path.join(self.dataset_path, d))])

        print(f"找到类别文件夹: {class_folders}")

        if not class_folders:
            raise ValueError(f"在路径 {self.dataset_path} 中没有找到任何类别文件夹")

        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(class_folders)}

        for class_name in class_folders:
            class_path = os.path.join(self.dataset_path, class_name)
            class_idx = self.class_to_idx[class_name]

            print(f"处理类别: {class_name} (索引: {class_idx})")

            # 支持多种图片格式
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.JPG', '*.JPEG', '*.PNG']
            image_files = []
            for ext in image_extensions:
                found_files = glob.glob(os.path.join(class_path, ext))
                image_files.extend(found_files)
                print(f"  {ext}: 找到 {len(found_files)} 个文件")

            if not image_files:
                print(f"  警告: 类别 {class_name} 中没有找到图片文件")
                continue

            for image_file in sorted(image_files):
                self.samples.append((image_file, class_idx))

            print(f"  类别 {class_name} 总共加载了 {len([f for f in image_files])} 个图片")

        print(f"数据集加载完成: {len(self.samples)}个样本, {len(class_folders)}个类别")

        if len(self.samples) == 0:
            raise ValueError("没有找到任何图片文件，请检查数据集路径和文件格式")

    def __getitem__(self, index):
        path, label = self.samples[index]

        try:
            img = Image.open(path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            # 返回一个默认的黑色图像
            img = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform is not None:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.samples)


class ClassificationImageLoader(Dataset):
    """基于文件列表的数据加载器（用于KTH、DTD、MINC-2500等有预定义分割的数据集）"""

    def __init__(self, base_path, classification_file_name, dataset_source_path, transform=None,
                 dataset_type='default'):
        self.base_path = base_path
        classification_file_address = os.path.join(base_path, classification_file_name)

        self.dataset_source_path = dataset_source_path
        self.transform = transform
        self.dataset_type = dataset_type

        classifications = []

        print(f"加载分类文件: {classification_file_address}")

        # 检查文件是否存在
        if not os.path.exists(classification_file_address):
            raise FileNotFoundError(f"分类文件不存在: {classification_file_address}")

        # 根据数据集类型选择不同的解析方式
        if dataset_type == 'minc-2500':
            classifications = self._parse_minc_2500_file(classification_file_address)
        else:
            classifications = self._parse_default_file(classification_file_address)

        self.classifications = classifications
        print(f"从文件列表加载: {len(classifications)}个样本")

    def _parse_default_file(self, file_path):
        """解析默认格式的标签文件（KTH, DTD等）"""
        classifications = []
        class_to_idx = {}
        current_class_idx = 0

        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # 跳过空行
                    continue

                # 检查是否包含逗号分隔的格式（路径,标签）
                if ',' in line:
                    parts = line.split(',')
                    if len(parts) >= 2:
                        add = parts[0]
                        try:
                            label = int(parts[1]) - 1  # 将从1开始的标签转为从0开始
                            classifications.append((add, label))
                        except ValueError:
                            print(f"警告: 第{line_num}行标签格式错误: {line}")
                    else:
                        print(f"警告: 第{line_num}行格式不正确: {line}")
                else:
                    # DTD格式：只有图片路径，从路径中提取类别
                    # 路径格式：zigzagged/zigzagged_0126.jpg
                    image_path = line

                    # 从路径中提取类别名称
                    if '/' in image_path:
                        class_name = image_path.split('/')[0]  # 'zigzagged'

                        # 将类别名映射为索引
                        if class_name not in class_to_idx:
                            class_to_idx[class_name] = current_class_idx
                            current_class_idx += 1

                        label = class_to_idx[class_name]
                        classifications.append((image_path, label))

                        if line_num <= 5:  # 打印前5行用于调试
                            print(f"示例第{line_num}行: 路径='{image_path}', 类别='{class_name}', 标签={label}")
                    else:
                        print(f"警告: 第{line_num}行路径格式不正确: {line}")

        if class_to_idx:
            print(f"发现的类别映射: {class_to_idx}")
            print(f"总类别数: {len(class_to_idx)}")

        return classifications

    def _parse_minc_2500_file(self, file_path):
        """解析MINC-2500格式的标签文件 - 从路径中提取类别"""
        classifications = []
        class_to_idx = {}
        current_class_idx = 0

        print(f"解析MINC-2500格式文件: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:  # 跳过空行
                    continue

                # MINC-2500格式：images/class_name/image_name.jpg
                image_path = line

                # 从路径中提取类别名称
                # 路径格式：images/brick/brick_001981.jpg
                # 提取中间的文件夹名作为类别
                path_parts = image_path.split('/')

                if len(path_parts) >= 3 and path_parts[0] == 'images':
                    class_name = path_parts[1]  # 'brick'

                    # 将类别名映射为索引
                    if class_name not in class_to_idx:
                        class_to_idx[class_name] = current_class_idx
                        current_class_idx += 1

                    label = class_to_idx[class_name]
                    classifications.append((image_path, label))

                    if line_num <= 5:  # 打印前5行用于调试
                        print(f"示例第{line_num}行: 路径='{image_path}', 类别='{class_name}', 标签={label}")
                else:
                    print(f"警告: 第{line_num}行路径格式不正确: {line}")
                    if line_num <= 10:  # 只显示前10个错误
                        print(f"  预期格式: images/class_name/image_name.jpg")
                        print(f"  实际内容: {repr(line)}")

        print(f"发现的类别映射: {class_to_idx}")
        print(f"总类别数: {len(class_to_idx)}")

        return classifications

    def __getitem__(self, index):
        path, label = self.classifications[index]

        # 对于MINC-2500，path已经是相对于dataset_source_path的完整路径
        if self.dataset_type == 'minc-2500':
            # path格式：images/brick/brick_001981.jpg
            # dataset_source_path格式：./datasets/minc-2500/
            # 所以我们需要去掉path中的images/部分，因为dataset_source_path已经指向了images目录
            if path.startswith('images/'):
                path = path[7:]  # 去掉'images/'前缀
            full_path = os.path.join(self.dataset_source_path, path)
        else:
            full_path = os.path.join(self.dataset_source_path, path)

        try:
            img = Image.open(full_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {full_path}: {e}")
            print(f"  Original path: {path}")
            print(f"  Dataset source: {self.dataset_source_path}")
            # 返回一个默认的黑色图像
            img = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform is not None:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.classifications)


class TransformDataset(Dataset):
    """为子集应用特定变换的包装器（用于交叉验证中的不同变换）"""

    def __init__(self, subset, transform, original_dataset_path):
        self.subset = subset
        self.transform = transform
        self.original_dataset_path = original_dataset_path

    def __getitem__(self, index):
        # 获取原始样本信息
        original_index = self.subset.indices[index]
        img_path, label = self.subset.dataset.samples[original_index]

        # 重新加载原始图像
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            img = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.subset)


def get_full_dataset(args):
    """获取完整数据集用于交叉验证（仅用于FMD等数据集）"""
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # 基本变换（不包含随机增强，用于交叉验证分割）
    base_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    # 根据数据集类型设置路径和类别数
    if args.dataset.lower() == 'fmd':
        num_classes = 10
        # 尝试多个可能的路径
        possible_paths = [
            os.path.join(args.data_dir, 'FMD/image'),
            os.path.join(args.data_dir, 'fmd/image'),
            os.path.join(args.data_dir, 'FMD/image'),
            os.path.join(args.data_dir, 'FMD/images'),
            './datasets/FMD/image',
            './datasets/fmd/image',
            'datasets/FMD/image',
            'datasets/fmd/image'
        ]

        dataset_path = None
        for path in possible_paths:
            if os.path.exists(path):
                dataset_path = path
                print(f"找到FMD数据集路径: {dataset_path}")
                break

        if dataset_path is None:
            print("尝试过的路径:")
            for path in possible_paths:
                print(f"  {path} - {'存在' if os.path.exists(path) else '不存在'}")
            raise FileNotFoundError(f"找不到FMD数据集，请检查数据路径。当前data_dir: {args.data_dir}")

    else:
        raise ValueError(f"get_full_dataset只支持FMD数据集，当前数据集: {args.dataset}")

    print(f"使用数据集路径: {dataset_path}")

    # 创建完整数据集
    full_dataset = FullDataset(dataset_path, transform=base_transform)

    if len(full_dataset) == 0:
        raise ValueError("数据集为空，请检查数据集路径和文件结构")

    return full_dataset, num_classes


def datasetloader(args, full_dataset=None, train_indices=None, val_indices=None):
    """
    统一的数据加载器接口
    """
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    # 根据backbone类型决定输入尺寸
    backbone = getattr(args, 'backbone', 'resnet50')
    if backbone == 'deit3_small_384':
        # DeiT-3需要384x384输入
        input_size = 384
        resize_size = 432  # 384 * 1.125
        print(f"使用DeiT-3 backbone，输入尺寸设置为: {input_size}x{input_size}")
    else:
        # 其他backbone使用224x224输入
        input_size = 224
        resize_size = 256
        print(f"使用{backbone} backbone，输入尺寸设置为: {input_size}x{input_size}")

    # 训练集使用数据增强
    train_transform = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.RandomCrop(input_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.05, contrast=0.05),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        normalize,
    ])

    # 测试集只使用基本变换
    test_transform = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(input_size),
        transforms.ToTensor(),
        normalize,
    ])

    # 根据数据集类型选择加载方式
    if args.dataset.lower() == 'kth':
        return _load_kth_dataset(args, train_transform, test_transform)

    elif args.dataset.lower() == 'dtd':
        return _load_dtd_dataset(args, train_transform, test_transform)

    elif args.dataset.lower() == 'gtos-mobile':
        return _load_gtos_mobile_dataset(args, train_transform, test_transform)

    elif args.dataset.lower() == 'minc-2500':
        return _load_minc_2500_dataset(args, train_transform, test_transform)

    elif args.dataset.lower() == 'sem':
        return _load_sem_dataset(args, train_transform, test_transform)

    elif args.dataset.lower() == 'fmd':
        if full_dataset is not None and train_indices is not None and val_indices is not None:
            # FMD交叉验证模式
            return _load_fmd_crossval(args, full_dataset, train_indices, val_indices,
                                      train_transform, test_transform)
        else:
            raise ValueError("FMD数据集需要提供完整数据集和交叉验证索引")

    else:
        raise ValueError(f"不支持的数据集: {args.dataset}")


def _load_minc_2500_dataset(args, train_transform, test_transform):
    """加载MINC-2500数据集（预定义分割模式）"""
    print("加载MINC-2500数据集 - 预定义分割模式")

    # MINC-2500数据集配置 - 根据实际类别数调整
    # 从第一个标签文件中读取实际类别数
    base_data_dir = args.data_dir
    possible_base_paths = [
        os.path.join(base_data_dir, 'minc-2500'),
        os.path.join(base_data_dir, 'MINC-2500'),
        os.path.join(base_data_dir, 'minc2500'),
        './datasets/minc-2500',
        './datasets/MINC-2500',
        'datasets/minc-2500',
        'datasets/MINC-2500'
    ]

    dataset_base_path = None
    for path in possible_base_paths:
        if os.path.exists(path):
            dataset_base_path = path
            print(f"找到MINC-2500数据集路径: {dataset_base_path}")
            break

    if dataset_base_path is None:
        raise FileNotFoundError(f"找不到MINC-2500数据集，请检查数据路径。当前data_dir: {args.data_dir}")

    # 设置标签文件路径和图片路径
    labels_dir = os.path.join(dataset_base_path, 'labels')
    images_dir = os.path.join(dataset_base_path, 'images')

    print(f"标签文件目录: {labels_dir}")
    print(f"图片文件目录: {images_dir}")

    # 检查必要的目录是否存在
    if not os.path.exists(labels_dir):
        raise FileNotFoundError(f"找不到标签目录: {labels_dir}")
    if not os.path.exists(images_dir):
        raise FileNotFoundError(f"找不到图片目录: {images_dir}")

    # 获取fold参数，默认为1
    fold = getattr(args, 'fold', 1)

    # 构建文件名
    train_file = f'train{fold}.txt'
    test_file = f'test{fold}.txt'
    val_file = f'validate{fold}.txt'  # MINC-2500通常只有一个验证集文件

    print(f"使用fold {fold}: 训练文件={train_file}, 测试文件={test_file}, 验证文件={val_file}")

    # 检查文件是否存在
    train_file_path = os.path.join(labels_dir, train_file)
    test_file_path = os.path.join(labels_dir, test_file)
    val_file_path = os.path.join(labels_dir, val_file)

    if not os.path.exists(train_file_path):
        raise FileNotFoundError(f"找不到训练文件: {train_file_path}")
    if not os.path.exists(test_file_path):
        raise FileNotFoundError(f"找不到测试文件: {test_file_path}")
    if not os.path.exists(val_file_path):
        print(f"警告: 找不到验证文件: {val_file_path}, 将使用测试集作为验证集")

    # 检查文件内容（调试用）
    print("检查标签文件内容...")
    for file_name, file_path in [('训练', train_file_path), ('测试', test_file_path), ('验证', val_file_path)]:
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                print(f"{file_name}文件: {len(lines)}行")
                if lines:
                    print(f"  前3行示例:")
                    for i, line in enumerate(lines[:3]):
                        print(f"    {i + 1}: {repr(line.strip())}")

    # 加载训练集
    train_dataset = ClassificationImageLoader(
        base_path=labels_dir,
        classification_file_name=train_file,
        dataset_source_path=images_dir,  # 直接指向images目录
        transform=train_transform,
        dataset_type='minc-2500'  # 指定数据集类型
    )

    # 加载测试集
    test_dataset = ClassificationImageLoader(
        base_path=labels_dir,
        classification_file_name=test_file,
        dataset_source_path=images_dir,  # 直接指向images目录
        transform=test_transform,
        dataset_type='minc-2500'  # 指定数据集类型
    )

    # 加载验证集（如果存在）
    if os.path.exists(val_file_path):
        val_dataset = ClassificationImageLoader(
            base_path=labels_dir,
            classification_file_name=val_file,
            dataset_source_path=images_dir,  # 直接指向images目录
            transform=test_transform,
            dataset_type='minc-2500'  # 指定数据集类型
        )
    else:
        # 如果没有验证集，使用测试集作为验证集
        val_dataset = test_dataset

    # 确保数据集不为空
    if len(train_dataset) == 0:
        raise ValueError("训练集为空，请检查标签文件格式和图片路径")
    if len(test_dataset) == 0:
        raise ValueError("测试集为空，请检查标签文件格式和图片路径")

    # 从训练集获取实际类别数
    num_classes = max([label for _, label in train_dataset.classifications]) + 1
    print(f"检测到的类别数: {num_classes}")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    print(
        f"MINC-2500数据集加载完成 - 训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}, 测试集: {len(test_dataset)}")
    return train_loader, val_loader, test_loader, num_classes


def _load_gtos_mobile_dataset(args, train_transform, test_transform):
    """加载GTOS-Mobile数据集（文件夹结构）"""
    print("加载GTOS-Mobile数据集 - 文件夹结构模式")

    # 从你的目录结构看，应该有train和test两个文件夹
    base_path = os.path.join(args.data_dir, 'gtos-mobile')
    train_path = os.path.join(base_path, 'train')
    test_path = os.path.join(base_path, 'test')

    print(f"训练集路径: {train_path}")
    print(f"测试集路径: {test_path}")

    # 检查路径是否存在
    if not os.path.exists(train_path):
        # 如果没有train文件夹，尝试其他可能的路径
        possible_train_paths = [
            os.path.join(args.data_dir, 'gtos-mobile', 'train'),
            os.path.join(args.data_dir, 'GTOS-Mobile', 'train'),
            os.path.join(args.data_dir, 'gtos-mobile', 'gtos-mobile', 'train'),
        ]

        for path in possible_train_paths:
            if os.path.exists(path):
                train_path = path
                print(f"找到训练集路径: {train_path}")
                break
        else:
            raise FileNotFoundError(f"找不到训练集路径，检查过的路径: {possible_train_paths}")

    # 使用FullDataset加载训练集和测试集
    train_dataset = FullDataset(train_path, transform=train_transform)
    test_dataset = FullDataset(test_path, transform=test_transform)

    # 确保类别映射一致
    print(f"训练集类别: {sorted(train_dataset.class_to_idx.keys())}")
    print(f"测试集类别: {sorted(test_dataset.class_to_idx.keys())}")

    # 获取类别数
    num_classes = len(train_dataset.class_to_idx)
    print(f"类别数: {num_classes}")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # GTOS-Mobile使用test_loader作为验证集
    val_loader = test_loader

    print(f"GTOS-Mobile数据集加载完成 - 训练集: {len(train_dataset)}, 测试集: {len(test_dataset)}")
    return train_loader, val_loader, test_loader, num_classes


def _load_sem_dataset(args, train_transform, test_transform):
    """加载SEM_Classified数据集（训练/测试分割）"""
    print("加载SEM_Classified数据集")

    # 设置数据集路径
    base_path = os.path.join(args.data_dir, 'SEM_Classified')
    train_path = os.path.join(base_path, 'train')
    test_path = os.path.join(base_path, 'test')

    print(f"训练集路径: {train_path}")
    print(f"测试集路径: {test_path}")

    # 检查路径是否存在
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"找不到训练集路径: {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"找不到测试集路径: {test_path}")

    # 使用FullDataset加载训练集和测试集
    train_dataset = FullDataset(train_path, transform=train_transform)
    test_dataset = FullDataset(test_path, transform=test_transform)

    # 确保类别映射一致
    print(f"训练集类别: {sorted(train_dataset.class_to_idx.keys())}")
    print(f"测试集类别: {sorted(test_dataset.class_to_idx.keys())}")

    # 获取类别数
    num_classes = len(train_dataset.class_to_idx)
    print(f"类别数: {num_classes}")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # 使用test_loader作为验证集
    val_loader = test_loader

    print(f"SEM数据集加载完成 - 训练集: {len(train_dataset)}, 测试集: {len(test_dataset)}")
    return train_loader, val_loader, test_loader, num_classes


def _load_kth_dataset(args, train_transform, test_transform):
    """加载KTH数据集（预定义分割模式）"""
    print("加载KTH数据集 - 预定义分割模式")

    # KTH数据集配置
    num_classes = 11
    file_root = Path(__file__).resolve().parent / 'Datasets_need' / 'KTH dataset need' / 'classification_train_test'
    dataset_source = os.path.join(args.data_dir, 'KTH-TIPS2-b')

    fold = getattr(args, 'fold', 1)
    train_file = f'train_{fold}.txt'
    test_file = f'test_{fold}.txt'

    # 加载训练集
    train_dataset = ClassificationImageLoader(
        base_path=file_root,
        classification_file_name=train_file,
        dataset_source_path=dataset_source,
        transform=train_transform
    )

    # 加载测试集
    test_dataset = ClassificationImageLoader(
        base_path=file_root,
        classification_file_name=test_file,
        dataset_source_path=dataset_source,
        transform=test_transform
    )

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    val_loader = None  # KTH使用test_loader作为验证

    print(f"KTH数据集加载完成 - 训练集: {len(train_dataset)}, 测试集: {len(test_dataset)}")
    return train_loader, val_loader, test_loader, num_classes


def _load_dtd_dataset(args, train_transform, test_transform):
    """加载DTD数据集（预定义分割模式）"""
    print("加载DTD数据集 - 预定义分割模式")

    # DTD数据集配置
    num_classes = 47

    # 修改为正确的路径结构
    file_root = Path(__file__).resolve().parent / 'Datasets_need' / 'DTD dataset need' / 'classification_train_test'
    dataset_source = os.path.join(args.data_dir, 'dtd', 'images')

    fold = getattr(args, 'fold', 3)  # 根据您的文件，默认使用fold 3
    train_file = f'train_{fold}.txt'
    test_file = f'test_{fold}.txt'

    print(f"使用fold {fold}")
    print(f"标签文件目录: {file_root}")
    print(f"数据源目录: {dataset_source}")
    print(f"训练文件: {train_file}")
    print(f"测试文件: {test_file}")

    # 检查文件是否存在
    train_file_path = os.path.join(file_root, train_file)
    test_file_path = os.path.join(file_root, test_file)

    if not os.path.exists(train_file_path):
        print(f"错误: 训练文件不存在: {train_file_path}")
        # 列出目录中的文件以便调试
        if os.path.exists(file_root):
            files = os.listdir(file_root)
            print(f"目录中的文件: {files}")
        raise FileNotFoundError(f"找不到训练文件: {train_file_path}")

    if not os.path.exists(test_file_path):
        print(f"错误: 测试文件不存在: {test_file_path}")
        # 列出目录中的文件以便调试
        if os.path.exists(file_root):
            files = os.listdir(file_root)
            print(f"目录中的文件: {files}")
        raise FileNotFoundError(f"找不到测试文件: {test_file_path}")

    # 加载训练集
    train_dataset = ClassificationImageLoader(
        base_path=file_root,
        classification_file_name=train_file,
        dataset_source_path=dataset_source,
        transform=train_transform
    )

    # 加载测试集
    test_dataset = ClassificationImageLoader(
        base_path=file_root,
        classification_file_name=test_file,
        dataset_source_path=dataset_source,
        transform=test_transform
    )

    # 检查数据集是否为空
    if len(train_dataset) == 0:
        print("错误: 训练集为空")
        # 检查第一个样本路径
        if train_dataset.classifications:
            sample_path, sample_label = train_dataset.classifications[0]
            full_path = os.path.join(dataset_source, sample_path)
            print(f"示例路径: {sample_path}")
            print(f"完整路径: {full_path}")
            print(f"路径是否存在: {os.path.exists(full_path)}")
        raise ValueError("训练集为空，请检查文件路径和数据源路径")

    if len(test_dataset) == 0:
        raise ValueError("测试集为空，请检查文件路径和数据源路径")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    val_loader = test_loader  # DTD使用test_loader作为验证集

    print(f"DTD数据集加载完成 - 训练集: {len(train_dataset)}, 测试集: {len(test_dataset)}")
    return train_loader, val_loader, test_loader, num_classes


def _load_fmd_crossval(args, full_dataset, train_indices, val_indices, train_transform, test_transform):
    """加载FMD数据集（交叉验证模式）"""
    print("加载FMD数据集 - 交叉验证模式")

    # 创建训练和验证子集
    train_subset = Subset(full_dataset, train_indices)
    val_subset = Subset(full_dataset, val_indices)

    # 为子集设置不同的变换
    train_dataset = TransformDataset(train_subset, train_transform, full_dataset.dataset_path)
    val_dataset = TransformDataset(val_subset, test_transform, full_dataset.dataset_path)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset, batch_size=args.test_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    print(f"FMD交叉验证数据加载完成 - 训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}")
    return train_loader, val_loader


# 测试函数
def test_dataloader():
    """测试数据加载器"""

    class MockArgs:
        def __init__(self, dataset_name):
            self.dataset = dataset_name
            self.data_dir = './datasets'
            self.batch_size = 32
            self.test_batch_size = 16
            self.num_workers = 2
            self.fold = 1
            self.seed_val = 42

    print("=" * 50)
    print("数据加载器测试")
    print("=" * 50)

    # 测试FMD数据集
    print("\n测试FMD数据集:")
    try:
        args_fmd = MockArgs('fmd')
        # 首先获取完整数据集
        full_dataset, num_classes = get_full_dataset(args_fmd)
        print(f"✓ FMD数据集加载成功 - 总样本: {len(full_dataset)}, 类别数: {num_classes}")

        # 模拟交叉验证分割
        dataset_size = len(full_dataset)
        train_size = int(0.8 * dataset_size)
        train_indices = list(range(train_size))
        val_indices = list(range(train_size, dataset_size))

        # 使用交叉验证模式加载
        train_loader, val_loader = datasetloader(args_fmd, full_dataset, train_indices, val_indices)
        print(f"✓ FMD交叉验证加载成功 - 训练集: {len(train_loader.dataset)}, 验证集: {len(val_loader.dataset)}")
    except Exception as e:
        print(f"✗ FMD加载失败: {e}")
