from collections import Counter, defaultdict
import numpy as np
from monai.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Subset, Dataset
from .balanced_sampler import BalancedBatchSampler


class TransformDataset(Dataset):
    """应用MONAI转换的数据集包装器"""

    def __init__(self, dataset, transform=None, labels=None):
        self.dataset = dataset
        self.transform = transform
        self.labels = labels  # 预计算的标签数据

        # 复制原数据集属性
        if hasattr(dataset, '_data_counter'):
            self._data_counter = dataset._data_counter

        # 复制原数据集的patient_info
        self.has_patient_info = hasattr(dataset.dataset, 'patient_info')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img_path, label = self.dataset[idx]
        if not self.transform:
            return img_path, label

        # 应用MONAI转换
        transformed = self.transform({"image": img_path, "label": label})
        return transformed["image"], transformed["label"]

    def get_patient_info(self, idx):
        """获取指定索引的患者信息"""
        if self.has_patient_info and hasattr(self.dataset, 'dataset') and hasattr(self.dataset.dataset,
                                                                                  'get_patient_info'):
            # 获取原始索引
            original_idx = self.dataset.indices[idx]
            return self.dataset.dataset.get_patient_info(original_idx)
        return None


def _print_fold_stats(fold, train_labels, val_labels):
    """打印当前折的类别统计"""
    train_counts = Counter(train_labels)
    val_counts = Counter(val_labels)

    print(f"\n------- 第 {fold + 1} 折的类别分布 -------")
    print("训练集:")
    for label, count in sorted(train_counts.items()):
        percentage = count / len(train_labels) * 100
        print(f"  类别 {label}: {count} 个样本 ({percentage:.2f}%)")

    print("验证集:")
    for label, count in sorted(val_counts.items()):
        percentage = count / len(val_labels) * 100
        print(f"  类别 {label}: {count} 个样本 ({percentage:.2f}%)")
    print("-----------------------------------\n")


def _print_patient_info_stats(train_ds, val_ds, train_idx, val_idx):
    """打印患者信息统计"""
    # 收集训练集信息
    train_gender = defaultdict(int)
    train_age_groups = defaultdict(int)
    train_nodule_location = defaultdict(int)
    train_nodule_size = defaultdict(int)
    train_smoking = defaultdict(int)
    train_nodule_type = defaultdict(int)
    # 收集验证集信息
    val_gender = defaultdict(int)
    val_age_groups = defaultdict(int)
    val_nodule_location = defaultdict(int)
    val_nodule_size = defaultdict(int)
    val_smoking = defaultdict(int)
    val_nodule_type = defaultdict(int)

    # 处理训练集
    for i, idx in enumerate(train_idx):
        info = train_ds.get_patient_info(i)
        if info:
            train_gender[info['性别']] += 1

            # 处理年龄信息，转换为年龄段
            age = info['年龄']
            age_value = int(str(age).replace('岁', ''))
            if age_value < 30:
                age_group = '<30岁'
            elif age_value < 40:
                age_group = '30-39岁'
            elif age_value < 50:
                age_group = '40-49岁'
            elif age_value < 60:
                age_group = '50-59岁'
            elif age_value < 70:
                age_group = '60-69岁'
            else:
                age_group = '≥70岁'
            train_age_groups[age_group] += 1

            train_nodule_location[int(info['结节位置'])] += 1
            # 使用字典记录分组统计
            smoke = info['吸烟史']
            if smoke != "未知":
                train_smoking[str(int(info['吸烟史']))] += 1
            else:
                train_smoking["未知"] += 1

            nodule_size = str(info['结节大小'])
            max_diameter = 0
            if '*' in nodule_size:
                # 处理像 "20*16*21" 或 "10*12" 这样的格式
                diameters = [float(x) for x in nodule_size.split('*')]
                max_diameter = max(diameters)
            else:
                # 处理单一数值如 "20"
                if nodule_size:
                    try:
                        max_diameter = float(nodule_size)
                    except:
                        # print("未知格式:", info)
                        max_diameter = 8

            # 按最大径分组
            if max_diameter < 5:
                size_group = '<5mm'
            elif max_diameter < 10:
                size_group = '5-9mm'
            elif max_diameter < 20:
                size_group = '10-19mm'
            elif max_diameter < 30:
                size_group = '20-29mm'
            else:
                size_group = '≥30mm'
            train_nodule_size[size_group] += 1

            train_nodule_type[info['类别']] += 1
    # 处理验证集
    for i, idx in enumerate(val_idx):
        info = val_ds.get_patient_info(i)
        if info:
            val_gender[info['性别']] += 1

            # 处理年龄信息
            age = info['年龄']
            age_value = int(str(age).replace('岁', ''))
            if age_value < 30:
                age_group = '<30岁'
            elif age_value < 40:
                age_group = '30-39岁'
            elif age_value < 50:
                age_group = '40-49岁'
            elif age_value < 60:
                age_group = '50-59岁'
            elif age_value < 70:
                age_group = '60-69岁'
            else:
                age_group = '≥70岁'
            val_age_groups[age_group] += 1
            val_nodule_location[int(info['结节位置'])] += 1

            nodule_size = str(info['结节大小'])
            max_diameter = 0
            if '*' in nodule_size:
                # 处理像 "20*16*21" 或 "10*12" 这样的格式
                diameters = [float(x) for x in nodule_size.split('*')]
                max_diameter = max(diameters)
            else:
                # 处理单一数值如 "20"
                if nodule_size:
                    try:
                        max_diameter = float(nodule_size)
                    except:
                        # print("未知格式:", nodule_size)
                        max_diameter = 8

            # 按最大径分组
            if max_diameter < 5:
                size_group = '<5mm'
            elif max_diameter < 10:
                size_group = '5-9mm'
            elif max_diameter < 20:
                size_group = '10-19mm'
            elif max_diameter < 30:
                size_group = '20-29mm'
            else:
                size_group = '≥30mm'

            # 使用字典记录分组统计
            val_nodule_size[size_group] += 1
            smoke = info['吸烟史']
            if smoke != "未知":
                val_smoking[str(int(info['吸烟史']))] += 1
            else:
                val_smoking["未知"] += 1

            val_nodule_type[info['类别']] += 1
    # 打印统计信息
    print("\n------- 患者信息统计 -------")

    print("\n类别分布:")
    print("  训练集:")
    for nodule_type, count in sorted(train_nodule_type.items()):
        percentage = count / sum(train_nodule_type.values()) * 100
        print(f"    {nodule_type}: {count} ({percentage:.2f}%)")
    print("  验证集:")
    for nodule_type, count in sorted(val_nodule_type.items()):
        percentage = count / sum(val_nodule_type.values()) * 100
        print(f"    {nodule_type}: {count} ({percentage:.2f}%)")

    print("\n性别分布:")
    print("  训练集:")
    for gender, count in sorted(train_gender.items()):
        percentage = count / sum(train_gender.values()) * 100
        print(f"    {gender}: {count} ({percentage:.2f}%)")
    print("  验证集:")
    for gender, count in sorted(val_gender.items()):
        percentage = count / sum(val_gender.values()) * 100
        print(f"    {gender}: {count} ({percentage:.2f}%)")

    print("\n年龄分布:")
    print("  训练集:")
    for age_group, count in sorted(train_age_groups.items()):
        percentage = count / sum(train_age_groups.values()) * 100
        print(f"    {age_group}: {count} ({percentage:.2f}%)")
    print("  验证集:")
    for age_group, count in sorted(val_age_groups.items()):
        percentage = count / sum(val_age_groups.values()) * 100
        print(f"    {age_group}: {count} ({percentage:.2f}%)")

    print("\n结节位置分布:")
    print("  训练集:")
    for location, count in sorted(train_nodule_location.items()):
        percentage = count / sum(train_nodule_location.values()) * 100
        print(f"    {location}: {count} ({percentage:.2f}%)")
    print("  验证集:")
    for location, count in sorted(val_nodule_location.items()):
        percentage = count / sum(val_nodule_location.values()) * 100
        print(f"    {location}: {count} ({percentage:.2f}%)")

    print("\n结节大小分布:")
    print("  训练集:")
    for size, count in sorted(train_nodule_size.items()):
        percentage = count / sum(train_nodule_size.values()) * 100
        print(f"    {size}: {count} ({percentage:.2f}%)")
    print("  验证集:")
    for size, count in sorted(val_nodule_size.items()):
        percentage = count / sum(val_nodule_size.values()) * 100
        print(f"    {size}: {count} ({percentage:.2f}%)")

    print("\n吸烟史分布:")
    print("  训练集:")
    for smoking, count in sorted(train_smoking.items()):
        percentage = count / sum(train_smoking.values()) * 100
        print(f"    {smoking}: {count} ({percentage:.2f}%)")
    print("  验证集:")
    for smoking, count in sorted(val_smoking.items()):
        percentage = count / sum(val_smoking.values()) * 100
        print(f"    {smoking}: {count} ({percentage:.2f}%)")


    print("----------------------------\n")


def _print_sampler_stats(sampler):
    """打印采样器配置"""
    print("\n------- Batch采样配置 -------")
    print(f'批次数量: {len(sampler)}')
    print(f"批次大小: {sampler.batch_size}")
    print(f"类别数量: {sampler.n_classes}")
    print(f"每个类别的样本数: {sampler.samples_per_class}")
    for label, indices in sampler.class_indices.items():
        print(f"类别 {label}: 共有 {len(indices)} 个样本")
    print("---------------------------\n")


class CrossValidator:
    """K折交叉验证管理器"""

    def __init__(self, dataset, config):
        self.dataset = dataset
        self.cfg_cv = config.cross_validation
        self.cfg_train = config.training

        # 提取并缓存所有标签
        self.all_labels = np.array([label for _, label in dataset])

        # 打印数据集统计
        counts = Counter(self.all_labels)
        total = len(self.all_labels)

        print("\n------- 数据集类别分布 -------")
        for label, count in sorted(counts.items()):
            print(f"类别 {label}: {count}个样本 ({count / total * 100:.2f}%)")
        print("----------------------------\n")

        # 初始化分层K折
        self.skf = StratifiedKFold(
            n_splits=self.cfg_cv["n_splits"],
            shuffle=self.cfg_cv["shuffle"],
            random_state=self.cfg_train["random_seed"]
        )

        # 预计算所有分割，避免重复计算
        self.splits = list(self.skf.split(np.zeros(len(self.all_labels)), self.all_labels))

    def get_folds(self, train_transforms=None, val_transforms=None):
        """
       生成交叉验证的折，并应用适当的变换
       参数:
           train_transforms: 训练集使用的变换
           val_transforms: 验证集使用的变换
        """
        for fold, (train_idx, val_idx) in enumerate(self.splits):
            # 获取当前折的标签数据
            train_labels = self.all_labels[train_idx]
            val_labels = self.all_labels[val_idx]

            # 创建包含变换的训练集和验证集
            train_ds = TransformDataset(Subset(self.dataset, train_idx), train_transforms)
            val_ds = TransformDataset(Subset(self.dataset, val_idx), val_transforms)

            # 打印当前折的类别分布
            _print_fold_stats(fold, train_labels, val_labels)

            # 打印患者信息统计
            if hasattr(self.dataset, 'patient_info'):
                _print_patient_info_stats(train_ds, val_ds, train_idx, val_idx)

            # 创建平衡采样器，传递预计算的标签
            sampler = BalancedBatchSampler(
                train_ds,
                self.cfg_train["batch_size"],
                labels=train_labels,
                indices=train_idx
            )

            # 打印批次采样配置
            _print_sampler_stats(sampler)

            # 创建数据加载器
            train_loader = DataLoader(
                train_ds,
                batch_sampler=sampler,
                num_workers=self.cfg_train["num_workers"],
                pin_memory=True,
                persistent_workers=bool(self.cfg_train["num_workers"] > 0)
            )

            val_loader = DataLoader(
                val_ds,
                batch_size=self.cfg_train["batch_size"],
                num_workers=self.cfg_train["num_workers"],
                pin_memory=True,
                persistent_workers=bool(self.cfg_train["num_workers"] > 0)
            )

            # 获取训练集标签分布
            train_counter = Counter(train_labels)

            yield fold, train_loader, val_loader, train_counter