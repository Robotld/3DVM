import csv
from typing import Union, List
from torch.utils.data import Dataset

class NoduleDataset(Dataset):
    """
    从CSV文件读取患者CT数据路径与相关信息，供MONAI字典式变换使用。
    """
    def __init__(self, csv_files: Union[str, List[str]], num_classes, transform=None):
        """
        参数:
            csv_files: 字符串列表，包含所有CSV文件路径，或者单个字符串路径
            num_classes: 分类数量
            transform: 数据转换操作 (MONAI 字典变换)
        """
        self.transform = transform
        self.samples = []
        self.patient_info = []  # 存储患者额外信息

        class_map2 = {'0': 1, '1': 1, '2': 1, '3': 0, '4': 0, 'IA': 1, 'AIS': 0, 'MIA': 0}  # 将浸润性作为正类-阳性    浸润前作为负类-阴性
        class_map3 = {'0', '1', '2'}

        # 处理 csv_files 可能来自 YAML 的情况
        if hasattr(csv_files, '__iter__') and not isinstance(csv_files, (str, bytes)):
            csv_files = list(csv_files)
        elif isinstance(csv_files, str):
            csv_files = [csv_files]

        print(f"处理CSV文件: {csv_files}")

        total_records = 0
        valid_records = 0

        # 遍历每个CSV文件路径
        for csv_file in csv_files:
            # 确保 csv_file 是字符串
            csv_file = str(csv_file)
            if not os.path.exists(csv_file):
                print(f"警告: CSV文件不存在 - {csv_file}")
                continue
            try:
                # 读取CSV文件
                df = pd.read_csv(csv_file)
                total_records += len(df)

                # 遍历每一行
                for _, row in df.iterrows():
                    # print(row)
                    # 确保路径列存在且不为空
                    if '路径' in row or "image_path" in row:
                        if not pd.isna(row['路径']):
                            file_path = row['路径']
                        elif "image_path" in row and not pd.isna(row['image_path']):
                            file_path = row['image_path']
                        else:
                            continue
                        # 检查文件是否存在
                        if not os.path.exists(file_path):
                            print(f"警告: 文件不存在 - {file_path}")
                            continue

                        # 获取类别标签
                        class_label = row['类别'] if '类别' in row else None

                        # 如果没有类别标签，尝试从路径中提取
                        if class_label is None:
                            # 从路径中提取类别文件夹名
                            path_parts = file_path.split(os.sep)
                            for part in path_parts:
                                if part in ['0', '1', '2', '3', '4', 'IA', 'AIS', 'MIA']:
                                    class_label = part
                                    break

                        if class_label is None:
                            print(f"警告: 无法确定类别 - {file_path}")
                            continue

                        # 根据分类数量调整标签
                        if num_classes == 1 or num_classes == 2:  # 2分类
                            if class_label in class_map2:
                                class_label = class_map2[class_label]
                            else:
                                print(f"警告: 无效的类别标签 '{class_label}' - {file_path}")
                                continue

                        elif num_classes == 3:
                            if class_label not in class_map3:  # 不读取这一类
                                continue

                        elif num_classes == 5:
                            try:
                                class_label = int(class_label)
                            except ValueError:
                                # 尝试转换文本类别到数字
                                if class_label == 'IA':
                                    class_label = 0  # 或相应的数字
                                elif class_label == 'AIS':
                                    class_label = 3  # 或相应的数字
                                elif class_label == 'MIA':
                                    class_label = 4  # 或相应的数字
                                else:
                                    print(f"警告: 无法转换类别标签 '{class_label}' - {file_path}")
                                    continue

                        # 收集患者信息
                        patient_info = {}
                        for key in ['性别', '年龄', '结节位置', '结节大小', '吸烟史', '类别']:
                            value = row.get(key)
                            patient_info[key] = value if pd.notna(value) else '未知'
                        # 添加样本和患者信息
                        self.samples.append((file_path, class_label))
                        self.patient_info.append(patient_info)
                        valid_records += 1

            except Exception as e:
                print(f"处理CSV文件时出错 {csv_file}: {str(e)}")

        print(f"处理记录总数: {total_records}")
        print(f"有效样本总数: {valid_records}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        # 注意：这里仅保存图像路径，而不是加载图像数据
        data_dict = {
            "image": img_path,
            "label": label,
            "patient_info": self.patient_info[idx]
        }

        # 如果定义了transform，则在data_dict上执行
        if self.transform:
            data_dict = self.transform(data_dict)

        # 返回经过变换后的图像路径、标签和患者信息
        return data_dict["image"], data_dict["label"]

    def get_patient_info(self, idx):
        """获取指定索引的患者信息"""
        return self.patient_info[idx]


from typing import Union, List
import os
import torch
import pandas as pd
from torch.utils.data import Dataset


class MultimodalRecurrenceDataset(Dataset):
    """
    多模态肺结节复发预测数据集
    结构化特征：性别、年龄、吸烟史（数字）、结节部位（数字）、结节大小（面积、长短径差值）、病理特征（贴壁、腺泡、微乳头、乳头、实体、筛孔）
    文本特征：病理报告、CT报告（分开处理）
    标签1：有无复发
    标签2：结节长短径（用于多任务模型联合预测）
    图像路径：3D结节nii.gz路径
    仅包含所有关键字段均非空的样本。
    """

    def __init__(self, csv_files: Union[str, List[str]], transform=None, text_tokenizer=None, max_length=512):
        self.transform = transform
        self.text_tokenizer = text_tokenizer
        self.max_length = max_length
        self.samples = []
        self.patient_info = []
        df_list = []
        for csv_path in csv_files:
            # 读取CSV
            df_list.append(pd.read_csv(csv_path))

        df = pd.concat(df_list, ignore_index=True)
        # 性别编码
        gender_map = {'男': 1, '女': 0}

        # 标签编码
        recurrence_map = {'有': 1, '是': 1, '无': 0, '否': 0, '0': 0, '1': 1}

        # 百分数转浮点数函数
        def parse_percentage(val):
            if pd.isnull(val):
                return None
            try:
                s = str(val).strip()
                if s.endswith('%'):
                    return float(s[:-1]) / 100.0
                else:
                    return float(s)
            except Exception:
                return None

        # 结节大小特征提取
        def parse_nodule_size(val):
            if pd.isnull(val):
                return None, None, None, None
            s = str(val).replace('×', '*').replace('X', '*').strip()
            nums = []
            for x in s.split('*'):
                x = x.strip()
                try:
                    nums.append(float(x) / 10.0)  # 转换为 cm
                except Exception:
                    pass
            if len(nums) == 0:
                return None, None, None, None
            if len(nums) == 1:
                long_axis = short_axis = nums[0]
            else:
                long_axis, short_axis = max(nums), min(nums)
            area = long_axis * short_axis
            diff = abs(long_axis - short_axis)
            return long_axis, short_axis, area, diff

        for idx, row in df.iterrows():
            gender = gender_map.get(str(row['性别']).strip(), None)
            age = None
            try:
                age = float(str(row['年龄']).replace('岁', '').strip())
            except Exception:
                pass
            # 吸烟史和结节部位直接读取数值
            smoke = None
            try:
                smoke = int(row['吸烟史'])
            except Exception:
                pass
            nodule_loc = None
            try:
                nodule_loc = int(row['结节位置'])
            except Exception:
                pass

            # 病理特征提取
            tibi = parse_percentage(row.get('贴壁', ''))
            xianbao = parse_percentage(row.get('腺泡', ''))
            weiru = parse_percentage(row.get('微乳头', ''))
            rutou = parse_percentage(row.get('乳头', ''))
            shiti = parse_percentage(row.get('实体', ''))
            surgical_procedure = int(row.get('手术方式（1肺叶切除，2肺段切除，3楔形切除）', ''))

            ct_number = str(row.get('CT号', ''))
            path_report = row.get('病理报告', '')
            ct_report = row.get('CT报告', '')

            # 拼接CT报告和病理报告
            report = f"{ct_report}\n{path_report}".strip()
            # report = f"{path_report}".strip()
            long_axis, short_axis, area, diff = parse_nodule_size(row.get('结节大小', ''))
            img_path = row.get('路径', '')
            label = int(row.get('预后三分类（1有复发，2低分化无复发，3其他）', '')) - 1

            fenhua = int(row.get('分化程度（1低，2中，3高）',  ''))
            fufa = int(row.get('复发', ''))

            # 跳过任何关键字段为空的情况
            if any([
                gender is None, age is None, smoke is None,
                nodule_loc is None, long_axis is None, short_axis is None, area is None, diff is None,
                tibi is None, xianbao is None, weiru is None, rutou is None, shiti is None,
                not img_path or pd.isnull(img_path),
                label is None
            ]):
                continue

            self.samples.append({
                "ct_number": ct_number,
                "gender": gender,
                "age": age,
                "smoke": smoke,
                "nodule_loc": nodule_loc,
                "surgical_procedure": surgical_procedure,
                "tiebi": tibi,
                "xianbao": xianbao,
                "weirutou": weiru,
                "rutou": rutou,
                "shiti": shiti,
                "long_axis": long_axis,
                "short_axis": short_axis,
                "area": area,
                "diff": diff,
                "path_report": str(path_report),
                "ct_report": str(ct_report),
                "report": report,  # 拼接后的文本
                "image_path": str(img_path),
                "label": label,
                'fenhua': fenhua,  # 分化程度
                'fufa': fufa,      # 是否复发
            })

        print(f"数据集加载完毕，有效样本数：{len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        demographic = torch.tensor([
            sample["gender"],
            sample["age"],
            sample["smoke"],
            sample["nodule_loc"],
            sample["tiebi"],
            sample["xianbao"],
            sample["weirutou"],
            sample["rutou"],
            sample["shiti"],
            sample["surgical_procedure"],
        ], dtype=torch.float32)

        # 文本特征分别处理
        text_inputs = {}
        if self.text_tokenizer:
            # 拼接后的报告
            report_encoding = self.text_tokenizer(
                sample["report"],
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            text_inputs = {k: v.squeeze(0) for k, v in report_encoding.items()}

        # label1: 复发标签 (分类)
        # label2: 结节长短径 (回归)
        nodule_axis_label = torch.tensor([sample["long_axis"], sample["short_axis"]], dtype=torch.float32)

        data = {
            "ct_number": sample["ct_number"],
            "demographic": demographic,
            "text": text_inputs,
            "label": sample["label"],  # 复发标签
            "nodule_axis_label": nodule_axis_label,  # 长短径标签
            "image": sample["image_path"],
            "raw_report":sample["report"]
        }

        if self.transform and data["image"] is not None:
            image_dict = {"image": data["image"], "label": data["label"]}
            transformed = self.transform(image_dict)
            data["image"] = transformed["image"]

        return data
    def get_patient_info(self, idx):
        """获取指定索引的患者信息"""
        return self.patient_info[idx]