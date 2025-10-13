import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.onnx.symbolic_opset9 import tensor

LOSS_REGISTRY = {
    "CrossEntropyLoss": nn.CrossEntropyLoss,
    "FocalLoss": None,  # 将在下面定义
    "None": None  # 无
}


class FocalLoss(nn.Module):
    def __init__(self, gamma=2., alpha=0.25):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss


LOSS_REGISTRY["FocalLoss"] = FocalLoss



def build_loss(enabled, name, config):
    """根据配置构建损失函数"""
    if enabled is False:
        return None

    loss_params = config.losses[name]['params'].copy() if name in config.losses else {}

    if name == "CrossEntropyLoss":
        # 1. 创建带权重的损失函数
        # weight_tensor = torch.tensor([1.0, 1.0])
        # 2. 将权重移至 CUDA 设备
        # weight_tensor = weight_tensor.cuda()
        loss = nn.CrossEntropyLoss()
        # loss = nn.BCEWithLogitsLoss()
    else:
        loss = LOSS_REGISTRY[name](**loss_params)

    return loss

class MultitaskLoss(nn.Module):
    """
    多任务损失函数，处理复发预测（分类）与结节长短径回归任务，可选对比或正则损失
    """

    def __init__(self, recurrence_weight=1.0, axis_weight=1.0, similarity_weight=0.5):
        """
        参数:
            recurrence_weight: 复发预测任务的权重
            axis_weight: 长短径回归任务的权重
            similarity_weight: 相似度/对比损失的权重
        """
        super().__init__()
        self.recurrence_weight = recurrence_weight
        self.axis_weight = axis_weight
        self.similarity_weight = similarity_weight

        # self.recurrence_criterion = nn.CrossEntropyLoss()
        self.recurrence_criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.05, 1.0, 1.0], device='cuda'))
        # self.recurrence_criterion = FocalLoss()
        self.axis_criterion = nn.MSELoss()  # 长短径回归用MSE

    def forward(self, recurrence_logits, axis_preds, recurrence_labels, axis_labels, similarity_loss):
        """
        计算多任务损失
        参数:
            recurrence_logits: 复发预测的输出 [batch_size, 2]
            axis_preds: 结节长短径预测 [batch_size, 2]
            similarity_loss: 跨模态相似度/对比损失
            recurrence_labels: 复发标签 [batch_size]
            axis_labels: 真实长短径 [batch_size, 2]
        """
        # 复发预测损失
        recurrence_loss = self.recurrence_criterion(recurrence_logits, recurrence_labels.long())

        # 长短径回归损失
        axis_loss = self.axis_criterion(axis_preds, axis_labels.float())

        # 总损失

        total_loss = (self.recurrence_weight * recurrence_loss +
                      self.axis_weight * axis_loss +
                      self.similarity_weight * similarity_loss)
        #
        # total_loss = recurrence_loss

        return total_loss, recurrence_loss, 0, similarity_loss