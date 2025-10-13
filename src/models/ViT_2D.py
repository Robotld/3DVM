import torch
import torch.nn as nn
import timm
from timm.models import VisionTransformer
from transformers import Dinov2ForImageClassification
import numpy as np
import matplotlib.pyplot as plt


class ViT2D(VisionTransformer):
    def __init__(self,
                 num_classes=5,
                 dim=384,
                 depth=4,
                 heads=8,
                 mlp_dim=512,
                 dropout=0.2,
                 emb_dropout=0.1,
                 patch_size=16,
                 crop_size=None,
                 image_size=224,
                 in_chans=1,
                 pool='max',
                 cpt_num = 0,
                 mlp_num = 128,
                 use_2d_pos_embed=False):
        super().__init__(img_size=image_size, patch_size=patch_size, in_chans=in_chans,
                         num_classes=num_classes, embed_dim=dim, depth=depth, num_heads=heads)

        if crop_size:
            image_size = crop_size[0]

        # 计算2D补丁数量
        patch_dim = patch_size
        num_patches = (image_size // patch_dim) ** 2
        patch_size_2d = (patch_dim, patch_dim)
        self.num_patches = num_patches

        # 创建2D补丁嵌入
        self.patch_embedding = nn.Conv2d(in_chans, dim,
                                         kernel_size=patch_size_2d,
                                         stride=patch_size_2d)

        # 保留原始位置编码用于备选
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))

        # 添加类别令牌
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)

        mlp_input_dim = dim  # CLS token + pooled tokens

        # 创建MLP分类头
        self.mlp_head = nn.Sequential(
            nn.Linear(mlp_input_dim, num_classes)
        )


    def forward(self, x):
        """
        前向传播
        参数:
            x: 输入张量，形状为(batch_size, channels, height, width, deep)
        """
        x = x[:, :, :, :, 10]
        x = self.patch_embedding(x)
        batch_size = x.shape[0]

        # 展平补丁并转置为序列形式
        x = x.flatten(2).transpose(1, 2)  # (batch_size, num_patches, dim)

        # 添加分类令牌
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embedding
        x = self.dropout(x)
        x = self.blocks(x)  # (batch_size, num_patches + 1, dim)

        # 提取分类令牌和补丁令牌
        cls_token_out = x[:, 0]  # (batch_size, dim)

        # 最终分类头
        out = self.mlp_head(cls_token_out)
        return out, x, None, 0

    def load_pretrained_dino(self, path):
        """加载预训练的DINOv2权重"""
        try:
            basic_model = Dinov2ForImageClassification.from_pretrained(
                path,
                num_labels=self.num_classes,
                ignore_mismatched_sizes=True
            )
            self.load_state_dict(basic_model.state_dict(), strict=False)
            print("成功加载DINOv2预训练权重")
        except Exception as e:
            print(f"加载预训练权重失败: {str(e)}")