from typing import Optional, Tuple, Union, Dict
import math
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, groups=1,
                 padding=None, use_norm=True, use_act=True):
        super().__init__()
        block = []
        padding = padding or kernel_size // 2
        block.append(nn.Conv1d(
            in_channel, out_channel, kernel_size, stride, padding=padding, groups=groups, bias=False
        ))
        if use_norm:
            block.append(nn.BatchNorm1d(out_channel))
        if use_act:
            block.append(nn.GELU())

        self.block = nn.Sequential(*block)

    def forward(self, x):
        return self.block(x)

class TSDG(nn.Module):

    def __init__(self, channels, kernels=(3, 5, 9), reduction=4):
        super().__init__()
        self.kernels = kernels
        hidden = max(channels // reduction, 8)

        # Multi-scale trend weights
        self.scale_score = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, hidden, 1, bias=True),
            nn.GELU(),
            nn.Conv1d(hidden, len(kernels) * channels, 1, bias=True)
        )

        # Three-way fusion
        self.fuse = nn.Sequential(
            nn.Conv1d(channels * 3, channels, 1, bias=False),  # 输入改为 3*C
            nn.BatchNorm1d(channels),
            nn.GELU()
        )

        # Temporal gating to highlight impulse locations
        self.temporal_gate = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=7, padding=3,
                      groups=channels, bias=False),
            nn.Conv1d(channels, channels, 1, bias=True),
            nn.Sigmoid()
        )

        # High-frequency protection branch
        self.high_conv = nn.Conv1d(channels, channels, kernel_size=3,
                                   padding=1, groups=channels, bias=False)

        # Residual scaling: initialized to 0.1
        self.gamma = nn.Parameter(torch.tensor(0.1))
        # High-frequency branch weights
        self.beta = nn.Parameter(torch.tensor(0.5))

    def moving_avg(self, x, k):
        pad = k // 2
        x_pad = F.pad(x, (pad, pad), mode='reflect')
        return F.avg_pool1d(x_pad, kernel_size=k, stride=1)

    def forward(self, x):
        B, C, L = x.shape

        trends = []
        for k in self.kernels:
            trends.append(self.moving_avg(x, k))
        trends = torch.stack(trends, dim=1)  # [B, K, C, L]

        score = self.scale_score(x)  # [B, K*C, 1]
        score = score.view(B, len(self.kernels), C, 1)
        weight = torch.softmax(score, dim=1)

        trend = (trends * weight).sum(dim=1)  # [B, C, L]
        seasonal = x - trend

        y = torch.cat([x, seasonal, trend], dim=1)  # [B, 2*C, L]
        y = self.fuse(y)  # [B, C, L]
        y = y * self.temporal_gate(y)

        smooth = self.high_conv(x)
        high = x - smooth

        return x + self.gamma * y + self.beta * high


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super(LayerNorm, self).__init__()
        self.layernorm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x.transpose(-1, -2)
        x = self.layernorm(x)
        return x.transpose(-1, -2)


class Add(nn.Module):
    def __init__(self, epsilon=1e-12):
        super(Add, self).__init__()
        self.epsilon = epsilon
        self.w = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.w_relu = nn.ReLU()

    def forward(self, x):
        w = self.w_relu(self.w)
        weight = w / (torch.sum(w, dim=0) + self.epsilon)

        return weight[0] * x[0] + weight[1] * x[1]


class Embedding(nn.Module):
    """
    Branch 1: PW 1x1 + stride (local transient).
    Branch 2: DW dilated conv k=5, d=2 (medium-scale).
    Branch 3: DW dilated conv k=7, d=3 (long-range periodicity).
    Branch 4: DW large kernel (smooth / anti-noise), default k=15 (use 31 for wider context).
    Padding is chosen so branch output lengths match the original LFEL downsampling.
    """

    def __init__(self, d_in, d_out, stride=2, n=4, wide_kernel: int = 15):
        super(Embedding, self).__init__()
        d_hidden = d_out // n
        if n != 4:
            raise ValueError("Embedding expects n=4 branches for SMC-LAMTCNN design.")
        self.conv1 = nn.Conv1d(d_in, d_hidden, 1, 1, bias=False)
        # Branch 1: pointwise, stride for downsampling
        self.branch1 = nn.Conv1d(d_hidden, d_hidden, 1, stride, padding=0, bias=False)
        # Branch 2: depthwise dilated k=5, d=2
        pad2 = 2 * (5 - 1) // 2
        self.branch2 = nn.Conv1d(
            d_hidden, d_hidden, 5, stride, padding=pad2, dilation=2,
            groups=d_hidden, bias=False,
        )
        # Branch 3: depthwise dilated k=7, d=3
        pad3 = 3 * (7 - 1) // 2
        self.branch3 = nn.Conv1d(
            d_hidden, d_hidden, 7, stride, padding=pad3, dilation=3,
            groups=d_hidden, bias=False,
        )
        # Branch 4: depthwise wide kernel
        if wide_kernel < 3 or wide_kernel % 2 == 0:
            raise ValueError("wide_kernel must be an odd integer >= 3.")
        pad_w = (wide_kernel - 1) // 2
        self.branch4 = nn.Conv1d(
            d_hidden, d_hidden, wide_kernel, stride, padding=pad_w, dilation=1,
            groups=d_hidden, bias=False,
        )
        self.fuse = nn.Conv1d(d_out, d_out, 1, 1, bias=False)
        self.act_bn = nn.Sequential(
            nn.BatchNorm1d(d_out), nn.GELU())

    def forward(self, x):
        x = self.conv1(x)
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        x = torch.cat([b1, b2, b3, b4], dim=1)
        x = self.fuse(x)
        return self.act_bn(x)


class AxialBroadcastAttention(nn.Module):
    def __init__(self,
                 dim,
                 proj_drop=0.,
                 attn_drop=0.,
                 qkv_bias=True,
                 kernel_size=3,
                 padding_mode='replicate'
                 ):
        super().__init__()
        self.dim = dim

        self.q_conv = nn.Conv1d(dim, 1, kernel_size=kernel_size,
                                padding=kernel_size // 2, bias=qkv_bias)
        self.k_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size,
                                padding=kernel_size // 2, bias=qkv_bias, groups=dim)
        self.v_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size,
                                padding=kernel_size // 2, bias=qkv_bias, groups=dim)

        self.attn_dropout = nn.Dropout(p=attn_drop)

        self.proj = nn.Conv1d(dim, dim, kernel_size=1, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):

        # Query: [B, 1, N]
        query = self.q_conv(x)  # [B, 1, N]

        # Key: [B, C, N]
        key = self.k_conv(x)  # [B, C, N]

        # Value: [B, C, N]
        value = self.v_conv(x)  # [B, C, N]

        context_scores = F.softmax(query, dim=-1)  # [B, 1, N]
        context_scores = self.attn_dropout(context_scores)

        # [B, C, N] x [B, 1, N] -> [B, C, N]
        context_vector = key * context_scores
        # [B, C, N] --> [B, C, 1]
        context_vector = torch.sum(context_vector, dim=-1, keepdim=True)

        # [B, C, N] * [B, C, 1] --> [B, C, N]
        out = F.relu(value) * context_vector.expand_as(value)

        out = self.proj_drop(out)
        return out


class BA_FFN_Block(nn.Module):
    def __init__(self,
                 dim,
                 ffn_dim,
                 drop=0.,
                 attn_drop=0.,
                 attn_kernel=3
                 ):
        super().__init__()

        self.norm1 = LayerNorm(dim)
        self.add1 = Add()

        self.attn = AxialBroadcastAttention(dim=dim,
                                            attn_drop=attn_drop,
                                            proj_drop=drop,
                                            qkv_bias=True,  # 保持与原代码一致
                                            kernel_size=attn_kernel)  # 新增：轴向卷积核大小

        self.norm2 = LayerNorm(dim)
        self.add2 = Add()
        self.ffn = nn.Sequential(
            nn.Conv1d(dim, ffn_dim, 1, 1, bias=True),
            nn.GELU(),
            nn.Dropout(p=drop),
            nn.Conv1d(ffn_dim, dim, 1, 1, bias=True),
            nn.Dropout(p=drop)
        )

    def forward(self, x):
        x = self.add1([self.attn(self.norm1(x)), x])
        x = self.add2([self.ffn(self.norm2(x)), x])
        return x


class LFEL(nn.Module):
    def __init__(self, d_in, d_out, drop, wide_kernel: int = 15, attn_kernel: int = 3):
        super(LFEL, self).__init__()

        self.embed = Embedding(d_in, d_out, stride=2, n=4, wide_kernel=wide_kernel)
        self.block = BA_FFN_Block(dim=d_out,
                                  ffn_dim=d_out // 4,
                                  drop=drop,
                                  attn_drop=drop,
                                  attn_kernel=attn_kernel)

    def forward(self, x):
        x = self.embed(x)
        return self.block(x)


class TSANet(nn.Module):
    def __init__(self, args, in_channel, out_channel, drop=0.1, dim=32,
                 wide_kernels: Tuple[int, int, int] = (15, 15, 15)):
        super(TSANet, self).__init__()
        if hasattr(args, 'wide_kernels') and args.wide_kernels is not None:
            wide_kernels = args.wide_kernels

        self.in_layer = nn.Sequential(
            nn.AvgPool1d(2, 2),
            ConvBNReLU(in_channel, dim, kernel_size=15, stride=2)
        )

        tsdg_kernels = (3, 5, 9)
        self.tsdg = TSDG(channels=dim, kernels=tsdg_kernels, reduction=4)

        w1, w2, w3 = wide_kernels
        self.LFELs = nn.Sequential(
            LFEL(dim, 2 * dim, drop, wide_kernel=w1, attn_kernel=3),
            LFEL(2 * dim, 4 * dim, drop, wide_kernel=w2, attn_kernel=5),
            LFEL(4 * dim, 8 * dim, drop, wide_kernel=w3, attn_kernel=7),
            nn.AdaptiveAvgPool1d(1)
        )

        self.out_layer = nn.Linear(8 * dim, out_channel)

    def forward(self, x, return_feat=False):
        x = self.in_layer(x)
        x = self.tsdg(x)
        x = self.LFELs(x)
        feat = x.squeeze(-1)  # [B, C]
        logits = self.out_layer(feat)  # [B, num_classes]
        return logits
