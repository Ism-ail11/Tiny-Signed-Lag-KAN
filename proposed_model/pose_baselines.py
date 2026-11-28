"""Pose sequence encoders for the independent recognition baselines."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .pose import TemporalBlock


class BidirectionalGRU(nn.Module):
    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(dimensions, channels), nn.LayerNorm(channels), nn.GELU())
        self.recurrent = nn.GRU(channels, channels // 2, batch_first=True, bidirectional=True)
        self.output = nn.Sequential(
            nn.Linear(10 * channels, rank), nn.LayerNorm(rank), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(rank, classes),
        )

    def forward(self, pose):
        features, _ = self.recurrent(self.input(pose))
        pooled = F.adaptive_avg_pool1d(features.transpose(1, 2), 8).flatten(1)
        return self.output(torch.cat((pooled, features.mean(1), features.amax(1)), dim=-1))


class PoseTransformer(nn.Module):
    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        self.input = nn.Linear(dimensions, channels)
        frequencies = torch.exp(torch.arange(0, channels, 2) * (-math.log(10000) / channels))
        self.register_buffer("frequencies", frequencies, persistent=False)
        layer = nn.TransformerEncoderLayer(
            channels, 4, dim_feedforward=2 * channels, dropout=dropout / 2,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.output = nn.Sequential(
            nn.Linear(10 * channels, rank), nn.LayerNorm(rank), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(rank, classes),
        )

    def forward(self, pose):
        position = torch.linspace(0, 16, pose.shape[1], device=pose.device, dtype=pose.dtype)
        phase = position[:, None] * self.frequencies
        encoding = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)
        features = self.encoder(self.input(pose) + encoding)
        pooled = F.adaptive_avg_pool1d(features.transpose(1, 2), 8).flatten(1)
        return self.output(torch.cat((pooled, features.mean(1), features.amax(1)), dim=-1))


def with_velocity(pose):
    velocity = pose.diff(dim=1, prepend=pose[:, :1]) * 4
    return torch.cat((pose, velocity), dim=-1)


class InceptionBlock(nn.Module):
    def __init__(self, channels, dropout):
        super().__init__()
        bottleneck = channels // 2
        branch = channels // 4
        self.reduce = nn.Conv1d(channels, bottleneck, 1, bias=False)
        self.convs = nn.ModuleList(
            nn.Conv1d(bottleneck, branch, kernel, padding=kernel // 2, bias=False)
            for kernel in (5, 9, 17)
        )
        self.pool = nn.Conv1d(channels, channels - 3 * branch, 1, bias=False)
        self.norm = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        reduced = self.reduce(x)
        pooled = self.pool(F.max_pool1d(x, kernel_size=3, stride=1, padding=1))
        merged = torch.cat([conv(reduced) for conv in self.convs] + [pooled], dim=1)
        return x + self.dropout(F.gelu(self.norm(merged)))


class InceptionTimePose(nn.Module):
    """Single temporal classifier with parallel convolutional receptive fields."""

    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        self.rich = rich
        self.input = nn.Sequential(
            nn.Conv1d(dimensions * (2 if rich else 1), channels, 1, bias=False),
            nn.BatchNorm1d(channels), nn.GELU(),
        )
        self.blocks = nn.Sequential(InceptionBlock(channels, dropout / 2),
                                    InceptionBlock(channels, dropout / 2))
        self.output = nn.Sequential(
            nn.Linear(8 * channels, rank), nn.LayerNorm(rank), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(rank, classes),
        )

    def forward(self, pose):
        x = with_velocity(pose) if self.rich else pose
        x = self.blocks(self.input(x.transpose(1, 2)))
        segments = F.adaptive_avg_pool1d(x, 6).flatten(1)
        return self.output(torch.cat((segments, x.mean(-1), x.amax(-1)), dim=1))


class MixerBlock(nn.Module):
    def __init__(self, tokens, channels, dropout):
        super().__init__()
        self.time_norm = nn.LayerNorm(channels)
        self.time = nn.Sequential(nn.Linear(tokens, 2 * tokens), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(2 * tokens, tokens))
        self.channel_norm = nn.LayerNorm(channels)
        self.channel = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(),
                                     nn.Dropout(dropout), nn.Linear(2 * channels, channels))

    def forward(self, x):
        across_time = self.time(self.time_norm(x).transpose(1, 2)).transpose(1, 2)
        x = x + across_time
        return x + self.channel(self.channel_norm(x))


class TemporalMLPMixer(nn.Module):
    """Mix ordered temporal tokens and feature channels with separate MLPs."""

    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        self.tokens = 16
        self.rich = rich
        self.input = nn.Sequential(nn.Linear(dimensions * (2 if rich else 1), channels),
                                   nn.LayerNorm(channels), nn.GELU())
        self.blocks = nn.Sequential(MixerBlock(self.tokens, channels, dropout / 2),
                                    MixerBlock(self.tokens, channels, dropout / 2))
        self.output = nn.Sequential(
            nn.Linear(6 * channels, rank), nn.LayerNorm(rank), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(rank, classes),
        )

    def forward(self, pose):
        x = with_velocity(pose) if self.rich else pose
        sequence = F.adaptive_avg_pool1d(self.input(x).transpose(1, 2), self.tokens).transpose(1, 2)
        sequence = self.blocks(sequence)
        pooled = F.adaptive_avg_pool1d(sequence.transpose(1, 2), 4).flatten(1)
        return self.output(torch.cat((pooled, sequence.mean(1), sequence.amax(1)), dim=-1))


class HandSTGCN(nn.Module):
    """Aggregate hand-joint neighbors before temporal convolution of the pose sequence."""

    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        if dimensions < 166:
            raise ValueError("The hand graph requires the common landmark feature layout.")
        parents = torch.tensor([0] + [parent for start in (1, 5, 9, 13, 17)
                                       for parent in (0, start, start + 1, start + 2)])
        adjacency = torch.eye(21)
        joints = torch.arange(1, 21)
        adjacency[joints, parents[1:]] = 1
        adjacency[parents[1:], joints] = 1
        degree = adjacency.sum(1).rsqrt()
        self.register_buffer("adjacency", adjacency * degree[:, None] * degree[None, :], persistent=False)
        self.register_buffer("parents", parents, persistent=False)
        node_width = max(4, channels // 4)
        self.joints = nn.Linear(6, node_width)
        self.neighbors = nn.Linear(node_width, node_width, bias=False)
        self.joint_norm = nn.LayerNorm(node_width)
        self.hand = nn.Linear(6 * node_width + 4, node_width)
        self.body = nn.Linear(dimensions - 138, channels // 2)
        self.fuse = nn.Linear(2 * node_width + channels // 2, channels)
        self.temporal = nn.Sequential(*(TemporalBlock(channels, dilation, dropout / 2)
                                        for dilation in (1, 2, 4)))
        self.output = nn.Sequential(
            nn.Linear(8 * channels, rank), nn.LayerNorm(rank), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(rank, classes),
        )

    def forward(self, pose):
        hands = pose[..., 21:159].unflatten(-1, (2, 69))
        fingers = hands[..., 3:63].unflatten(-1, (20, 3))
        joints = torch.cat((torch.zeros_like(fingers[..., :1, :]), fingers), dim=-2)
        bones = joints - joints.index_select(-2, self.parents)
        features = F.gelu(self.joints(torch.cat((joints, bones), dim=-1)))
        messages = self.neighbors(self.adjacency @ features)
        features = F.gelu(self.joint_norm(features + messages))
        tips = features[..., [4, 8, 12, 16, 20], :].flatten(-2)
        observed = hands[..., -1:]
        shape = torch.cat((tips, features.mean(-2)), dim=-1) * observed
        hands = F.gelu(self.hand(torch.cat((shape, hands[..., :3], observed), dim=-1))).flatten(-2)
        body = F.gelu(self.body(torch.cat((pose[..., :21], pose[..., 159:]), dim=-1)))
        x = self.fuse(torch.cat((hands, body), dim=-1))
        x = self.temporal(x.transpose(1, 2))
        segments = F.adaptive_avg_pool1d(x, 6).flatten(1)
        return self.output(torch.cat((segments, x.mean(-1), x.amax(-1)), dim=1))
