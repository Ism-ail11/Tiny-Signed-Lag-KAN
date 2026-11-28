"""A compact temporal encoder for handshape, pose, and nonmanual cues."""

import torch
from torch import nn
from torch.nn import functional as F


class TemporalBlock(nn.Module):
    def __init__(self, channels, dilation, dropout):
        super().__init__()
        self.temporal = nn.Conv1d(
            channels, channels, kernel_size=5, padding=2 * dilation,
            dilation=dilation, groups=channels, bias=False,
        )
        self.mix = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = nn.BatchNorm1d(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(F.gelu(self.norm(self.mix(self.temporal(x)))))


class PoseEncoder(nn.Module):
    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        self.rich = rich
        inputs = dimensions * 2 if rich else dimensions
        self.input = nn.Sequential(
            nn.Conv1d(inputs, channels, 1, bias=False), nn.BatchNorm1d(channels), nn.GELU()
        )
        self.blocks = nn.Sequential(*[
            TemporalBlock(channels, dilation, dropout / 2)
            for dilation in ((1, 2, 4, 8) if rich else (1, 2, 4))
        ])
        self.project = nn.Sequential(
            nn.Linear(channels * (8 if rich else 6), rank),
            nn.LayerNorm(rank),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output = nn.Linear(rank, classes)

    def encode(self, x):
        if self.rich:
            velocity = torch.diff(x, dim=1, prepend=x[:, :1]) * 4
            x = torch.cat((x, velocity), dim=-1)
        return self.blocks(self.input(x.transpose(1, 2)))

    def embedding(self, x):
        x = self.encode(x)
        num_segments = 6 if self.rich else 4
        pooled = F.adaptive_avg_pool1d(x, num_segments).flatten(1)
        moments = (x.amax(-1), x.std(-1, unbiased=False))
        return self.project(torch.cat((pooled, *moments), dim=1))

    def forward(self, x):
        return self.output(self.embedding(x))


class TemporalAttentionPoseEncoder(PoseEncoder):
    """Combine local temporal convolutions with low-width attention across frames."""

    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__(dimensions, channels, rank, classes, dropout, rich)
        self.heads = 2
        self.head_width = max(1, channels // (2 * self.heads))
        width = self.heads * self.head_width
        self.context_norm = nn.LayerNorm(channels)
        self.context_in = nn.Linear(channels, 3 * width, bias=False)
        self.context_out = nn.Linear(width, channels, bias=False)
        nn.init.zeros_(self.context_out.weight)

    def encode(self, x):
        local = super().encode(x).transpose(1, 2)
        projected = self.context_in(self.context_norm(local))
        projected = projected.unflatten(-1, (3, self.heads, self.head_width))
        query, key, value = projected.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(query, key, value)
        context = context.transpose(1, 2).flatten(-2)
        return (local + self.context_out(context)).transpose(1, 2)


class SegmentPoseEncoder(nn.Module):
    """Factorized temporal segment encoder for large CPU benchmarks."""

    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        self.rich = rich
        self.token = nn.Sequential(nn.Linear(dimensions, channels), nn.LayerNorm(channels), nn.GELU())
        self.motion = nn.Linear(dimensions, channels, bias=False) if rich else None
        self.mix = nn.Sequential(
            nn.Linear(10 * channels, rank), nn.LayerNorm(rank),
            nn.GELU(), nn.Dropout(dropout),
        )
        self.output = nn.Linear(rank, classes)

    def forward(self, pose):
        x = self.token(pose)
        if self.motion is not None:
            velocity = torch.diff(pose, dim=1, prepend=pose[:, :1])
            x = x + self.motion(velocity)
        chunks = F.adaptive_avg_pool1d(x.transpose(1, 2), 8).flatten(1)
        pooled = torch.cat((chunks, x.mean(1), x.amax(1)), dim=-1)
        return self.output(self.mix(pooled))


class ArticulatedPoseEncoder(nn.Module):
    """Share a hand encoder and mix limb motion with body-relative position."""

    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__()
        if dimensions < 166:
            raise ValueError("The articulated encoder requires the common 166 pose features.")
        part = channels // 2
        self.hand = nn.Sequential(nn.Linear(75, part), nn.LayerNorm(part), nn.GELU())
        self.body = nn.Sequential(nn.Linear(dimensions - 138, part), nn.LayerNorm(part), nn.GELU())
        self.fuse = nn.Linear(part * 3, channels)
        self.temporal = nn.Conv1d(channels, channels, 5, padding=2, groups=channels)
        self.norm = nn.LayerNorm(channels)
        self.project = nn.Sequential(
            nn.Linear(channels * 10, rank), nn.LayerNorm(rank), nn.GELU(), nn.Dropout(dropout)
        )
        self.output = nn.Linear(rank, classes)

    def hand_shape(self, view):
        points = view[..., 3:63].reshape(*view.shape[:-1], 20, 3)
        # Palm-scale distances retain flexion evidence under hand rotations.
        tips = points[..., [3, 7, 11, 15, 19], :]
        roots = points[..., [0, 4, 8, 12, 16], :]
        flexion = (tips - roots).norm(dim=-1)
        spread = (tips[..., 0, :] - tips[..., 1, :]).norm(dim=-1, keepdim=True)
        return self.hand(torch.cat((view, flexion, spread), dim=-1))

    def forward(self, pose):
        upper = torch.cat((pose[..., :21], pose[..., 159:]), dim=-1)
        left, right = pose[..., 21:90], pose[..., 90:159]
        x = self.fuse(torch.cat((self.body(upper), self.hand_shape(left), self.hand_shape(right)), dim=-1))
        x = self.norm(x + self.temporal(x.transpose(1, 2)).transpose(1, 2))
        pooled = F.adaptive_avg_pool1d(x.transpose(1, 2), 8).flatten(1)
        summary = torch.cat((pooled, x.mean(1), x.amax(1)), dim=-1)
        return self.output(self.project(summary))


class KinematicPoseEncoder(ArticulatedPoseEncoder):
    """Encode finger articulation and short- and long-range pose motion."""

    def __init__(self, dimensions, channels, rank, classes, dropout, rich=False):
        super().__init__(dimensions, channels, rank, classes, dropout, rich)
        part = channels // 2
        self.register_buffer("tip_pairs", torch.triu_indices(5, 5, offset=1), persistent=False)
        self.hand_relations = nn.Sequential(
            nn.Linear(20, part), nn.LayerNorm(part), nn.GELU(), nn.Linear(part, part, bias=False)
        )
        self.motion = nn.Linear(channels, channels, bias=False)
        self.context = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False),
            nn.Conv1d(channels, channels, 1, bias=False),
        )
        self.attention = nn.Conv1d(channels, 1, 1)
        for weight in (self.hand_relations[-1].weight, self.motion.weight,
                       self.context[-1].weight, self.attention.weight, self.attention.bias):
            nn.init.zeros_(weight)

    def hand_shape(self, view):
        # Each uncropped hand block stores four joints per finger after the wrist.
        fingers = view[..., 3:63].reshape(*view.shape[:-1], 5, 4, 3)
        tips = fingers[..., -1, :]
        first, second = self.tip_pairs
        distances = (tips[..., first, :] - tips[..., second, :]).norm(dim=-1)
        bones = F.normalize(fingers.diff(dim=-2), dim=-1, eps=1e-4)
        bends = (bones[..., :-1, :] * bones[..., 1:, :]).sum(-1).flatten(-2)
        relations = self.hand_relations(torch.cat((distances, bends), dim=-1))
        return super().hand_shape(view) + relations * view[..., -1:]

    def forward(self, pose):
        upper = torch.cat((pose[..., :21], pose[..., 159:]), dim=-1)
        hands = pose[..., 21:159].unflatten(-1, (2, 69))
        shape = self.hand_shape(hands).flatten(-2)
        x = self.fuse(torch.cat((self.body(upper), shape), dim=-1))
        velocity = x.diff(dim=1, prepend=x[:, :1])
        sequence = x.transpose(1, 2)
        motion = self.temporal(sequence) + self.context(sequence)
        x = self.norm(x + self.motion(velocity) + motion.transpose(1, 2))
        sequence = x.transpose(1, 2)
        weight = 1 + 0.9 * self.attention(sequence).tanh()
        pooled = F.adaptive_avg_pool1d(sequence * weight, 8) / F.adaptive_avg_pool1d(weight, 8)
        summary = torch.cat((pooled.flatten(1), x.mean(1), x.amax(1)), dim=-1)
        return self.output(self.project(summary))
