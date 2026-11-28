"""Dense, compact and matched nonlinear controls for signed-lag recognition."""

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .pose import (ArticulatedPoseEncoder, KinematicPoseEncoder, PoseEncoder,
                   SegmentPoseEncoder, TemporalAttentionPoseEncoder)
from .pose_baselines import (BidirectionalGRU, HandSTGCN, InceptionTimePose,
                             PoseTransformer, TemporalMLPMixer)
from .splines import bounded_basis, cubic_basis, symmetric_bank


@dataclass(frozen=True)
class PoseBranchConfig:
    kind: str
    width: int
    rank: int
    rich: bool
    stride: int = 1


@dataclass(frozen=True)
class ModelConfig:
    classes: int
    pose_dims: int
    lag_bins: int
    pairs: tuple[int, ...]
    hidden: int = 64
    basis: int = 8
    first_rank: int = 4
    second_rank: int = 3
    output_rank: int = 16
    pose_width: int = 48
    pose_rank: int = 40
    dropout: float = 0.15
    mode: str = "dense"
    symmetry: bool = True
    rich_pose: bool = True
    unsigned: bool = False
    pose_stride: int = 1
    pose_kind: str = "temporal"
    pose_views: int = 1
    pose_aux_kind: str | None = None
    pose_aux_width: int = 0
    pose_aux_rank: int = 0
    pose_aux_rich: bool | None = None
    pose_aux_stride: int = 0
    pose_extra_branches: tuple[PoseBranchConfig, ...] = ()
    pose_view_weights: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self):
        branches = tuple(PoseBranchConfig(**spec) if isinstance(spec, dict) else spec
                         for spec in self.pose_extra_branches)
        weights = tuple(tuple(row) for row in self.pose_view_weights)
        object.__setattr__(self, "pose_extra_branches", branches)
        object.__setattr__(self, "pose_view_weights", weights)

    def as_dict(self):
        return asdict(self)


class SignedLagKAN(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        classes = config.classes
        hidden = config.hidden
        edges = len(config.pairs)
        width = config.basis
        grid = torch.linspace(-1, 1, config.lag_bins)
        self.register_buffer("pair_index", torch.tensor(config.pairs, dtype=torch.long), persistent=False)
        self.register_buffer("lag_grid", grid, persistent=False)
        self.register_buffer("lag_basis", cubic_basis(grid, width), persistent=False)
        if config.mode != "pose":
            self.hidden_bias = nn.Parameter(torch.zeros(hidden))
            self.lag_bias = nn.Parameter(torch.zeros(classes))
        if config.mode == "dense":
            self.first = self._parameter((hidden, edges, width), 0.09)
            self.second = self._parameter((classes, hidden, width), 0.10)
        elif config.mode == "tiny":
            self.first_bank = self._parameter((config.first_rank, width), 0.55)
            self.first_mix = self._parameter((hidden, edges, config.first_rank), 0.23)
            self.second_bank = self._parameter((config.second_rank, width), 0.50)
            self.second_mix = self._parameter((config.output_rank, hidden, config.second_rank), 0.21)
            self.class_mix = self._parameter((classes, config.output_rank), 0.27)
        elif config.mode == "mlp":
            # The same projected lag distributions feed a conventional MLP.
            self.mlp = nn.Sequential(
                nn.Linear(edges * width, hidden),
                nn.GELU(),
                nn.Linear(hidden, config.output_rank),
                nn.GELU(),
                nn.Linear(config.output_rank, classes),
            )
        elif config.mode != "pose":
            raise ValueError(f"Unknown mode: {config.mode}")
        self.pose_extra = nn.ModuleList()
        if config.pose_width > 0:
            encoders = {"temporal": PoseEncoder, "temporal_attention": TemporalAttentionPoseEncoder,
                        "segments": SegmentPoseEncoder,
                        "articulated": ArticulatedPoseEncoder, "kinematic": KinematicPoseEncoder,
                        "gru": BidirectionalGRU, "transformer": PoseTransformer,
                        "hand_stgcn": HandSTGCN, "inceptiontime": InceptionTimePose,
                        "temporal_mixer": TemporalMLPMixer}
            arguments = (config.pose_dims, config.pose_width, config.pose_rank,
                         classes, config.dropout, config.rich_pose)
            self.pose_encoder = encoders[config.pose_kind](*arguments)
            self.pose_aux = None
            if config.pose_aux_kind:
                auxiliary = (config.pose_dims, config.pose_aux_width or config.pose_width,
                             config.pose_aux_rank or config.pose_rank, classes, config.dropout,
                             config.rich_pose if config.pose_aux_rich is None else config.pose_aux_rich)
                self.pose_aux = encoders[config.pose_aux_kind](*auxiliary)
            for spec in config.pose_extra_branches:
                self.pose_extra.append(encoders[spec.kind](
                    config.pose_dims, spec.width, spec.rank, classes, config.dropout, spec.rich))
        else:
            self.pose_encoder = None
            self.pose_aux = None
        strides = [config.pose_stride]
        if config.pose_aux_kind:
            strides.append(config.pose_aux_stride or config.pose_stride)
        strides.extend(spec.stride for spec in config.pose_extra_branches)
        if any(stride < 1 for stride in strides):
            raise ValueError("Pose encoder strides must be positive.")
        self.pose_strides = tuple(strides)
        weights = torch.tensor(config.pose_view_weights, dtype=torch.float32)
        if weights.numel() and (self.pose_encoder is None
                                or weights.shape != (len(strides), config.pose_views)
                                or not torch.isfinite(weights).all()
                                or (weights < 0).any()):
            raise ValueError("Provide one finite, nonnegative mix weight per encoder and pose view.")
        self.register_buffer("pose_weights", weights, persistent=False)

    @staticmethod
    def _parameter(shape, std):
        return nn.Parameter(torch.randn(*shape) * std)

    def first_coefficients(self):
        if self.config.mode == "dense":
            return self.first
        bank = self.first_bank
        if self.config.symmetry:
            bank = symmetric_bank(bank, (self.config.first_rank + 1) // 2)
        return self.first_mix @ bank

    def selected_lags(self, lag):
        return torch.index_select(lag, 1, self.pair_index)

    def project_lag(self, lag):
        if self.config.unsigned:
            lag = (lag + lag.flip(-1)) / 2
        return lag @ self.lag_basis

    def lag_hidden(self, selected_lag):
        coefficients = self.first_coefficients()
        pool = self.project_lag(selected_lag)
        return F.linear(pool.flatten(1), coefficients.flatten(1), self.hidden_bias)

    def lag_logits(self, hidden):
        basis = bounded_basis(hidden, self.config.basis)
        if self.config.mode == "dense":
            return F.linear(basis.flatten(1), self.second.flatten(1), self.lag_bias)
        features = F.linear(basis, self.second_bank)
        compact = F.linear(features.flatten(1), self.second_mix.flatten(1))
        return F.linear(compact, self.class_mix, self.lag_bias)

    def edge_curves(self):
        coefficients = self.first_coefficients()
        curves = coefficients @ self.lag_basis.T
        if self.config.unsigned:
            curves = (curves + curves.flip(-1)) / 2
        return curves

    def margin_coefficients(self, chosen, foil):
        if self.config.mode == "dense":
            return self.second[chosen] - self.second[foil]
        weights = self.class_mix[chosen] - self.class_mix[foil]
        mixtures = torch.einsum("bq,qhr->bhr", weights, self.second_mix)
        return mixtures @ self.second_bank

    def pose_branches(self):
        extra = tuple(self.pose_extra)
        return ((self.pose_encoder, *extra) if self.pose_aux is None
                else (self.pose_encoder, self.pose_aux, *extra))

    def pose_view_logits(self, pose, single_view=False):
        views = 1 if single_view else self.config.pose_views
        if pose.shape[1] % views:
            raise ValueError("Pose views must contain equal numbers of frames.")
        batch, frames, features = pose.shape
        pose = pose.reshape(batch * views, frames // views, features)
        scores = []
        for encoder, stride in zip(self.pose_branches(), self.pose_strides):
            samples = (F.avg_pool1d(pose.transpose(1, 2), stride, ceil_mode=True).transpose(1, 2)
                       if stride > 1 else pose)
            scores.append(encoder(samples).reshape(batch, views, -1))
        if not self.pose_weights.numel():
            return sum(scores[1:], scores[0])
        weights = self.pose_weights.sum(1, keepdim=True) if single_view else self.pose_weights
        return (torch.stack(scores) * weights[:, None, :, None] * views).sum(0)

    def pose_logits(self, pose, single_view=False):
        return self.pose_view_logits(pose, single_view).mean(1)

    def forward(self, lag, pose, return_parts=False, single_pose_view=False, return_pose_views=False):
        if self.config.mode == "pose":
            dynamic = pose.new_zeros((len(pose), self.config.classes))
        elif self.config.mode == "mlp":
            projected = self.project_lag(self.selected_lags(lag))
            dynamic = self.mlp(projected.flatten(1))
        else:
            dynamic = self.lag_logits(self.lag_hidden(self.selected_lags(lag)))
        views = (self.pose_view_logits(pose, single_view=single_pose_view)
                 if self.pose_encoder is not None else torch.zeros_like(dynamic)[:, None, :])
        static = views.mean(1)
        logits = static + dynamic
        if return_pose_views:
            return logits, dynamic, static, views
        return (logits, dynamic, static) if return_parts else logits
