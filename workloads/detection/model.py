"""Reparameterized multi-branch training and Shared-Split-Selector Omni-32 deploy graphs."""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from blazeface.config import DetectorConfig
from blazeface.types import FIELDS_PER_CELL, HeadProfile, OMNI_FIELDS_PER_CELL

__all__: tuple[str, ...] = (
    "DeployBlazeDetector",
    "PerceptionHead",
    "ProjectedBiPafpn",
    "RepBlazeDetector",
    "RepConvBlock",
    "TrainForwardOutput",
    "build_detector",
    "scale_feature_gradient",
)


def scale_feature_gradient(features: torch.Tensor, scale: float) -> torch.Tensor:
    """Scale backward gradient flowing into backbone/neck while preserving `1.0x` head gradient.

    Args:
        features: Neck feature tensor entering the One-to-One prediction head.
        scale: Multiplier in `[0.0, 1.0]` (`0.0` = full YOLOv10-style detach isolation).

    Returns:
        Forward-identical tensor with scaled backward gradient wrt `features`.
    """
    detached = features.detach()
    if scale == 0.0:
        return detached
    return detached + float(scale) * (features - detached)


_Producer = nn.Conv2d | tuple[nn.Conv2d, nn.Conv2d] | None


def _duplicated_suffix(producer: _Producer, width: int) -> int:
    """Only combine channels proven identical at the preceding activation."""
    if producer is None:
        return 0
    # A feature sum preserves a clone pair only if both branches prove it.
    # ReLU and nearest upsampling preserve equality channel by channel.
    inputs = producer if isinstance(producer, tuple) else (producer,)
    for count in (16, 8):
        if 2 * count <= width and all(
            op.out_channels == width and op.bias is not None
            and torch.equal(op.weight[:count], op.weight[-count:])
            and torch.equal(op.bias[:count], op.bias[-count:]) for op in inputs
        ):
            return count
    return 0


def _combine_inputs(weight: torch.Tensor, copies: int) -> torch.Tensor:
    """Preserve dense shapes and reconstruct the original producer order."""
    if not copies:
        return weight
    result = weight.clone()
    result[:, :copies].add_(result[:, -copies:])
    result[:, -copies:].zero_()
    return result


def _fuse_conv_bn(
    conv: nn.Conv2d, bn: nn.BatchNorm2d, copies: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight.detach().to(device="cpu", dtype=torch.float32)
    # Reconstruct the unscaled kernel before BN multiplication.
    w = _combine_inputs(w, copies)
    if bn.running_mean is None or bn.running_var is None:
        raise RuntimeError("BatchNorm2d requires track_running_stats=True for folding")
    mean = bn.running_mean.detach().to(device="cpu", dtype=torch.float32)
    var = bn.running_var.detach().to(device="cpu", dtype=torch.float32)
    gamma = bn.weight.detach().to(device="cpu", dtype=torch.float32)
    beta = bn.bias.detach().to(device="cpu", dtype=torch.float32)
    scale = gamma / torch.sqrt(var + bn.eps)
    fused_w = w * scale.reshape(-1, 1, 1, 1)
    if conv.bias is not None:
        b = conv.bias.detach().to(device="cpu", dtype=torch.float32)
    else:
        b = torch.zeros_like(mean)
    fused_b = (b - mean) * scale + beta
    return fused_w.contiguous(), fused_b.contiguous()


def _copy_linear_1x1(src: nn.Conv2d, producer: _Producer = None) -> nn.Conv2d:
    dst = nn.Conv2d(src.in_channels, src.out_channels, kernel_size=1, bias=(src.bias is not None))
    with torch.no_grad():
        weight = src.weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
        dst.weight.copy_(_combine_inputs(weight, _duplicated_suffix(producer, src.in_channels)))
        if dst.bias is not None and src.bias is not None:
            dst.bias.copy_(src.bias.detach().to(device="cpu", dtype=torch.float32).contiguous())
    return dst


class _PyramidConv(nn.Conv2d):
    """Use sum/difference coordinates for unfused FP32 pyramid evaluation.

    For twin inputs x,y the expression (A+B)x + B(y-x) retains the
    original reduction order when x=y and the correct derivatives for
    *both* inputs. This identity is also valid after the channels diverge.
    Training and folded deployment keep their ordinary dense convolutions.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply a pyramid convolution to input feature maps.

        Args:
            x: NCHW features at one pyramid level.

        Returns:
            Projected feature maps with the original stride and padding.
        """
        if self.training or self.in_channels != 48 or x.dtype != torch.float32:
            return super().forward(x)
        k = 8
        features = torch.cat((x[:, :-k], x[:, -k:] - x[:, :k]), dim=1)
        weight = torch.cat((self.weight[:, :k] + self.weight[:, -k:], self.weight[:, k:]), dim=1)
        return F.conv2d(features, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class RepConvBlock(nn.Module):
    """Multi-branch (`3x3 + 1x1 + Identity`) training block folding into one `groups=1` `3x3` Conv.

    Attributes:
        in_channels: Input channel width.
        out_channels: Output channel width.
        stride: Spatial convolution stride (`1` or `2`).
    """

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, *, pyramid_input: bool = False
    ) -> None:
        """Initialize multi-branch training convolutions and batch norms.

        Args:
            in_channels: Number of input feature channels.
            out_channels: Number of output feature channels.
            stride: Spatial downsampling stride (`1` or `2`).
            pyramid_input: Whether the input comes from the bidirectional pyramid.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        conv = _PyramidConv if pyramid_input else nn.Conv2d
        self.conv3 = conv(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.conv1 = conv(in_channels, out_channels, 1, stride=stride, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.id_bn = (
            nn.BatchNorm2d(in_channels) if (in_channels == out_channels and stride == 1) else None
        )
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate training-time parallel branches and ReLU activation.

        Args:
            x: Input NCHW feature tensor.

        Returns:
            Activated NCHW feature tensor.
        """
        out = self.bn3(self.conv3(x)) + self.bn1(self.conv1(x))
        if self.id_bn is not None:
            out = out + self.id_bn(x)
        return self.act(out)

    def export_deploy_block(self, *, producer: _Producer = None) -> nn.Sequential:
        """Fold all branches in FP32 without mutating `self.training`.

        Args:
            producer: One preceding folded convolution or both terms of a sum. Equal filters and biases imply identical post-ReLU maps.

        Returns:
            Deploy-mode `nn.Sequential` module algebraically equivalent to eval `forward`.
        """
        copies = _duplicated_suffix(producer, self.in_channels)
        w3, b3 = _fuse_conv_bn(self.conv3, self.bn3, copies)
        w1_raw, b1 = _fuse_conv_bn(self.conv1, self.bn1, copies)
        w1 = F.pad(w1_raw, (1, 1, 1, 1))
        w_sum = w3 + w1
        b_sum = b3 + b1

        if self.id_bn is not None:
            if self.id_bn.running_mean is None or self.id_bn.running_var is None:
                raise RuntimeError("Identity BatchNorm2d missing running stats")
            eye = torch.zeros_like(w3)
            idx = torch.arange(self.in_channels, dtype=torch.long)
            eye[idx, idx % (self.in_channels - copies), 1, 1] = 1.0
            mean = self.id_bn.running_mean.detach().to(device="cpu", dtype=torch.float32)
            var = self.id_bn.running_var.detach().to(device="cpu", dtype=torch.float32)
            gamma = self.id_bn.weight.detach().to(device="cpu", dtype=torch.float32)
            beta = self.id_bn.bias.detach().to(device="cpu", dtype=torch.float32)
            scale = gamma / torch.sqrt(var + self.id_bn.eps)
            w_sum = w_sum + eye * scale.reshape(-1, 1, 1, 1)
            b_sum = b_sum + (-mean * scale + beta)

        fused = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=3,
            stride=self.stride,
            padding=1,
            bias=True,
        )
        with torch.no_grad():
            fused.weight.copy_(w_sum)
            if fused.bias is not None:
                fused.bias.copy_(b_sum)
        return nn.Sequential(fused, nn.ReLU(inplace=False)).eval()


class _Conv1x1BnRelu(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

    def export_deploy_block(self) -> nn.Sequential:
        w, b = _fuse_conv_bn(self.conv, self.bn)
        fused = nn.Conv2d(
            self.conv.in_channels, self.conv.out_channels, 1, stride=1, padding=0, bias=True
        )
        with torch.no_grad():
            fused.weight.copy_(w)
            if fused.bias is not None:
                fused.bias.copy_(b)
        return nn.Sequential(fused, nn.ReLU(inplace=False)).eval()


class ProjectedBiPafpn(nn.Module):
    """Bidirectional feature pyramid with dedicated `1x1` projections before `2x` upsampling.

    Dedicated `project5` and `project4` projections enable `MegaRT` `SpatialPostOp.UPSAMPLE_2X`
    vertical epilogue fusion, eliminating all 8,000 redundant `SLICE_COPY` tasks.

    Attributes:
        project5: Linear `1x1` projection preceding P5->P4 `2x` nearest upsampling.
        project4: Linear `1x1` projection preceding P4->P3 `2x` nearest upsampling.
    """

    def __init__(self, c3_ch: int, c4_ch: int, c5_ch: int, neck_ch: int) -> None:
        """Initialize lateral, top-down projected upsample, and bottom-up refinement layers.

        Args:
            c3_ch: Stage C3 (`/8`) channel count.
            c4_ch: Stage C4 (`/16`) channel count.
            c5_ch: Stage C5 (`/32`) channel count.
            neck_ch: Unified pyramid channel width.
        """
        super().__init__()
        self.lateral3 = _Conv1x1BnRelu(c3_ch, neck_ch)
        self.lateral4 = _Conv1x1BnRelu(c4_ch, neck_ch)
        self.lateral5 = _Conv1x1BnRelu(c5_ch, neck_ch)
        self.project5 = _PyramidConv(neck_ch, neck_ch, kernel_size=1, bias=True)
        self.project4 = _PyramidConv(neck_ch, neck_ch, kernel_size=1, bias=True)
        self.refine4 = RepConvBlock(neck_ch, neck_ch, stride=1, pyramid_input=True)
        self.refine3 = RepConvBlock(neck_ch, neck_ch, stride=1, pyramid_input=True)
        self.down3 = RepConvBlock(neck_ch, neck_ch, stride=2, pyramid_input=True)
        self.refine_out4 = RepConvBlock(neck_ch, neck_ch, stride=1, pyramid_input=True)
        self.down4 = RepConvBlock(neck_ch, neck_ch, stride=2, pyramid_input=True)
        self.refine_out5 = RepConvBlock(neck_ch, neck_ch, stride=1, pyramid_input=True)

    def forward(
        self,
        f3: torch.Tensor,
        f4: torch.Tensor,
        f5: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fuse `(C3, C4, C5)` into multiscale `(P3, P4, P5)` pyramid maps.

        Args:
            f3: High-resolution `/8` feature map.
            f4: Mid-resolution `/16` feature map.
            f5: Semantic `/32` feature map.

        Returns:
            Tuple `(p3, p4, p5)`.
        """
        z = self.lateral5(f5)
        y = self.refine4(
            F.interpolate(self.project5(z), scale_factor=2.0, mode="nearest") + self.lateral4(f4)
        )
        p3 = self.refine3(
            F.interpolate(self.project4(y), scale_factor=2.0, mode="nearest") + self.lateral3(f3)
        )
        p4 = self.refine_out4(self.down3(p3) + y)
        p5 = self.refine_out5(self.down4(p4) + z)
        return p3, p4, p5


def _fold_prediction_stem(stem: RepConvBlock | nn.Sequential, producer: _Producer) -> nn.Sequential:
    """Preserve the single-block state keys of previously exported towers."""
    if isinstance(stem, RepConvBlock):
        return stem.export_deploy_block(producer=producer)
    blocks = []
    for block in stem:
        blocks.append(block.export_deploy_block(producer=producer))
        producer = blocks[-1][0]
    return nn.Sequential(*blocks)


class PerceptionHead(nn.Module):
    """Align each regression stem's basis before sharing spatial filters across levels.

    Attributes:
        proj3: Stride-8 detector feature projection.
        proj4: Stride-16 detector feature projection.
        proj5: Stride-32 detector feature projection.
        conv1: First spatial convolution.
        conv2: Second spatial convolution.
        pred: Linear projection to the twelve Omni perception fields.
        act: Out-of-place ReLU shared by the hidden layers.
    """

    def __init__(
        self, in_channels: int, hidden_channels: int = 14, out_channels: int = 12, *, mid_channels: int = 10,
    ) -> None:
        """Initialize biased convolutions with neutral rotation and visibility priors.

        Args:
            in_channels: Combined width of pyramid, regression and low prediction features.
            hidden_channels: Width of the projected features and residual output.
            out_channels: Number of Omni perception fields.
            mid_channels: Width between the two spatial convolutions.

        Raises:
            ValueError: If the projection does not cover the twelve perception fields.
        """
        super().__init__()
        if out_channels != 12:
            raise ValueError("Perception requires exactly 12 Omni output channels")
        self.proj3 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.proj4 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.proj5 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.conv1 = nn.Conv2d(hidden_channels, mid_channels, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(mid_channels, hidden_channels, kernel_size=5, padding=2, bias=True)
        self.pred = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=True)
        self.act = nn.ReLU(inplace=False)
        nn.init.normal_(self.pred.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            bias = self.pred.bias
            bias.zero_()
            bias[:5] = math.log(0.85 / 0.15)
            bias[5] = bias[9] = 1.0
            bias[11] = -math.log(0.85 / 0.15)

    def forward(self, x: torch.Tensor, level: int = 0) -> torch.Tensor:
        """Predict perception fields at one level without batch statistics.

        Args:
            x: Concatenated detector features in NCHW order.
            level: Zero-based pyramid index in P3, P4, P5 order.

        Returns:
            Five visibility logits, six rotation coordinates and a blur logit.
        """
        proj = (self.proj3, self.proj4, self.proj5)[level]
        h = self.act(proj(x))
        h1 = self.act(self.conv1(h))
        h2 = self.act(self.conv2(h1) + h)
        return self.pred(h2)

    def export_deploy_head(self) -> PerceptionHead:
        """Copy this tower without changing the source module's mode.

        Returns:
            Independent CPU FP32 module in evaluation mode.
        """
        return copy.deepcopy(self).cpu().float().eval()


class _DecoupledDeployHead(nn.Module):
    """Fold the classifier and regressor separately, splitting P3 during export."""

    @torch.no_grad()
    def __init__(self, head: _ScalePredictionHead, *, split: bool, producer: _Producer = None) -> None:
        super().__init__()
        self.cls_stem = _fold_prediction_stem(head.cls_stem, producer)
        self.cls_pred = _copy_linear_1x1(head.cls_pred)
        if isinstance(head.cls_stem, nn.Sequential):
            copies = _duplicated_suffix(self.cls_stem[-1][0], self.cls_pred.in_channels)
            if copies:
                self.cls_pred.weight.copy_(_combine_inputs(self.cls_pred.weight, copies))
        self.reg_stem = _fold_prediction_stem(head.reg_stem, producer)
        projection = _copy_linear_1x1(head.reg_pred)
        scale = head._box_scale().to(projection.weight)
        projection.weight[:4].mul_(scale)
        projection.bias[:4].mul_(scale)
        self.reg_rle = None
        self.reg_high = None
        if split or head.fields_per_cell == 20:
            # Both the P3 selectors and the perception tower require the low 16 fields.
            low = FIELDS_PER_CELL - 1
            self.reg_pred = nn.Conv2d(projection.in_channels, low, 1)
            high = nn.Conv2d(projection.in_channels, projection.out_channels - low, 1)
            self.reg_pred.weight.copy_(projection.weight[:low])
            self.reg_pred.bias.copy_(projection.bias[:low])
            high.weight.copy_(projection.weight[low:])
            high.bias.copy_(projection.bias[low:])
            if head.fields_per_cell == 20:
                self.reg_rle = high
            else:
                self.reg_high = high
        else:
            self.reg_pred = projection

    def forward_perception(
        self, p: torch.Tensor, perc: PerceptionHead, *, split: bool, level: int = 0
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compose Omni predictions using only projections and concatenation.

        Args:
            p: Pyramid map at one stride.
            perc: Perception tower shared across the three strides.
            split: Emit separate 16-channel selector inputs for P3.
            level: Zero-based pyramid index in P3, P4, P5 order.

        Returns:
            A pair of selector inputs or the complete 32-channel map.
        """
        rf = self.reg_stem(p)
        low = torch.cat((self.cls_pred(self.cls_stem(p)), self.reg_pred(rf)), dim=1)
        features = torch.cat((p, rf, low), dim=1)
        high = torch.cat((self.reg_rle(rf), perc(features, level)), dim=1)
        return (low, high) if split else torch.cat((low, high), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        regression = self.reg_stem(x)
        logits = self.cls_pred(self.cls_stem(x))
        low = torch.cat((logits, self.reg_pred(regression)), dim=1)
        if self.reg_rle is not None:
            return torch.cat((low, self.reg_rle(regression)), dim=1)
        if self.reg_high is None:
            return low
        return low, self.reg_high(regression)


class _ScalePredictionHead(nn.Module):
    """Predict one scale using either a shared or independently folded pair of stems."""

    def __init__(self, in_ch: int, feat_ch: int, fields_per_cell: int,
                 cls_ch: int = 0, reg_ch: int = 0, cls_depth: int = 1, reg_depth: int = 1) -> None:
        super().__init__()
        self.fields_per_cell = fields_per_cell
        self.decoupled = cls_ch > 0
        if self.decoupled:
            first = RepConvBlock(in_ch, cls_ch, pyramid_input=True)
            self.cls_stem = first if cls_depth == 1 else nn.Sequential(first, RepConvBlock(cls_ch, cls_ch))
            self.cls_pred = nn.Conv2d(cls_ch, 1, 1)
            reg = RepConvBlock(in_ch, reg_ch, pyramid_input=True)
            self.reg_stem = reg if reg_depth == 1 else nn.Sequential(reg, RepConvBlock(reg_ch, reg_ch))
            self.reg_pred = nn.Conv2d(reg_ch, fields_per_cell - 1, 1)
            self.log_box_scale = nn.Parameter(torch.zeros(1))
        else:
            self.stem = RepConvBlock(in_ch, feat_ch, stride=1)
            self.pred = nn.Conv2d(feat_ch, fields_per_cell, kernel_size=1, bias=True)
        self._init_priors()

    @torch.no_grad()
    def _init_priors(self) -> None:
        layers = (self.cls_pred, self.reg_pred) if self.decoupled else (self.pred,)
        prior = layers[0].bias.new_zeros(self.fields_per_cell)
        prior[0] = -math.log(99.0)
        prior[1:5] = 1.0
        if self.fields_per_cell == FIELDS_PER_CELL:
            prior[15] = -math.log(9.0)
        else:
            prior[15:20] = -0.5
        if self.fields_per_cell == OMNI_FIELDS_PER_CELL:
            prior[20:25] = math.log(0.85 / 0.15)
            prior[25] = prior[29] = 1.0
            prior[31] = -math.log(0.85 / 0.15)
        for layer, bias in zip(layers, prior.split([layer.out_channels for layer in layers])):
            nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            layer.bias.copy_(bias)

    def _box_scale(self) -> torch.Tensor:
        return self.log_box_scale.clamp(-2.5, 2.5).exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict classification and regression fields in deployment order.

        Args:
            x: Neck feature map at the selected stride.

        Returns:
            A dense prediction map with scaled box offsets.
        """
        if self.decoupled:
            return self.forward_with_features(x)[0]
        return self.pred(self.stem(x))

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate decoupled predictions and retain the regression stem output.

        Args:
            x: Neck feature map at the selected stride.

        Returns:
            Detection fields in deployment order and the regression features.
        """
        logits = self.cls_pred(self.cls_stem(x))
        reg_feat = self.reg_stem(x)
        regression = self.reg_pred(reg_feat)
        boxes = regression[:, :4] * self._box_scale().to(regression.dtype)
        return torch.cat((logits, boxes, regression[:, 4:]), dim=1), reg_feat

    @torch.no_grad()
    def export_deploy_head(self, *, producer: _Producer = None) -> nn.Module:
        """Fold the stems and absorb the box multiplier into the projection.

        Args:
            producer: The final pyramid convolution feeding both prediction stems.

        Returns:
            Independent projections when either stem is deep. One-block heads
            retain their original parameter names and folded tensor shapes.
        """
        if not self.decoupled:
            return nn.Sequential(self.stem.export_deploy_block(), _copy_linear_1x1(self.pred)).eval()
        if (self.fields_per_cell == 20 or isinstance(self.cls_stem, nn.Sequential)
                or isinstance(self.reg_stem, nn.Sequential)):
            return _DecoupledDeployHead(self, split=False, producer=producer).eval()
        stems = [branch.export_deploy_block()[0] for branch in (self.cls_stem, self.reg_stem)]
        width = sum(layer.out_channels for layer in stems)
        conv = nn.Conv2d(stems[0].in_channels, width, 3, padding=1)
        conv.weight.copy_(torch.cat([layer.weight for layer in stems]))
        conv.bias.copy_(torch.cat([layer.bias for layer in stems]))
        pred = nn.Conv2d(width, self.fields_per_cell, 1)
        split = stems[0].out_channels
        pred.weight.zero_()
        pred.weight[:1, :split].copy_(self.cls_pred.weight)
        pred.weight[1:, split:].copy_(self.reg_pred.weight)
        pred.bias.copy_(torch.cat((self.cls_pred.bias, self.reg_pred.bias)))
        scale = self._box_scale().to(pred.weight)
        pred.weight[1:5].mul_(scale)
        pred.bias[1:5].mul_(scale)
        return nn.Sequential(nn.Sequential(conv, nn.ReLU()), pred).eval()

    def export_split_p3_deploy(self) -> tuple[nn.Sequential, nn.Conv2d, nn.Conv2d]:
        """Partition the folded P3 projection for the shared selector.

        Returns:
            A shared stem and the low and high 16-channel projections.
        """
        folded_stem, pred = self.export_deploy_head()
        w, b = pred.weight, pred.bias
        half = FIELDS_PER_CELL
        low = nn.Conv2d(pred.in_channels, half, kernel_size=1, bias=True)
        high = nn.Conv2d(pred.in_channels, half, kernel_size=1, bias=True)
        with torch.no_grad():
            low.weight.copy_(w[:half])
            high.weight.copy_(w[half:])
            if low.bias is not None:
                low.bias.copy_(b[:half])
            if high.bias is not None:
                high.bias.copy_(b[half:])
        return folded_stem, low.eval(), high.eval()


def _make_frozen_selector16(*, grouped: bool = False) -> nn.Conv2d:
    """Pack each channel's four spatial offsets, keeping dense checkpoint layout by default."""
    groups = FIELDS_PER_CELL if grouped else 1
    selector = nn.Conv2d(FIELDS_PER_CELL, FIELDS_PER_CELL * 4, kernel_size=2, stride=2,
                         groups=groups, bias=False)
    with torch.no_grad():
        if grouped:
            weight = torch.eye(4, dtype=torch.float32).reshape(4, 1, 2, 2).repeat(FIELDS_PER_CELL, 1, 1, 1)
        else:
            weight = torch.eye(FIELDS_PER_CELL * 4, dtype=torch.float32).reshape_as(selector.weight)
        selector.weight.copy_(weight)
    selector.weight.requires_grad_(False)
    return selector


class TrainForwardOutput:
    """Structured training forward output carrying O2O, O2M, AuxP2, and Neck pyramid tensors.

    Attributes:
        heads_o2o: Deployed One-to-One multiscale predictions `(h3, h4, h5)`.
        heads_o2m: Training-only One-to-Many multiscale predictions `(h3, h4, h5)` or `None`.
        aux_p2: Training-only stride-4 tiny-face auxiliary predictions `[B, 16, H/4, W/4]`.
        neck_features: Unpacked `(p3, p4, p5)` 32-channel pyramid maps for sparse feature KD.
    """

    __slots__ = ("aux_p2", "heads_o2m", "heads_o2o", "neck_features")

    def __init__(
        self,
        heads_o2o: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        heads_o2m: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        aux_p2: torch.Tensor | None,
        neck_features: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> None:
        """Store forward pass tensors for dual-assignment + feature distillation losses.

        Args:
            heads_o2o: Tuple of `(h3, h4, h5)` One-to-One head outputs.
            heads_o2m: Optional tuple of `(h3, h4, h5)` One-to-Many head outputs.
            aux_p2: Optional stride-4 auxiliary tensor.
            neck_features: Tuple `(p3, p4, p5)` neck feature maps.
        """
        self.heads_o2o = heads_o2o
        self.heads_o2m = heads_o2m
        self.aux_p2 = aux_p2
        self.neck_features = neck_features


class DeployBlazeDetector(nn.Module):
    """Folded single-path `groups=1` deploy graph emitting `[B, 96|192, H/16, W/16]`.

    Attributes:
        config: Immutable `DetectorConfig`.
        o2o_capable: Whether this deploy graph was exported from a One-to-One head.
    """

    def __init__(
        self,
        config: DetectorConfig,
        stem: nn.Sequential,
        c3: nn.Sequential,
        c4: nn.Sequential,
        c5: nn.Sequential,
        lateral3: nn.Sequential,
        lateral4: nn.Sequential,
        lateral5: nn.Sequential,
        project5: nn.Conv2d,
        project4: nn.Conv2d,
        refine4: nn.Sequential,
        refine3: nn.Sequential,
        down3: nn.Sequential,
        refine_out4: nn.Sequential,
        down4: nn.Sequential,
        refine_out5: nn.Sequential,
        head4: nn.Module,
        head5: nn.Module,
        *,
        head3_core: nn.Module | None = None,
        head3_split: _DecoupledDeployHead | None = None,
        p3_stem_omni: nn.Sequential | None = None,
        p3_pred_low: nn.Conv2d | None = None,
        p3_pred_high: nn.Conv2d | None = None,
        perc_head: PerceptionHead | None = None,
        o2o_capable: bool = True,
    ) -> None:
        """Assemble pre-folded single-branch stages, projected PAFPN, and Shared Split Selector.

        Args:
            config: Immutable `DetectorConfig`.
            stem: Folded `/4` stem stages.
            c3: Folded `/8` stage.
            c4: Folded `/16` stage.
            c5: Folded `/32` stage.
            lateral3: Folded P3 lateral `1x1` projection.
            lateral4: Folded P4 lateral `1x1` projection.
            lateral5: Folded P5 lateral `1x1` projection.
            project5: Linear `1x1` projection preceding P5->P4 `2x` upsample.
            project4: Linear `1x1` projection preceding P4->P3 `2x` upsample.
            refine4: Folded top-down P4 `3x3` block.
            refine3: Folded top-down P3 `3x3` block.
            down3: Folded bottom-up P3->P4 `3x3` stride-2 block.
            refine_out4: Folded output P4 `3x3` block.
            down4: Folded bottom-up P4->P5 `3x3` stride-2 block.
            refine_out5: Folded output P5 `3x3` block.
            head4: Folded stride-16 prediction head.
            head5: Folded stride-32 prediction head.
            head3_core: Folded 16-channel stride-8 head (`HeadProfile.CORE` only).
            head3_split: Independently projected P3 classifier and split regressor.
            p3_stem_omni: Folded stride-8 head stem (`HeadProfile.OMNI` only).
            p3_pred_low: Split P3 `1x1` channels `0..15` (`HeadProfile.OMNI` only).
            p3_pred_high: Split P3 `1x1` channels `16..31` (`HeadProfile.OMNI` only).
            perc_head: Optional shared tower for the exported prediction branch.
            o2o_capable: Whether One-to-One NMS-free decoding is supported.
        """
        super().__init__()
        self.config = config
        self.o2o_capable = o2o_capable
        self._is_omni = config.profile == HeadProfile.OMNI

        self.stem = stem
        self.c3 = c3
        self.c4 = c4
        self.c5 = c5
        self.lateral3 = lateral3
        self.lateral4 = lateral4
        self.lateral5 = lateral5
        self.project5 = project5
        self.project4 = project4
        self.refine4 = refine4
        self.refine3 = refine3
        self.down3 = down3
        self.refine_out4 = refine_out4
        self.down4 = down4
        self.refine_out5 = refine_out5

        self._split_head = head3_split is not None
        if head3_split is not None:
            self.head3 = head3_split
        elif self._is_omni:
            if p3_stem_omni is None or p3_pred_low is None or p3_pred_high is None:
                raise ValueError("Omni deploy graph requires split P3 stem/low/high modules")
            self.p3_stem = p3_stem_omni
            self.p3_pred_low = p3_pred_low
            self.p3_pred_high = p3_pred_high
        else:
            if head3_core is None:
                raise ValueError("Core deploy graph requires head3_core")
            self.head3 = head3_core

        self.head4 = head4
        self.head5 = head5
        self.perc_head = perc_head
        self.selector = _make_frozen_selector16(grouped=bool(config.perception_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute single-path inference and emit packed `[B, 96|192, H/16, W/16]` predictions.

        Args:
            x: Normalized RGB NCHW tensor of shape `[B, 3, H, W]`.

        Returns:
            Packed multiscale prediction tensor (`[B, 192, H/16, W/16]` for Omni).
        """
        s = self.stem(x)
        f3 = self.c3(s)
        f4 = self.c4(f3)
        f5 = self.c5(f4)

        z = self.lateral5(f5)
        y = self.refine4(
            F.interpolate(self.project5(z), scale_factor=2.0, mode="nearest") + self.lateral4(f4)
        )
        p3 = self.refine3(
            F.interpolate(self.project4(y), scale_factor=2.0, mode="nearest") + self.lateral3(f3)
        )
        p4 = self.refine_out4(self.down3(p3) + y)
        p5 = self.refine_out5(self.down4(p4) + z)

        if self.perc_head is not None:
            low3, high3 = self.head3.forward_perception(p3, self.perc_head, split=True, level=0)
            h4 = self.head4.forward_perception(p4, self.perc_head, split=False, level=1)
            h5 = self.head5.forward_perception(p5, self.perc_head, split=False, level=2)
            h5_up = F.interpolate(h5, scale_factor=2.0, mode="nearest")
            return torch.cat((self.selector(low3), self.selector(high3), h4, h5_up), dim=1)

        h4 = self.head4(p4)
        h5_up = F.interpolate(self.head5(p5), scale_factor=2.0, mode="nearest")
        if self._split_head:
            low, high = self.head3(p3)
            return torch.cat((self.selector(low), self.selector(high), h4, h5_up), dim=1)
        if self._is_omni:
            p3_feat = self.p3_stem(p3)
            packed_low = self.selector(self.p3_pred_low(p3_feat))
            packed_high = self.selector(self.p3_pred_high(p3_feat))
            return torch.cat((packed_low, packed_high, h4, h5_up), dim=1)

        return torch.cat((self.selector(self.head3(p3)), h4, h5_up), dim=1)


class RepBlazeDetector(nn.Module):
    """Training-time reparameterized detector with O2M+O2O dual heads, KD adapters, and AuxP2.

    Attributes:
        config: Immutable `DetectorConfig`.
        o2o_capable: Whether the primary deployed head is trained with One-to-One supervision.
        o2o_neck_grad_scale: Gradient scale from O2O head into neck (`0.0` = detached).
    """

    def __init__(
        self,
        config: DetectorConfig | None = None,
        *,
        with_aux_p2: bool = True,
        with_dual_o2m: bool = True,
        teacher_channels: int = 0,
        o2o_neck_grad_scale: float = 0.0,
    ) -> None:
        """Construct reparameterized backbone, projected Bi-PAFPN, and dual O2O/O2M heads.

        Args:
            config: Optional `DetectorConfig`; defaults to `DetectorConfig()` (`HeadProfile.OMNI`).
            with_aux_p2: Attach training-only stride-4 tiny-face auxiliary supervision head.
            with_dual_o2m: Attach training-only One-to-Many (`TAL`) companion heads.
            teacher_channels: Optional pyramid teacher width (e.g. `56` for `SCRFD-10GF`) for
                bias-free sparse feature distillation adapters (`0` = no KD adapters).
            o2o_neck_grad_scale: Neck gradient multiplier for `head_o2o` (`0.0` default).
        """
        super().__init__()
        cfg = config if config is not None else DetectorConfig()
        self.config = cfg
        self.o2o_capable = bool(with_dual_o2m)
        self.o2o_neck_grad_scale = float(o2o_neck_grad_scale)

        sc = cfg.stem_channels
        c3 = cfg.c3_channels
        c4 = cfg.c4_channels
        c5 = cfg.c5_channels
        nc = cfg.neck_channels
        det_fields = cfg.profile.fields_per_cell - cfg.perception_channels

        self.stem = nn.ModuleList(
            [
                RepConvBlock(3, sc, stride=2),
                RepConvBlock(sc, sc, stride=2),
                RepConvBlock(sc, sc, stride=1),
            ]
        )
        self.stage3 = nn.ModuleList(
            [
                RepConvBlock(sc, c3, stride=2),
                *(RepConvBlock(c3, c3) for _ in range(cfg.stage3_depth - 1)),
            ]
        )
        self.stage4 = nn.ModuleList(
            [
                RepConvBlock(c3, c4, stride=2),
                *(RepConvBlock(c4, c4) for _ in range(cfg.stage4_depth - 1)),
            ]
        )
        self.stage5 = nn.ModuleList(
            [
                RepConvBlock(c4, c5, stride=2),
                *(RepConvBlock(c5, c5) for _ in range(cfg.stage5_depth - 1)),
            ]
        )
        self.neck = ProjectedBiPafpn(c3, c4, c5, nc)

        # Deployed One-to-One heads (keep names head3/head4/head5 for clean checkpoint provenance).
        head_args = (nc, nc, det_fields, cfg.head_cls_channels, cfg.head_reg_channels,
                     cfg.head_cls_depth, cfg.head_reg_depth)
        self.head3 = _ScalePredictionHead(*head_args)
        self.head4 = _ScalePredictionHead(*head_args)
        self.head5 = _ScalePredictionHead(*head_args)

        # Companion heads can be folded independently of the primary branch.
        self.head3_o2m = _ScalePredictionHead(*head_args) if with_dual_o2m else None
        self.head4_o2m = _ScalePredictionHead(*head_args) if with_dual_o2m else None
        self.head5_o2m = _ScalePredictionHead(*head_args) if with_dual_o2m else None

        self.perc_head = None
        self.perc_head_o2m = None
        if cfg.perception_channels:
            perc_in_ch = nc + cfg.head_reg_channels + FIELDS_PER_CELL
            self.perc_head = PerceptionHead(perc_in_ch, 14, 12, mid_channels=10)
            if with_dual_o2m:
                self.perc_head_o2m = PerceptionHead(perc_in_ch, 14, 12, mid_channels=10)

        # Training-only stride-4 tiny-face auxiliary head (16 fields: box + 5pt, pruned on export).
        self.aux_p2_head = _ScalePredictionHead(sc, sc, FIELDS_PER_CELL) if with_aux_p2 else None

        # Training-only bias-free linear projections for sparse feature distillation (pruned).
        self.kd_adapters = (
            nn.ModuleList([nn.Linear(nc, teacher_channels, bias=False) for _ in range(3)])
            if teacher_channels > 0
            else None
        )
        self.selector = _make_frozen_selector16(grouped=bool(cfg.perception_channels))

    def _run_backbone(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = x
        for blk in self.stem:
            s = blk(s)
        f3 = s
        for blk in self.stage3:
            f3 = blk(f3)
        f4 = f3
        for blk in self.stage4:
            f4 = blk(f4)
        f5 = f4
        for blk in self.stage5:
            f5 = blk(f5)
        return s, f3, f4, f5

    def _run_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], bool]:
        frozen = self.perc_head is not None and not any(
            param.requires_grad
            for module in (self.stem, self.stage3, self.stage4, self.stage5, self.neck,
                           self.head3, self.head4, self.head5)
            for param in module.parameters()
        )
        with torch.no_grad() if frozen else nullcontext():
            s, f3, f4, f5 = self._run_backbone(x)
            return s, self.neck(f3, f4, f5), frozen

    @staticmethod
    def _apply_scale_heads(
        pyramid: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        heads: tuple[_ScalePredictionHead, _ScalePredictionHead, _ScalePredictionHead],
        perc_head: PerceptionHead | None,
        grad_scale: float | None,
        *,
        frozen: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = []
        for level, (p, head) in enumerate(zip(pyramid, heads, strict=True)):
            with torch.no_grad() if frozen else nullcontext():
                p_in = p if grad_scale is None else scale_feature_gradient(p, grad_scale)
                if perc_head is None:
                    outputs.append(head(p_in))
                    continue
                det, reg_feat = head.forward_with_features(p_in)
            perc_feat = torch.cat(
                (p.detach(), reg_feat.detach(), det[:, :FIELDS_PER_CELL].detach()), dim=1
            )
            outputs.append(torch.cat((det, perc_head(perc_feat, level)), dim=1))
        return outputs[0], outputs[1], outputs[2]

    def forward_train_full(self, x: torch.Tensor) -> TrainForwardOutput:
        """Run full training graph returning O2O heads, O2M heads, AuxP2, and Neck features.

        Args:
            x: Normalized RGB input batch `[B, 3, H, W]`.

        Returns:
            `TrainForwardOutput` with gradient isolation applied to `heads_o2o` when O2M exists.
        """
        s, pyramid, frozen = self._run_features(x)
        heads_o2m = None
        grad_scale = None
        if (
            self.head3_o2m is not None
            and self.head4_o2m is not None
            and self.head5_o2m is not None
        ):
            companion = (self.head3_o2m, self.head4_o2m, self.head5_o2m)
            heads_o2m = self._apply_scale_heads(
                pyramid, companion, self.perc_head_o2m, None,
                frozen=frozen and not any(p.requires_grad for h in companion for p in h.parameters()),
            )
            grad_scale = self.o2o_neck_grad_scale

        heads_o2o = self._apply_scale_heads(
            pyramid, (self.head3, self.head4, self.head5), self.perc_head, grad_scale, frozen=frozen
        )

        aux = None
        if self.aux_p2_head is not None and (
            not frozen or any(p.requires_grad for p in self.aux_p2_head.parameters())
        ):
            aux = self.aux_p2_head(s)
        return TrainForwardOutput(
            heads_o2o=heads_o2o,
            heads_o2m=heads_o2m,
            aux_p2=aux,
            neck_features=pyramid,
        )

    def forward_train(
        self, x: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None]:
        """Return `(heads_o2o, aux_p2)` for backwards-compatible single-head loss callers.

        Args:
            x: Normalized RGB input batch `[B, 3, H, W]`.

        Returns:
            Tuple `((h3, h4, h5), aux_h2)`.
        """
        out = self.forward_train_full(x)
        return out.heads_o2o, out.aux_p2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return single-tensor packed `[B, 96|192, H/16, W/16]` O2O predictions.

        Args:
            x: Normalized RGB input tensor `[B, 3, H, W]`.

        Returns:
            Packed multiscale output tensor (`[B, 192, H/16, W/16]` for Omni).
        """
        _, pyramid, frozen = self._run_features(x)
        h3, h4, h5 = self._apply_scale_heads(
            pyramid, (self.head3, self.head4, self.head5), self.perc_head, None, frozen=frozen
        )
        h5_up = F.interpolate(h5, scale_factor=2.0, mode="nearest")
        if self.config.profile == HeadProfile.OMNI:
            packed_low = self.selector(h3[:, :FIELDS_PER_CELL])
            packed_high = self.selector(h3[:, FIELDS_PER_CELL:])
            return torch.cat((packed_low, packed_high, h4, h5_up), dim=1)
        return torch.cat((self.selector(h3), h4, h5_up), dim=1)

    def export_deploy_model(self, head_source: str = "o2o") -> DeployBlazeDetector:
        """Fold `RepConvBlock` branches in FP32 without mutating `self.training`, pruning all train branches.

        Args:
            head_source: Primary "o2o" or companion "o2m" predictions.

        Raises:
            ValueError: If the requested branch is unknown or absent.

        Returns:
            Eval-mode detector with one folded branch and its optional perception tower.
        """
        if head_source == "o2o":
            head3, head4, head5 = self.head3, self.head4, self.head5
            perc_head = self.perc_head
        elif head_source == "o2m":
            head3, head4, head5 = self.head3_o2m, self.head4_o2m, self.head5_o2m
            perc_head = self.perc_head_o2m
            if head3 is None or head4 is None or head5 is None:
                raise ValueError("O2M prediction heads are unavailable")
        else:
            raise ValueError(f"Unknown head_source: {head_source!r}")
        lateral3 = self.neck.lateral3.export_deploy_block()
        lateral4 = self.neck.lateral4.export_deploy_block()
        lateral5 = self.neck.lateral5.export_deploy_block()
        project5 = _copy_linear_1x1(self.neck.project5, lateral5[0])
        refine4 = self.neck.refine4.export_deploy_block(producer=(project5, lateral4[0]))
        project4 = _copy_linear_1x1(self.neck.project4, refine4[0])
        refine3 = self.neck.refine3.export_deploy_block(producer=(project4, lateral3[0]))
        down3 = self.neck.down3.export_deploy_block(producer=refine3[0])
        out4 = self.neck.refine_out4.export_deploy_block(producer=(down3[0], refine4[0]))
        down4 = self.neck.down4.export_deploy_block(producer=out4[0])
        out5 = self.neck.refine_out5.export_deploy_block(producer=(down4[0], lateral5[0]))

        is_omni = self.config.profile == HeadProfile.OMNI
        head3_core: nn.Module | None = None
        head3_split: _DecoupledDeployHead | None = None
        p3_stem_omni: nn.Sequential | None = None
        p3_pred_low: nn.Conv2d | None = None
        p3_pred_high: nn.Conv2d | None = None

        if is_omni and (perc_head is not None or self.config.head_cls_depth == 2
                        or self.config.head_reg_depth == 2):
            head3_split = _DecoupledDeployHead(head3, split=True, producer=refine3[0])
        elif is_omni:
            p3_stem_omni, p3_pred_low, p3_pred_high = head3.export_split_p3_deploy()
        else:
            head3_core = head3.export_deploy_head(producer=refine3[0])

        front = []
        for block in (*self.stem, self.stage3[0]):
            producer = front[-1][0] if front and self.config.stem_channels == 24 else None
            front.append(block.export_deploy_block(producer=producer))
        deploy = DeployBlazeDetector(
            config=self.config,
            stem=nn.Sequential(*front[:-1]),
            c3=nn.Sequential(front[-1], *(blk.export_deploy_block() for blk in self.stage3[1:])),

            c4=nn.Sequential(*(blk.export_deploy_block() for blk in self.stage4)),
            c5=nn.Sequential(*(blk.export_deploy_block() for blk in self.stage5)),
            lateral3=lateral3,
            lateral4=lateral4,
            lateral5=lateral5,
            project5=project5,
            project4=project4,
            refine4=refine4,
            refine3=refine3,
            down3=down3,
            refine_out4=out4,
            down4=down4,
            refine_out5=out5,
            head4=head4.export_deploy_head(producer=out4[0]),
            head5=head5.export_deploy_head(producer=out5[0]),
            head3_core=head3_core,
            head3_split=head3_split,
            p3_stem_omni=p3_stem_omni,
            p3_pred_low=p3_pred_low,
            p3_pred_high=p3_pred_high,
            perc_head=perc_head.export_deploy_head() if perc_head is not None else None,
            o2o_capable=head_source == "o2o" and self.o2o_capable,
        )
        return deploy.eval().to(memory_format=torch.contiguous_format)


def build_detector(
    config: DetectorConfig | None = None,
    *,
    deploy: bool = False,
) -> nn.Module:
    """Construct either training-mode `RepBlazeDetector` or folded `DeployBlazeDetector`.

    Args:
        config: Optional `DetectorConfig`.
        deploy: If `True`, immediately fold into single-path `DeployBlazeDetector`.

    Returns:
        Instantiated PyTorch detector module.
    """
    model = RepBlazeDetector(
        config=config,
        with_aux_p2=not deploy,
        with_dual_o2m=True,
    )
    return model.export_deploy_model() if deploy else model
