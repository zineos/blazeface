"""Training-only SCRFD feature, classification and box distillation."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper
from workloads.training.losses import DetectionAssignments
from workloads.training.ranking import _confident_background, _mining_geometry, native_prediction_loss

__all__: tuple[str, ...] = (
    "SCRFD_PYRAMID_CHANNELS",
    "ScaleBalancedDistillationLoss",
    "ScrfdPyramidTeacher",
)

SCRFD_PYRAMID_CHANNELS: int = 56
_SCRFD_TARGET_OUTPUTS: tuple[str, str, str] = ("423", "430", "431")
_SCORE_OUTPUTS = ("441", "464", "487")
_BOX_OUTPUTS = ("443", "466", "489")
_STRIDES = (8, 16, 32)
_Pyramid = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class ScrfdPyramidTeacher(nn.Module):
    """Pure-PyTorch frozen `SCRFD-10GF` multiscale feature extractor with half-cell origin shift.

    Loads `scrfd_10g_bnkps.onnx` directly into frozen `nn.Conv2d` modules executing natively on
    `CUDA` or `MPS`, and shifts SCRFD's `(x * stride, y * stride)` grid origin by `+0.5` cells
    to align sub-pixel centers with BlazeFace's `((x + 0.5) * stride, (y + 0.5) * stride)` grid.

    Attributes:
        out_channels: Teacher feature channels per pyramid level (`56`).
    """

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        feature_outputs: tuple[str, str, str] = _SCRFD_TARGET_OUTPUTS,
    ) -> None:
        """Parse `scrfd_10g_bnkps.onnx` ancestor subgraph into frozen PyTorch layers.

        Args:
            onnx_path: Path to `scrfd_10g_bnkps.onnx`.
            feature_outputs: Tensor names for `(P3 /8, P4 /16, P5 /32)` 56-ch features.
        """
        super().__init__()
        self.out_channels = SCRFD_PYRAMID_CHANNELS
        self._target_names = feature_outputs
        model = onnx.load(str(onnx_path))

        init_map: dict[str, np.ndarray] = {
            init.name: np.array(numpy_helper.to_array(init), copy=True)
            for init in model.graph.initializer
        }
        producer: dict[str, Any] = {
            out_name: node for node in model.graph.node for out_name in node.output
        }

        ordered_nodes: list[Any] = []
        visited: set[int] = set()

        def _visit(tensor_name: str) -> None:
            node = producer.get(tensor_name)
            if node is None or id(node) in visited:
                return
            visited.add(id(node))
            for inp in node.input:
                _visit(inp)
            ordered_nodes.append(node)

        self._scores = _SCORE_OUTPUTS if all(name in producer for name in _SCORE_OUTPUTS) else ()
        self._boxes = _BOX_OUTPUTS if self._scores and all(name in producer for name in _BOX_OUTPUTS) else ()
        outputs = feature_outputs + self._scores + self._boxes
        for name in outputs:
            _visit(name)

        self._convs = nn.ModuleDict()
        self._ops: list[tuple[str, str, tuple[str, ...], dict[str, Any]]] = []
        self._input_name = model.graph.input[0].name

        for idx, node in enumerate(ordered_nodes):
            op = str(node.op_type)
            if op in ("Shape", "Gather", "Unsqueeze", "Slice", "Concat"):
                continue
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            key = f"op_{idx}"
            if op == "Conv":
                w_arr = np.asarray(init_map[node.input[1]], dtype=np.float32)
                b_arr = (
                    np.asarray(init_map[node.input[2]], dtype=np.float32)
                    if len(node.input) > 2 and node.input[2] in init_map
                    else None
                )
                out_c, in_c_per_g, kh, kw = w_arr.shape
                groups = int(attrs.get("group", 1))
                strides = tuple(int(v) for v in attrs.get("strides", [1, 1]))
                pads_raw = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
                dilations = tuple(int(v) for v in attrs.get("dilations", [1, 1]))
                conv = nn.Conv2d(
                    in_c_per_g * groups,
                    out_c,
                    kernel_size=(kh, kw),
                    stride=strides,
                    padding=(pads_raw[0], pads_raw[1]),
                    dilation=dilations,
                    groups=groups,
                    bias=(b_arr is not None),
                )
                with torch.no_grad():
                    conv.weight.copy_(torch.from_numpy(w_arr))
                    if conv.bias is not None and b_arr is not None:
                        conv.bias.copy_(torch.from_numpy(b_arr))
                conv.requires_grad_(False)
                self._convs[key] = conv
                self._ops.append((op, key, (node.input[0], node.output[0]), {}))
            elif op == "Relu":
                self._ops.append((op, key, (node.input[0], node.output[0]), {}))
            elif op == "Add":
                self._ops.append((op, key, (node.input[0], node.input[1], node.output[0]), {}))
            elif op == "Mul":
                left, right = node.input
                if left in init_map:
                    left, right = right, left
                if right not in init_map or init_map[right].size != 1 or left in init_map:
                    raise RuntimeError(f"SCRFD {node.name} requires one scalar initializer")
                scale = float(init_map[right].reshape(-1)[0])
                self._ops.append((op, key, (left, node.output[0]), {"scale": scale}))
            elif op in ("AveragePool", "MaxPool"):
                kshape = tuple(int(v) for v in attrs.get("kernel_shape", [2, 2]))
                strides = tuple(int(v) for v in attrs.get("strides", [2, 2]))
                pads_raw = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
                ceil_mode = bool(int(attrs.get("ceil_mode", 0)))
                self._ops.append(
                    (
                        op,
                        key,
                        (node.input[0], node.output[0]),
                        {
                            "kernel_size": kshape,
                            "stride": strides,
                            "padding": (pads_raw[0], pads_raw[1]),
                            "ceil_mode": ceil_mode,
                        },
                    )
                )
            elif op == "Resize":
                self._ops.append((op, key, (node.input[0], node.output[0]), {}))
            else:
                raise RuntimeError(f"Unsupported ONNX op in SCRFD subgraph: {op}")

        use_counts: dict[str, int] = {name: 1 for name in outputs}
        for op, _, io_names, _ in self._ops:
            in_names = io_names[:2] if op == "Add" else (io_names[0],)
            for t_name in in_names:
                use_counts[t_name] = use_counts.get(t_name, 0) + 1
        self._initial_use_counts = use_counts
        self._align_grid_cache: dict[tuple[str, int, int], torch.Tensor] = {}
        self._cuda_ready = False
        self._compiled_graph = None
        self.eval()

    def _get_half_cell_shift_grid(
        self,
        device: torch.device,
        hh: int,
        ww: int,
    ) -> torch.Tensor:
        """Build `align_corners=True` sampling grid shifting `(x*s, y*s)` to `((x+0.5)*s, (y+0.5)*s)`."""
        key = (str(device), hh, ww)
        cached = self._align_grid_cache.get(key)
        if cached is not None:
            return cached
        xs = torch.clamp(
            torch.arange(ww, device=device, dtype=torch.float32) + 0.5,
            0.0,
            float(max(ww - 1, 1)),
        )
        ys = torch.clamp(
            torch.arange(hh, device=device, dtype=torch.float32) + 0.5,
            0.0,
            float(max(hh - 1, 1)),
        )
        norm_x = (2.0 * xs / float(max(ww - 1, 1))) - 1.0
        norm_y = (2.0 * ys / float(max(hh - 1, 1))) - 1.0
        gy, gx = torch.meshgrid(norm_y, norm_x, indexing="ij")
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
        self._align_grid_cache[key] = grid
        return grid

    @torch.no_grad()
    def forward(
        self,
        rgb_01: torch.Tensor,
        *,
        align_half_cell: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract origin-aligned `(P3 /8, P4 /16, P5 /32)` 56-channel teacher features.

        Args:
            rgb_01: Student RGB batch `[B, 3, H, W]` normalized in `[0.0, 1.0]`.
            align_half_cell: Shift SCRFD corner origin `(x*s, y*s)` by `+0.5` cells.

        Returns:
            Tuple `(t_p3, t_p4, t_p5)` of detached FP32 feature maps.
        """
        return self._extract(rgb_01, align_half_cell, False)[0]

    @torch.no_grad()
    def forward_with_scores(
        self, rgb_01: torch.Tensor, align_half_cell: bool = True
    ) -> tuple[_Pyramid, _Pyramid]:
        """Extract frozen features and per-cell maximum anchor probabilities.

        Args:
            rgb_01: Normalized RGB input batch.
            align_half_cell: Bilinearly shift features and probabilities to cell centers.

        Returns:
            Feature and probability pyramids in increasing stride order.

        Raises:
            RuntimeError: If the graph lacks spatial classification outputs.
        """
        if not self._scores:
            raise RuntimeError("SCRFD graph lacks classification logits 441, 464, 487")
        features, scores, _ = self._extract(rgb_01, align_half_cell, True)
        return features, (scores[0], scores[1], scores[2])

    @torch.no_grad()
    def forward_with_predictions(
        self, rgb_01: torch.Tensor, align_half_cell: bool = True, *, native_predictions: bool = False
    ) -> tuple[_Pyramid, _Pyramid, _Pyramid]:
        """Extract features, probabilities and the winning anchor's pixel boxes.

        Args:
            rgb_01: Normalized RGB batch.
            align_half_cell: Sample feature maps at student cell centers.
            native_predictions: Keep scores and boxes at SCRFD's original grid locations.

        Returns:
            Three detached FP32 pyramids in stride order, with boxes in xyxy format.

        Raises:
            RuntimeError: If spatial classification or regression outputs are missing.
        """
        if not self._boxes:
            raise RuntimeError("SCRFD predictions require logits 441/464/487 and boxes 443/466/489")
        features, scores, boxes = self._extract(rgb_01, align_half_cell, True, True, native_predictions)
        return features, (scores[0], scores[1], scores[2]), (boxes[0], boxes[1], boxes[2])

    def _extract(
        self,
        rgb_01: torch.Tensor,
        align_half_cell: bool,
        include_scores: bool,
        include_boxes: bool = False,
        native_predictions: bool = False,
    ) -> tuple[_Pyramid, list[torch.Tensor], list[torch.Tensor]]:
        x_scrfd = (rgb_01.to(dtype=torch.float32) * 255.0 - 127.5) * (1.0 / 128.0)
        use_cuda_tc = x_scrfd.device.type == "cuda"
        tc_dtype = (
            torch.bfloat16
            if (use_cuda_tc and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=tc_dtype)
            if use_cuda_tc
            else nullcontext()
        )
        if use_cuda_tc:
            x_scrfd = x_scrfd.contiguous(memory_format=torch.channels_last)
            if not self._cuda_ready:
                self._convs.to(memory_format=torch.channels_last)
                self._cuda_ready = True
                try:
                    self._compiled_graph = torch.compile(self._run_graph, dynamic=True)
                except Exception:
                    logging.getLogger(__name__).warning("Teacher compilation unavailable", exc_info=True)
        with amp_ctx:
            if use_cuda_tc and self._compiled_graph is not None:
                try:
                    env = self._compiled_graph(x_scrfd)
                except Exception:
                    # Compilation can fail lazily, including on a different tail batch.
                    self._compiled_graph = None
                    logging.getLogger(__name__).warning("Using eager teacher graph", exc_info=True)
                    env = self._run_graph(x_scrfd)
            else:
                env = self._run_graph(x_scrfd)

        bsz, _, in_h, in_w = rgb_01.shape

        def read(name: str, channels: int, stride: int) -> torch.Tensor:
            feat = env[name].float()
            expected_shape = (bsz, channels, in_h // stride, in_w // stride)
            if feat.shape != expected_shape:
                raise RuntimeError(
                    f"SCRFD teacher tensor {name} shape {tuple(feat.shape)} != {expected_shape}"
                )
            return feat.detach()

        def align(feat: torch.Tensor) -> torch.Tensor:
            if not align_half_cell:
                return feat
            grid = self._get_half_cell_shift_grid(feat.device, *feat.shape[-2:])
            return F.grid_sample(feat, grid.expand(bsz, -1, -1, -1), mode="bilinear",
                                 padding_mode="border", align_corners=True)

        features, scores, boxes = [], [], []
        for level, stride in enumerate(_STRIDES):
            features.append(align(read(self._target_names[level], self.out_channels, stride)))
            if not include_scores:
                continue
            logits = read(self._scores[level], 2, stride)
            probability = logits.sigmoid().amax(dim=1, keepdim=True)
            scores.append(probability if native_predictions else align(probability))
            if not include_boxes:
                continue
            offsets = read(self._boxes[level], 8, stride)
            # Pick the anchor on the original grid before interpolating absolute coordinates.
            ltrb = torch.where(logits[:, 1:] > logits[:, :1], offsets[:, 4:], offsets[:, :4])
            hh, ww = logits.shape[-2:]
            x = torch.arange(ww, device=logits.device, dtype=torch.float32)
            y = torch.arange(hh, device=logits.device, dtype=torch.float32)[:, None]
            left, top, right, bottom = ltrb.unbind(1)
            xyxy = torch.stack((x - left, y - top, x + right, y + bottom), 1) * stride
            if not native_predictions:
                xyxy = align(xyxy)
            low, high = xyxy.chunk(2, dim=1)
            boxes.append(torch.cat((low, torch.maximum(high, low + 0.5)), dim=1))
        return (features[0], features[1], features[2]), scores, boxes

    def _run_graph(self, x_scrfd: torch.Tensor) -> dict[str, torch.Tensor]:
        rem_uses = dict(self._initial_use_counts)
        env: dict[str, torch.Tensor] = {self._input_name: x_scrfd}
        for op, key, io_names, cfg in self._ops:
            if op in ("Conv", "Mul"):
                in0, out0 = io_names
                x0 = env[in0]
                rem_uses[in0] = rem_uses.get(in0, 1) - 1
                if rem_uses[in0] <= 0:
                    env.pop(in0, None)
                env[out0] = self._convs[key](x0) if op == "Conv" else x0 * cfg["scale"]
            elif op == "Relu":
                in0, out0 = io_names
                x0 = env[in0]
                rem_uses[in0] = rem_uses.get(in0, 1) - 1
                can_inplace = rem_uses[in0] <= 0
                if can_inplace:
                    env.pop(in0, None)
                env[out0] = F.relu(x0, inplace=can_inplace)
            elif op == "Add":
                in0, in1, out0 = io_names
                a = env[in0]
                b = env[in1]
                rem_uses[in0] = rem_uses.get(in0, 1) - 1
                if rem_uses[in0] <= 0:
                    env.pop(in0, None)
                rem_uses[in1] = rem_uses.get(in1, 1) - 1
                if rem_uses[in1] <= 0:
                    env.pop(in1, None)
                if a.shape[-2:] != b.shape[-2:]:
                    a = a[:, :, : b.shape[-2], : b.shape[-1]]
                env[out0] = a + b
            elif op == "AveragePool":
                in0, out0 = io_names
                x0 = env[in0]
                rem_uses[in0] = rem_uses.get(in0, 1) - 1
                if rem_uses[in0] <= 0:
                    env.pop(in0, None)
                env[out0] = F.avg_pool2d(
                    x0,
                    kernel_size=cfg["kernel_size"],
                    stride=cfg["stride"],
                    padding=cfg["padding"],
                    ceil_mode=cfg["ceil_mode"],
                )
            elif op == "MaxPool":
                in0, out0 = io_names
                x0 = env[in0]
                rem_uses[in0] = rem_uses.get(in0, 1) - 1
                if rem_uses[in0] <= 0:
                    env.pop(in0, None)
                env[out0] = F.max_pool2d(
                    x0,
                    kernel_size=cfg["kernel_size"],
                    stride=cfg["stride"],
                    padding=cfg["padding"],
                    ceil_mode=cfg["ceil_mode"],
                )
            elif op == "Resize":
                in0, out0 = io_names
                x0 = env[in0]
                rem_uses[in0] = rem_uses.get(in0, 1) - 1
                if rem_uses[in0] <= 0:
                    env.pop(in0, None)
                env[out0] = F.interpolate(
                    x0, scale_factor=2.0, mode="nearest"
                )
        return env


def _safe_l2_normalize_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.to(dtype=torch.float32)
    denom = torch.clamp(torch.linalg.vector_norm(xf, ord=2, dim=-1, keepdim=True), min=eps)
    return xf / denom


def _apply_nearest_fallback_(
    area: torch.Tensor,
    raw_asum: torch.Tensor,
    cx: torch.Tensor,
    cy: torch.Tensor,
    ccx: torch.Tensor,
    ccy: torch.Tensor,
    stride: int,
    *,
    check_wide_ties: bool = True,
) -> None:
    """Replace negligible overlaps with the first row-major FP32 distance minimum."""
    if area.dtype != torch.float32:
        raise TypeError("Fallback areas require FP32 storage")
    height, width = ccy.numel(), ccx.numel()
    # Use fixed shapes even when no row needs replacement. Sort clamped
    # edge duplicates by flat index so argmin breaks FP32 ties in scan order.
    offsets = torch.arange(-1, 2, device=area.device)
    ix = (cx.float() / stride - 0.5).round().clamp(0, width - 1).long()
    iy = (cy.float() / stride - 0.5).round().clamp(0, height - 1).long()
    xs = (ix[:, None] + offsets).clamp(0, width - 1)
    ys = (iy[:, None] + offsets).clamp(0, height - 1)
    candidates = (ys[:, :, None] * width + xs[:, None, :]).flatten(1).sort(1).values
    dx = cx.float()[:, None] - ccx.float()[candidates % width]
    dy = cy.float()[:, None] - ccy.float()[candidates // width]
    d2 = dx.square() + dy.square()
    winner = d2.argmin(1, keepdim=True)
    nearest = candidates.gather(1, winner)
    if check_wide_ties:
        # At extreme distances an FP32 sum can tie across more than three
        # rows. Locate the leading edge of that plateau, first y then x.
        # Each probe is [G, 1] and the trip counts depend only on grid shape.
        best = d2.gather(1, winner)

        def first_equal(
            axis: torch.Tensor, center: torch.Tensor, other_squared: torch.Tensor, right: torch.Tensor
        ) -> torch.Tensor:
            left = torch.zeros_like(right)
            for _ in range((axis.numel() - 1).bit_length()):
                mid = (left + right) // 2
                tied = (center[:, None] - axis[mid]).square() + other_squared == best
                right = torch.where(tied, mid, right)
                left = torch.where(tied, left, mid + 1)
            return right

        y = first_equal(ccy, cy.float(), (cx.float()[:, None] - ccx[ix[:, None]]).square(),
                        nearest // width)
        x = first_equal(ccx, cx.float(), (cy.float()[:, None] - ccy[y]).square(), ix[:, None])
        nearest = y * width + x
    replace = (raw_asum <= 1e-6).unsqueeze(1)
    area.masked_fill_(replace, 0.0)
    area.scatter_add_(1, nearest, replace.to(area.dtype))


class ScaleBalancedDistillationLoss(nn.Module):
    """Distill sparse features, background logits and confident teacher boxes.

    Attributes:
        hard_neg_threshold: Stop-gradient student face probability floor for hard negatives.
        hard_neg_ratio: Maximum hard-negative tokens sampled per active foreground token.
        hard_neg_weight: Relative loss weight on the hard-negative term.
    """

    def __init__(
        self,
        *,
        hard_neg_threshold: float = 0.25,
        hard_neg_ratio: int = 3,
        hard_neg_weight: float = 0.25,
    ) -> None:
        """Configure sparse token-wise FP32 distillation hyperparameters.

        Args:
            hard_neg_threshold: Stop-gradient student face probability floor for hard negatives.
            hard_neg_ratio: Maximum hard-negative tokens sampled per active foreground token.
            hard_neg_weight: Relative loss weight on the hard-negative term (`0.25`).
        """
        super().__init__()
        self.hard_neg_threshold = hard_neg_threshold
        self.hard_neg_ratio = hard_neg_ratio
        self.hard_neg_weight = hard_neg_weight
        self._axis_bounds_cache: dict[
            tuple[str, int, int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}

    def _get_axis_bounds(
        self,
        device: torch.device,
        hh: int,
        ww: int,
        stride: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (str(device), hh, ww, stride)
        cached = self._axis_bounds_cache.get(key)
        if cached is not None:
            return cached
        s = float(stride)
        xs_lo = torch.arange(ww, device=device, dtype=torch.float32) * s
        xs_hi = xs_lo + s
        ccx = xs_lo + 0.5 * s
        ys_lo = torch.arange(hh, device=device, dtype=torch.float32) * s
        ys_hi = ys_lo + s
        ccy = ys_lo + 0.5 * s
        res = (xs_lo, xs_hi, ccx, ys_lo, ys_hi, ccy)
        self._axis_bounds_cache[key] = res
        return res

    def forward(
        self,
        student_neck: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        teacher_neck: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        adapters: nn.ModuleList,
        student_heads: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        targets: list[torch.Tensor],
        bg_valid_flags: list[bool] | None = None,
        ignore_boxes: list[torch.Tensor] | None = None,
        teacher_scores: _Pyramid | None = None,
        student_heads_aux: _Pyramid | None = None,
        kd_logit_scale: float = 1.0,
        teacher_boxes: _Pyramid | None = None,
        assignments: DetectionAssignments | None = None,
        disable_kd_anneal: bool = False,
        *,
        o2m_logit_ratio: float | None = None,
    ) -> torch.Tensor:
        """Combine FP32 feature loss with optional logit and positive box distillation.

        Args:
            student_neck: Student `(p3, p4, p5)` `[B, 32, H_s, W_s]` tensors.
            teacher_neck: Origin-aligned teacher `(t3, t4, t5)` `[B, 56, H_s, W_s]` tensors.
            adapters: Three bias-free `nn.Linear(32, 56, bias=False)` modules.
            student_heads: Student `(h3, h4, h5)` prediction heads (channel 0 = face logit).
            targets: Per-image `[M_b, >=4]` target tensors in destination pixel coordinates.
            bg_valid_flags: Optional per-image flags indicating full-scene negative validity.
            ignore_boxes: Per-image regions excluded from hard negatives and prediction losses.
            teacher_scores: Optional maximum-anchor probabilities at each stride.
            student_heads_aux: Optional second branch sharing prediction losses equally.
            kd_logit_scale: Annealing multiplier for logit and box distillation.
            teacher_boxes: Native pixel xyxy maps paired with teacher scores for assigned KD.
            assignments: Detached matcher state for GT-associated native prediction KD.
            disable_kd_anneal: Keep full logit and box strength during short training stages.
            o2m_logit_ratio: Enable O2M-guided hard negatives and set the independent
                O2M logit gradient ratio to supervised QFL. None uses pooled KD.

        Returns:
            Scalar FP32 distillation loss tensor.

        Raises:
            ValueError: If supervised prediction KD is invoked without matcher state.
        """
        if teacher_boxes is not None and teacher_scores is None:
            raise ValueError("Native teacher box KD requires associated scores")
        if teacher_scores is not None and assignments is None:
            raise ValueError("Prediction distillation requires detached assignments")
        if o2m_logit_ratio is not None and teacher_scores is None:
            raise ValueError("O2M hard-negative mining requires native teacher scores")
        device = student_neck[0].device
        bsz = student_neck[0].shape[0]
        strides = _STRIDES
        zero = torch.zeros((), device=device, dtype=torch.float32)
        if disable_kd_anneal:
            kd_logit_scale = 1.0

        level_shapes = [
            (int(f.shape[2]), int(f.shape[3]), st) for f, st in zip(student_neck, strides)
        ]
        if assignments is not None:
            protected = assignments.o2m.positive | assignments.tiny_halo
            if assignments.o2o is not None:
                protected = protected | assignments.o2o.positive
            allowed = assignments.valid & ~protected
            unassigned = allowed.split([h * w for h, w, _ in level_shapes], dim=1)
        s_flat = [
            f.permute(0, 2, 3, 1).reshape(bsz, -1, f.shape[1]) for f in student_neck
        ]
        t_flat = [
            f.to(dtype=torch.float32).permute(0, 2, 3, 1).reshape(bsz, -1, f.shape[1])
            for f in teacher_neck
        ]
        mining_heads = (
            student_heads_aux if o2m_logit_ratio is not None and student_heads_aux is not None
            else student_heads
        )
        p_flat = [
            torch.sigmoid(h[:, 0].detach().to(dtype=torch.float32)).reshape(bsz, -1)
            for h in mining_heads
        ]
        axis_bounds = [
            self._get_axis_bounds(device, hh, ww, st) for hh, ww, st in level_shapes
        ]

        # Single batched H2D transfer for all GT boxes across the batch.
        box_chunks_raw: list[torch.Tensor] = []
        b_id_chunks_raw: list[torch.Tensor] = []
        for b, tgt in enumerate(targets):
            if tgt.numel() > 0 and tgt.shape[0] > 0:
                box_chunks_raw.append(tgt[:, 0:4].to(dtype=torch.float32))
                b_id_chunks_raw.append(
                    torch.full((int(tgt.shape[0]),), b, device=tgt.device, dtype=torch.long)
                )

        fg_counts = [
            torch.zeros((bsz, hh * ww), device=device, dtype=torch.float32)
            for hh, ww, _ in level_shapes
        ]
        face_masks = [torch.zeros_like(counts) for counts in fg_counts]
        token_bounds = [0, 0, 0]
        if box_chunks_raw:
            boxes = torch.cat(box_chunks_raw, dim=0)
            if device.type == "cuda":
                if boxes.device.type == "cpu":
                    sizes = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1).double().numpy()
                    token_bounds = [int((np.ceil(1.25 * sizes / stride) + 2).prod(1).sum())
                                    for stride in strides]
                else:
                    token_bounds = [counts.numel() for counts in fg_counts]
            # Check loader-owned coordinates before upload. An in-grid center
            # overlaps at least 0.625 px per axis even at a corner, so its
            # normalized area is >= (0.625 / 32)**2, well above 1e-6.
            check_fallback = True
            check_wide_ties = True
            if boxes.device.type == "cpu":
                corners = boxes.detach().numpy().reshape(-1, 2)
                max_x, max_y = corners.max(axis=0)
                # Below this conservative bound an FP32 rounding interval is
                # narrower than the gap to a second-neighbour cell (stride >= 8).
                check_wide_ties = bool(np.abs(corners).max() > 8192)
                check_fallback = not (
                    corners.min() >= 0.0
                    and all(max_x <= ww * st and max_y <= hh * st for hh, ww, st in level_shapes)
                )
            boxes_all = boxes.to(device=device, dtype=torch.float32, non_blocking=True)
            b_ids_all = torch.cat(b_id_chunks_raw, dim=0).to(device=device, dtype=torch.long, non_blocking=True)
            g_total = int(boxes_all.shape[0])

            with torch.no_grad():
                bw = torch.clamp(boxes_all[:, 2] - boxes_all[:, 0], min=1.0)
                bh = torch.clamp(boxes_all[:, 3] - boxes_all[:, 1], min=1.0)
                scale_sz = torch.sqrt(bw * bh)
                # Cap per-face mass before normalizing across the batch, then
                # distribute each face's share across its levels and cells.
                max_weight = 2.0 if o2m_logit_ratio is not None else 4.0
                w_g = torch.clamp(32.0 / scale_sz, min=1.0, max=max_weight)
                inv_w_sum = 1.0 / torch.clamp(w_g.sum(), min=1e-6)

                cx = 0.5 * (boxes_all[:, 0] + boxes_all[:, 2])
                cy = 0.5 * (boxes_all[:, 1] + boxes_all[:, 3])
                exp_boxes = torch.stack(
                    (cx - 0.625 * bw, cy - 0.625 * bh, cx + 0.625 * bw, cy + 0.625 * bh),
                    dim=-1,
                )

                r_p3 = (scale_sz < 64.0).to(torch.float32)
                r_p4 = ((scale_sz >= 24.0) & (scale_sz < 160.0)).to(torch.float32)
                r_p5 = (scale_sz >= 64.0).to(torch.float32)
                r_raw = torch.stack((r_p3, r_p4, r_p5), dim=-1)
                r_sum = r_raw.sum(dim=-1, keepdim=True)
                r_raw = torch.where(
                    r_sum > 0.0,
                    r_raw,
                    (torch.arange(3, device=device) == 0).float().expand_as(r_raw),
                )
                r_gs = r_raw / torch.clamp(r_raw.sum(dim=-1, keepdim=True), min=1e-6)

                cell_weights_per_scale: list[torch.Tensor] = []
                for s_idx, ((hh, ww, st), ax) in enumerate(zip(level_shapes, axis_bounds)):
                    n_s = hh * ww
                    inv_cell_area = 1.0 / float(st * st)
                    xs_lo, xs_hi, ccx, ys_lo, ys_hi, ccy = ax
                    cell_w_s = torch.zeros((bsz, n_s), device=device, dtype=torch.float32)

                    # Chunk=256 keeps `[256, 6400]` (`6.5 MB`) strictly resident in L2 cache.
                    for g0 in range(0, g_total, 256):
                        g1 = min(g_total, g0 + 256)
                        eb_c = exp_boxes[g0:g1]
                        bid_c = b_ids_all[g0:g1]
                        if teacher_scores is not None:
                            region = boxes_all[g0:g1]
                            overlap_x = (region[:, :1] < xs_hi) & (region[:, 2:3] > xs_lo)
                            overlap_y = (region[:, 1:2] < ys_hi) & (region[:, 3:4] > ys_lo)
                            inside = (overlap_y[:, :, None] & overlap_x[:, None, :]).flatten(1)
                            face_masks[s_idx].index_add_(0, bid_c, inside.float())
                        ox = torch.clamp(
                            torch.minimum(eb_c[:, 2:3], xs_hi[None, :])
                            - torch.maximum(eb_c[:, 0:1], xs_lo[None, :]),
                            min=0.0,
                        )
                        oy = torch.clamp(
                            torch.minimum(eb_c[:, 3:4], ys_hi[None, :])
                            - torch.maximum(eb_c[:, 1:2], ys_lo[None, :]),
                            min=0.0,
                        )
                        a_gi = (oy[:, :, None] * ox[:, None, :]).reshape(-1, n_s) * inv_cell_area
                        if check_fallback:
                            raw_asum = (oy.sum(dim=1) * ox.sum(dim=1)) * inv_cell_area
                            _apply_nearest_fallback_(
                                a_gi, raw_asum, cx[g0:g1], cy[g0:g1], ccx, ccy, st,
                                check_wide_ties=check_wide_ties,
                            )

                        elig_c = (r_gs[g0:g1, s_idx : s_idx + 1] > 0.0).to(torch.float32)
                        a_gi = a_gi * elig_c
                        fg_counts[s_idx].index_add_(0, bid_c, (a_gi > 1e-6).to(torch.float32))
                        asum = a_gi.sum(dim=1)
                        has_s = (asum > 1e-6).to(torch.float32)
                        row_coeff = (
                            (w_g[g0:g1] * inv_w_sum)
                            * r_gs[g0:g1, s_idx]
                            * has_s
                            / torch.clamp(asum, min=1e-6)
                        )
                        cell_w_s.index_add_(0, bid_c, a_gi * row_coeff.unsqueeze(1))
                    cell_weights_per_scale.append(cell_w_s)

        else:
            cell_weights_per_scale = [torch.zeros_like(counts) for counts in fg_counts]
            boxes_all = zero.new_empty((0, 4))
            b_ids_all = zero.new_empty(0, dtype=torch.long)

        loss_fg = zero
        bg_ok_vec = (
            torch.ones((bsz,), device=device, dtype=torch.bool)
            if bg_valid_flags is None
            else torch.tensor(bg_valid_flags, dtype=torch.bool).to(device, non_blocking=True)
        )
        ign_chunks_raw: list[torch.Tensor] = []
        ign_bids_raw: list[torch.Tensor] = []
        if ignore_boxes is not None:
            for b, ign in enumerate(ignore_boxes):
                if ign.numel() > 0:
                    ib = ign.to(dtype=torch.float32).reshape(-1, 4)
                    ign_chunks_raw.append(ib)
                    ign_bids_raw.append(
                        torch.full((int(ib.shape[0]),), b, device=ign.device, dtype=torch.long)
                    )
        ign_all = (
            torch.cat(ign_chunks_raw, dim=0).to(device=device, dtype=torch.float32, non_blocking=True)
            if ign_chunks_raw
            else None
        )
        ign_b_all = (
            torch.cat(ign_bids_raw, dim=0).to(device=device, dtype=torch.long, non_blocking=True)
            if ign_bids_raw
            else None
        )

        # Reuse the O2M all-GT reduction when distilling logits. A second pass
        # over crowded images would dwarf the sparse feature projection.
        mining = None
        confident = None
        threshold, negative_weight = self.hard_neg_threshold, self.hard_neg_weight
        if o2m_logit_ratio is not None and teacher_scores is not None:
            mining = _mining_geometry(
                mining_heads, teacher_scores, boxes_all, b_ids_all, assignments.o2m.overlap
            )
            confident = _confident_background(mining.teacher_peak, mining.o2m_overlap[0]).split(
                [h * w for h, w, _ in level_shapes], dim=1
            )
            threshold, negative_weight = 0.20, 0.50

        # Bound the number of hard negatives independently for each image and level.
        hn_sum = torch.zeros((), device=device, dtype=torch.float32)
        hn_cnt = torch.zeros((), device=device, dtype=torch.float32)
        per_img_fg = (
            fg_counts[0].gt(0).sum(dim=1)
            + fg_counts[1].gt(0).sum(dim=1)
            + fg_counts[2].gt(0).sum(dim=1)
        )
        per_img_lvl_cap = torch.clamp(
            (self.hard_neg_ratio * torch.clamp(per_img_fg, min=1)) // 3, min=4, max=96
        )
        max_k_global = 96
        background = []
        valid_levels = []

        for s_idx, ((hh, ww, stride), ax) in enumerate(zip(level_shapes, axis_bounds)):
            n_s = hh * ww
            with torch.no_grad():
                probs_s = p_flat[s_idx]
                fg_mask_s = fg_counts[s_idx] > 0.0
                if ign_all is not None and ign_b_all is not None:
                    xs_lo, xs_hi, _, ys_lo, ys_hi, _ = ax
                    iox = (
                        torch.minimum(ign_all[:, 2:3], xs_hi[None, :])
                        - torch.maximum(ign_all[:, 0:1], xs_lo[None, :])
                    ) > 0.0
                    ioy = (
                        torch.minimum(ign_all[:, 3:4], ys_hi[None, :])
                        - torch.maximum(ign_all[:, 1:2], ys_lo[None, :])
                    ) > 0.0
                    ov = (ioy[:, :, None] & iox[:, None, :]).reshape(-1, n_s).to(torch.float32)
                    ign_cnt = torch.zeros((bsz, n_s), device=device, dtype=torch.float32)
                    ign_cnt.index_add_(0, ign_b_all, ov)
                    in_ign_s = ign_cnt > 0.0
                else:
                    in_ign_s = torch.zeros((bsz, n_s), device=device, dtype=torch.bool)

                valid = bg_ok_vec[:, None] & ~in_ign_s
                valid_levels.append(valid)
                safe_bg = valid & (face_masks[s_idx] == 0)
                if assignments is not None:
                    safe_bg = safe_bg & unassigned[s_idx]
                if teacher_scores is not None:
                    background.append(safe_bg)
                hn_valid = safe_bg if assignments is not None else valid
                if confident is not None:
                    hn_valid = hn_valid & confident[s_idx]
                cand_hn = hn_valid & (probs_s > threshold) & ~fg_mask_s
                k_eff = min(max_k_global, n_s)
                masked_p = torch.where(cand_hn, probs_s, torch.full_like(probs_s, -1.0))
                top_p, top_idx = torch.topk(masked_p, k=k_eff, dim=1, largest=True)
                rank_grid = torch.arange(k_eff, device=device).unsqueeze(0)
                keep_top = (top_p > 0.0) & (rank_grid < per_img_lvl_cap.unsqueeze(1))
                keep_f = keep_top.to(torch.float32)
                cell_w_s = cell_weights_per_scale[s_idx]
                hn_w_s = torch.zeros_like(cell_w_s).scatter_(1, top_idx, keep_f)
                active_mask_s = (cell_w_s > 0.0) | (hn_w_s > 0.0)
                if device.type == "cuda":
                    capacity = min(bsz * n_s, token_bounds[s_idx] + bsz * k_eff)
                    slots = torch.nonzero_static(active_mask_s, size=capacity, fill_value=-1)
                    valid_slot = slots[:, 0] >= 0
                    active_idx = slots.clamp_min(0).unbind(1)
                else:
                    active_idx = torch.where(active_mask_s)
                hn_cnt = hn_cnt + keep_f.sum()

            # Empty gathers still connect every student and adapter to autograd.
            s_act = s_flat[s_idx][active_idx]
            t_act = t_flat[s_idx][active_idx]
            z_act = adapters[s_idx](s_act.float())
            ell_act = 1.0 - (
                _safe_l2_normalize_fp32(z_act) * _safe_l2_normalize_fp32(t_act)
            ).sum(dim=-1)
            if device.type == "cuda":
                ell_act = ell_act * valid_slot
            loss_fg = loss_fg + (ell_act * cell_w_s[active_idx]).sum()
            hn_sum = hn_sum + (ell_act * hn_w_s[active_idx]).sum()

        loss_hn = torch.where(
            hn_cnt > 0.0,
            negative_weight * (hn_sum / torch.clamp(hn_cnt, min=1.0)),
            zero,
        )
        feature_loss = loss_fg + loss_hn
        if teacher_scores is None or assignments is None:
            return feature_loss
        predictions = native_prediction_loss(
            student_heads, student_heads_aux, teacher_scores, teacher_boxes,
            assignments, torch.cat(background, 1), torch.cat(valid_levels, 1),
            boxes_all, b_ids_all, o2m_logit_ratio=o2m_logit_ratio, mining=mining,
        )
        return feature_loss + kd_logit_scale * predictions
