"""EMA updates over active student parameters and live normalization buffers."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
from workloads.detection import RepBlazeDetector

__all__: tuple[str, ...] = ("ModelEma",)


class ModelEma:
    """Exponential moving average of parameters and BatchNorm statistics in FP32.

    Attributes:
        ema: Shadow `RepBlazeDetector` maintained in eval mode in FP32.
        updates: Number of completed EMA updates.
    """

    def __init__(
        self, model: RepBlazeDetector, decay: float | None = None, *, stage: str = "a"
    ) -> None:
        """Clone `model` into an eval-mode FP32 shadow copy.

        Args:
            model: Live training `RepBlazeDetector`.
            decay: Asymptotic EMA decay rate.
            stage: Select immutable buffers and projection rows for A2 and B.
        """
        # Even a weighted average of identical floats can round to a new value.
        # Exclude frozen state from arithmetic instead of relying on cancellation.
        self._stage = stage
        self._rows: dict[str, slice | None] | None = None
        if stage in ("a2", "b"):
            self._select_active(model)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = (0.996 if stage == "a2" else 0.9988) if decay is None else decay
        self.updates = 0
        self._paired_key: tuple[int, torch.device, torch.dtype, tuple[int, ...]] | None = None
        self._ema_floats: list[torch.Tensor] = []
        self._src_floats: list[torch.Tensor] = []
        self._int_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _select_active(self, model: nn.Module) -> None:
        self._rows = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            rows = None
            if ".reg_pred." in name:
                rows = slice(None, 19) if self._stage == "a2" else slice(19, None)
            self._rows[name] = rows
        if self._stage == "a2":
            for prefix, module in model.named_modules():
                if isinstance(module, nn.BatchNorm2d) and module.training:
                    for key, _ in module.named_buffers(recurse=False):
                        self._rows[f"{prefix}.{key}"] = None
        self._paired_key = None

    def refresh_phase(self, model: nn.Module) -> None:
        """Rebind EMA to the active affine parameters and running statistics.

        Args:
            model: Live student after applying the epoch's batch normalization policy.
        """
        if self._stage == "a2":
            self._select_active(model)

    def _active_state(self, model: nn.Module) -> dict[str, torch.Tensor]:
        state = model.state_dict()
        if self._rows is None:
            return state
        return {name: state[name] if rows is None else state[name][rows]
                for name, rows in self._rows.items()}

    @torch.no_grad()
    def update(self, model: RepBlazeDetector) -> None:
        """Blend current `model` state into `self.ema` via fused `_foreach` multi-tensor ops.

        Args:
            model: Live training `RepBlazeDetector`.
        """
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-float(self.updates) / 600.0))

        ema_p0 = next(self.ema.parameters(), None)
        src_p0 = next(model.parameters(), None)
        can_foreach = (
            ema_p0 is not None
            and src_p0 is not None
            and ema_p0.device == src_p0.device
            and ema_p0.dtype == src_p0.dtype
        )
        if can_foreach:
            # assign=True can replace a single tensor on either side. Visit
            # each module once and read addresses only, never device values.
            pointers = tuple(
                tensor.data_ptr()
                for root in (model, self.ema)
                for module in root.modules()
                for registry in (module._parameters, module._buffers)
                for tensor in registry.values()
                if tensor is not None
            )
            cache_key = (id(model), ema_p0.device, ema_p0.dtype, pointers)
            if self._paired_key != cache_key:
                msd = self._active_state(model)
                esd = self._active_state(self.ema)
                ema_fl: list[torch.Tensor] = []
                src_fl: list[torch.Tensor] = []
                ints: list[tuple[torch.Tensor, torch.Tensor]] = []
                same_layout = True
                for k, v in esd.items():
                    s = msd[k]
                    if v.device != s.device:
                        same_layout = False
                        break
                    if v.dtype.is_floating_point:
                        if v.dtype != s.dtype:
                            same_layout = False
                            break
                        ema_fl.append(v)
                        src_fl.append(s.detach())
                    else:
                        ints.append((v, s.detach()))
                if same_layout:
                    self._ema_floats = ema_fl
                    self._src_floats = src_fl
                    self._int_pairs = ints
                    self._paired_key = cache_key
                else:
                    self._paired_key = None

            if self._paired_key == cache_key:
                if self._ema_floats:
                    torch._foreach_mul_(self._ema_floats, d)
                    torch._foreach_add_(self._ema_floats, self._src_floats, alpha=1.0 - d)
                for dst_b, src_b in self._int_pairs:
                    dst_b.copy_(src_b)
                return

        msd = self._active_state(model)
        for k, v in self._active_state(self.ema).items():
            if v.dtype.is_floating_point:
                src = msd[k].detach().to(device=v.device, dtype=v.dtype)
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(msd[k].detach().to(device=v.device))
