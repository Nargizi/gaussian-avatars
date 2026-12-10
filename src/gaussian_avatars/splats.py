"""Gaussian parameters: log-scales, opacity logits, and wxyz quaternions."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import math

import torch
import torch.nn.functional as F
from scipy.spatial.transform import RigidTransform


@dataclass
class GaussianSplats:
    means: torch.Tensor
    scales: torch.Tensor
    quats: torch.Tensor
    opacities: torch.Tensor
    sh0: torch.Tensor
    shN: torch.Tensor

    def __len__(self) -> int:
        return len(self.means)

    def to_dict(self) -> dict[str, torch.Tensor]:
        """Return a shallow dictionary of the parameter tensors."""
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def to(
        self, device: str | torch.device, dtype: torch.dtype | None = None
    ) -> GaussianSplats:
        return replace(self, **{
            key: value.to(device=device, dtype=dtype)
            for key, value in self.to_dict().items()
        })

    def scale(
        self, factor: float, pivot: torch.Tensor | None = None
    ) -> GaussianSplats:
        """Uniformly scale around a pivot (origin by default)."""
        if not math.isfinite(factor) or factor <= 0:
            raise ValueError("factor must be finite and positive")
        pivot = self.means.new_zeros(3) if pivot is None else torch.as_tensor(
            pivot, dtype=self.means.dtype, device=self.means.device
        )
        return replace(
            self,
            means=pivot + factor * (self.means - pivot),
            scales=self.scales + math.log(factor),
        )

    def transform(self, transform: RigidTransform, rotate_sh: bool = False) -> GaussianSplats:
        """Apply rigid motion to centers and orientations; SH is unchanged.
            TODO: We need to implement sh rotation """

        if transform.as_matrix().shape != (4, 4):
            raise ValueError("Pass one rigid transform, not a batch of transforms.")
        translation, rotation = transform.as_components()
        R = torch.as_tensor(
            rotation.as_matrix(), dtype=self.means.dtype, device=self.means.device
        )
        t = torch.as_tensor(
            translation, dtype=self.means.dtype, device=self.means.device
        )
        q_R = torch.as_tensor(
            rotation.as_quat(scalar_first=True),
            dtype=self.quats.dtype, device=self.quats.device,
        )
        q = F.normalize(self.quats, dim=-1)
        w_R, v_R = q_R[:1], q_R[1:].expand_as(q[:, 1:])
        w, v = q[:, :1], q[:, 1:]
        # World-space rotation left-multiplies the local quaternion (wxyz).
        quats = torch.cat([
            w_R * w - (v_R * v).sum(dim=-1, keepdim=True),
            w_R * v + w * v_R + torch.cross(v_R, v, dim=-1),
        ], dim=-1)
        return replace(
            self, means=self.means @ R.T + t, quats=F.normalize(quats, dim=-1)
        )

    def combine(self, *others: GaussianSplats) -> GaussianSplats:
        """Concatenate compatible collections, padding lower SH degrees."""
        splats = (self, *others)
        max_sh = max(s.shN.shape[1] for s in splats)
        combined = {
            key: torch.cat([getattr(s, key) for s in splats], dim=0)
            for key in ("means", "scales", "quats", "opacities", "sh0")
        }
        combined["shN"] = torch.cat([
            F.pad(s.shN, (0, 0, 0, max_sh - s.shN.shape[1])) for s in splats
        ], dim=0)
        return replace(self, **combined)
