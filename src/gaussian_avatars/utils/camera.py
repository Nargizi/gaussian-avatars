from __future__ import annotations
import math
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F
from scipy.spatial.transform import RigidTransform


def make_intrinsics(width, height, fov=60):
    """Build pinhole intrinsics from a horizontal field of view in degrees."""
    f = width / (2 * math.tan(math.radians(fov) / 2))

    return torch.tensor([
        [f, 0, width / 2],
        [0, f, height / 2],
        [0, 0, 1],
    ], dtype=torch.float32)


def look_at(eye, target, up):
    """Return a world-to-camera matrix with right, down, forward axes."""
    forward = F.normalize(target - eye, dim=0)
    right = F.normalize(
        torch.cross(forward, up, dim=0), dim=0
    )
    down = torch.cross(forward, right, dim=0)

    R = torch.stack([right, down, forward])

    viewmat = torch.eye(4, device=eye.device, dtype=eye.dtype)
    viewmat[:3, :3] = R
    viewmat[:3, 3] = -R @ eye

    return viewmat


@dataclass
class Camera:
    """Camera axes: +X right, +Y down, +Z forward (OpenCV/gsplat)."""

    intrinsics: torch.Tensor
    width: int
    height: int
    tf_world_from_camera: RigidTransform = field(default_factory=RigidTransform.identity)

    @property
    def tf_camera_from_world(self) -> RigidTransform:
        return self.tf_world_from_camera.inv()

    @property
    def viewmat(self) -> torch.Tensor:
        return torch.as_tensor(
            self.tf_camera_from_world.as_matrix(),
            device=self.intrinsics.device, dtype=self.intrinsics.dtype,
        )

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> Camera:
        return replace(self, intrinsics=self.intrinsics.to(device=device, dtype=dtype))

    def look_at(self, eye, target, up=(0., 1., 0.)) -> Camera:
        vectors = [torch.as_tensor(v, dtype=torch.float64, device="cpu")
                   for v in (eye, target, up)]
        eye, target, up = vectors
        view = look_at(eye, target, up).detach().numpy()
        return replace(self, tf_world_from_camera=RigidTransform.from_matrix(view).inv())
