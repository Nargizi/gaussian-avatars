import math

import torch
import torch.nn.functional as F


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
