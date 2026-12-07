import torch
import torch.nn.functional as F
from scipy.spatial.transform import RigidTransform


def transform_splats(
    splats: dict[str, torch.Tensor],
    transform: RigidTransform,
) -> dict[str, torch.Tensor]:
    """Apply one SciPy rigid transform to Gaussian centers and orientations.

    Return a new dictionary, preserving tensor device and dtype. Unchanged
    fields share tensors with the input; no input tensors are modified.
    Higher-order SH coefficients are not rotated (render with SH degree 0).
    """
    if not isinstance(transform, RigidTransform):
        raise TypeError("transform must be a scipy.spatial.transform.RigidTransform")
    if transform.as_matrix().shape != (4, 4):
        raise ValueError("Pass one rigid transform, not a batch of transforms.")

    translation, rotation = transform.as_components()
    means = splats["means"]
    R = torch.as_tensor(rotation.as_matrix(), dtype=means.dtype, device=means.device)
    t = torch.as_tensor(translation, dtype=means.dtype, device=means.device)

    quats = splats["quats"]
    q_R = torch.as_tensor(
        rotation.as_quat(scalar_first=True), dtype=quats.dtype, device=quats.device
    )
    q = F.normalize(quats, dim=-1)
    # Hamilton product q_R * q: apply the existing local rotation first,
    # then the new world-space rotation. Both quaternions use wxyz.
    w_R, v_R = q_R[:1], q_R[1:].expand_as(q[:, 1:])
    w, v = q[:, :1], q[:, 1:]
    rotated_quats = torch.cat([
        w_R * w - (v_R * v).sum(dim=-1, keepdim=True),
        w_R * v + w * v_R + torch.cross(v_R, v, dim=-1),
    ], dim=-1)

    return {
        **splats,
        "means": means @ R.T + t,
        "quats": F.normalize(rotated_quats, dim=-1),
    }
