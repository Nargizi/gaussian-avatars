import numpy as np
import torch
from plyfile import PlyData

from gaussian_avatars.splats import GaussianSplats


def load_ply_to_splats(path: str) -> GaussianSplats:
    vertices = PlyData.read(path)["vertex"].data
    n = len(vertices)

    def read_fields(names):
        return torch.tensor(
            np.stack([vertices[name] for name in names], axis=-1),
            dtype=torch.float32,
        )

    if "opacity" in vertices.dtype.names:
        opacities = read_fields(["opacity"]).squeeze(-1)
    elif "opacity_linear" in vertices.dtype.names:
        alpha = read_fields(["opacity_linear"]).squeeze(-1)
        if not torch.isfinite(alpha).all() or ((alpha < 0) | (alpha > 1)).any():
            raise ValueError("opacity_linear values must be finite and between 0 and 1")
        # Keep endpoint values finite in the model's logit representation.
        opacities = torch.logit(alpha, eps=torch.finfo(alpha.dtype).eps)
    else:
        raise ValueError("PLY must contain 'opacity' (logits) or 'opacity_linear' (0–1)")

    sh_names = sorted(
        (name for name in vertices.dtype.names
         if name.startswith("f_rest_")),
        key=lambda name: int(name.split("_")[-1]),
    )

    shN = (
        read_fields(sh_names).reshape(n, 3, -1).transpose(1, 2)
        if sh_names
        else torch.empty(n, 0, 3)
    )

    return GaussianSplats(**{
        "means": read_fields(["x", "y", "z"]),
        "scales": read_fields([f"scale_{i}" for i in range(3)]),
        "quats": read_fields([f"rot_{i}" for i in range(4)]),
        "opacities": opacities,
        "sh0": read_fields([f"f_dc_{i}" for i in range(3)]).unsqueeze(1),
        "shN": shN,
    })
