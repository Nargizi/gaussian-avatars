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
        "opacities": read_fields(["opacity"]).squeeze(-1),
        "sh0": read_fields([f"f_dc_{i}" for i in range(3)]).unsqueeze(1),
        "shN": shN,
    })
