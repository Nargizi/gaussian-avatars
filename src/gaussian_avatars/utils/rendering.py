"""Shared gsplat API: mpsplat on macOS, upstream gsplat elsewhere."""

import torch
from gsplat import rasterization, rasterize_to_pixels
from typing import Literal

from gaussian_avatars.splats import GaussianSplats
from gaussian_avatars.utils.camera import Camera


def render_splats(
    splats: GaussianSplats,
    camera: Camera,
    sh_degree: int = 0,
    *,
    render_mode: Literal["RGB", "D", "ED", "RGB+D", "RGB+ED"] = "RGB",
):
    """Depth is camera Z in scene units; combined modes put depth last.

    D is accumulated depth; ED is normalized by opacity. Mask using alphas.
    """
    camera = camera.to(splats.means.device, splats.means.dtype)
    colors = splats.sh0 if sh_degree == 0 else torch.cat(
        [splats.sh0, splats.shN[:, :(sh_degree + 1) ** 2 - 1]], dim=1
    )
    mps_depth = splats.means.device.type == "mps" and render_mode != "RGB"

    renders, alphas, meta = rasterization(
        means=splats.means,
        quats=splats.quats,
        scales=splats.scales.exp(),
        opacities=splats.opacities.sigmoid(),
        colors=colors,
        viewmats=camera.viewmat.unsqueeze(0),
        Ks=camera.intrinsics.unsqueeze(0),
        width=camera.width,
        height=camera.height,
        sh_degree=sh_degree,
        render_mode="RGB" if mps_depth else render_mode,
        packed=splats.means.device.type == "cuda",
    )

    if mps_depth:
        # The native MPS kernel requires three channels; composite Z as RGB.
        depth, _ = rasterize_to_pixels(
            means2d=meta["means2d"],
            conics=meta["conics"],
            colors=meta["depths"][..., None].expand(-1, -1, 3),
            opacities=meta["opacities"],
            image_width=camera.width,
            image_height=camera.height,
            tile_size=meta["tile_size"],
            isect_offsets=meta["isect_offsets"],
            flatten_ids=meta["flatten_ids"],
            packed=False,
        )
        depth = depth[..., :1]
        if render_mode in ("ED", "RGB+ED"):
            depth = depth / alphas.clamp_min(1e-10)
        renders = torch.cat([renders, depth], dim=-1) if render_mode.startswith("RGB+") else depth

    return renders, alphas, meta
