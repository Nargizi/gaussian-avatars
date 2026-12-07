"""Shared gsplat API: mpsplat on macOS, upstream gsplat elsewhere."""

import torch
from gsplat import rasterization


def render_splats(
    splats: dict[str, torch.Tensor],
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int = 0,
):
    colors = torch.cat(
        [splats["sh0"], splats["shN"]], dim=1
    )

    renders, alphas, meta = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=splats["scales"].exp(),
        opacities=splats["opacities"].sigmoid(),
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=sh_degree,
        render_mode="RGB",
    )

    return renders, alphas, meta
