from gaussian_avatars.splats import GaussianSplats


def combine_splats(*splats: GaussianSplats) -> GaussianSplats:
    """Combine collections using GaussianSplats.combine."""
    if not splats:
        raise ValueError("At least one splat collection is required")
    return splats[0].combine(*splats[1:])
