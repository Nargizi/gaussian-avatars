from scipy.spatial.transform import RigidTransform

from gaussian_avatars.splats import GaussianSplats


def transform_splats(
    splats: GaussianSplats, transform: RigidTransform
) -> GaussianSplats:
    return splats.transform(transform)


def scale_splats(splats: GaussianSplats, scale: float, pivot=None) -> GaussianSplats:
    return splats.scale(scale, pivot=pivot)
