from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import RigidTransform, Rotation
import torch

from gaussian_avatars.splats import GaussianSplats
from gaussian_avatars.utils.io import load_ply_to_splats
from gaussian_avatars.utils.rendering import render_splats
from gaussian_avatars.utils.splats import combine_splats
from gaussian_avatars.utils.transforms import scale_splats, transform_splats


def sample(sh=0):
    return GaussianSplats(
        means=torch.tensor([[1., 2., 3.], [-1., 0., 2.]], dtype=torch.float64),
        scales=torch.tensor([[.1, -.2, -.4], [-.3, .2, -.1]], dtype=torch.float64),
        quats=torch.tensor([[1., .2, .3, .4], [.2, 1., .4, .3]], dtype=torch.float64),
        opacities=torch.tensor([0., 2.], dtype=torch.float64),
        sh0=torch.ones(2, 1, 3, dtype=torch.float64),
        shN=torch.ones(2, sh, 3, dtype=torch.float64),
    )


class GaussianSplatsTests(unittest.TestCase):
    def test_scale_pivot_sizes_and_inputs(self):
        splats = sample()
        before = {k: v.clone() for k, v in splats.to_dict().items()}
        pivot = splats.means[0]
        scaled = scale_splats(splats, 2.5, pivot)
        torch.testing.assert_close(scaled.means[0], pivot)
        torch.testing.assert_close(scaled.means - pivot, 2.5 * (splats.means - pivot))
        torch.testing.assert_close(scaled.scales.exp(), 2.5 * splats.scales.exp())
        self.assertIs(scaled.quats, splats.quats)
        for key, value in before.items():
            torch.testing.assert_close(splats.to_dict()[key], value)
        for factor in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                splats.scale(factor)

    def test_rigid_transform_covariance_and_inverse(self):
        splats = sample()
        r = Rotation.from_euler('xyz', [23, -41, 17], degrees=True)
        tf = RigidTransform.from_components([1., -2., 3.], r)
        result = transform_splats(splats, tf)
        np.testing.assert_allclose(result.means, tf.apply(splats.means), atol=1e-12)

        def covariance(s):
            R = Rotation.from_quat(s.quats.numpy(), scalar_first=True).as_matrix()
            return (R * s.scales.exp().numpy()[:, None, :] ** 2) @ R.transpose(0, 2, 1)

        np.testing.assert_allclose(
            covariance(result), r.as_matrix() @ covariance(splats) @ r.as_matrix().T,
            atol=1e-12,
        )
        torch.testing.assert_close(result.transform(tf.inv()).means, splats.means)
        self.assertIs(result.scales, splats.scales)
        self.assertIs(result.shN, splats.shN)
        self.assertIsNot(result.means, splats.means)

    def test_combine_order_and_sh_padding(self):
        first, second = sample(), sample(sh=3)
        second = replace(second, means=second.means + 10)
        combined = combine_splats(first, second)
        self.assertEqual(len(combined), 4)
        torch.testing.assert_close(combined.means[:2], first.means)
        torch.testing.assert_close(combined.means[2:], second.means)
        torch.testing.assert_close(combined.shN[:2], torch.zeros(2, 3, 3, dtype=torch.float64))
        torch.testing.assert_close(combined.shN[2:], second.shN)
        self.assertEqual(first.shN.shape, (2, 0, 3))

    def test_device_dtype_and_chaining(self):
        splats = sample()
        result = splats.scale(2).transform(RigidTransform.identity()).to('cpu', torch.float32)
        self.assertIsInstance(result, GaussianSplats)
        for tensor in result.to_dict().values():
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.device.type, 'cpu')
        self.assertEqual(splats.means.dtype, torch.float64)

    def test_loader_returns_class_and_preserves_ply_conventions(self):
        names = ['x', 'y', 'z'] + [f'scale_{i}' for i in range(3)]
        names += [f'rot_{i}' for i in range(4)] + ['opacity']
        names += [f'f_dc_{i}' for i in range(3)] + [f'f_rest_{i}' for i in range(9)]
        vertices = np.zeros(2, dtype=[(name, 'f4') for name in names])
        vertices['x'], vertices['opacity'], vertices['scale_0'], vertices['rot_0'] = 1, 2, -3, 1
        for i in range(9):
            vertices[f'f_rest_{i}'] = i
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'input.ply'
            PlyData([PlyElement.describe(vertices, 'vertex')]).write(path)
            result = load_ply_to_splats(str(path))
        self.assertIsInstance(result, GaussianSplats)
        torch.testing.assert_close(result.means[:, 0], torch.ones(2))
        torch.testing.assert_close(result.scales[:, 0], torch.full((2,), -3.))
        torch.testing.assert_close(result.opacities, torch.full((2,), 2.))
        torch.testing.assert_close(result.shN[0], torch.arange(9.).reshape(3, 3).T)

    def test_renderer_accepts_class_and_legacy_dictionary(self):
        splats = sample()
        for value in (splats, splats.to_dict()):
            with patch('gaussian_avatars.utils.rendering.rasterization', return_value=(1, 2, 3)) as render:
                result = render_splats(value, torch.eye(4)[None], torch.eye(3)[None], 8, 8)
                self.assertEqual(result, (1, 2, 3))
                kwargs = render.call_args.kwargs
                self.assertIs(kwargs['means'], splats.means)
                torch.testing.assert_close(kwargs['scales'], splats.scales.exp())
                torch.testing.assert_close(kwargs['opacities'], splats.opacities.sigmoid())


if __name__ == '__main__':
    unittest.main()
