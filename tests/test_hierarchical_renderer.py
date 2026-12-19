import unittest

import numpy as np

from src.renderer import Camera, render, render_view


class HierarchicalRendererTests(unittest.TestCase):
    def test_refines_mixed_brick_and_preserves_single_voxel_pore(self):
        volume = np.full((8, 8, 8), 255, dtype=np.uint8)
        volume[:4] = 0
        volume[4, 4, 4] = 0

        for yaw, pitch in ((0, 0), (35, 25), (180, 0)):
            for material in ("rock", "pores"):
                with self.subTest(yaw=yaw, pitch=pitch, material=material):
                    camera = Camera(yaw=yaw, pitch=pitch, size=27)
                    settings = {"camera": camera, "material": material}
                    fixed = render_view(volume, **settings)
                    adaptive = render_view(volume, method="adaptive", **settings)
                    hierarchical = render_view(volume, method="hierarchical", **settings)

                    self.assertLess(hierarchical.samples, adaptive.samples)
                    np.testing.assert_allclose(hierarchical.image, fixed.image, rtol=0, atol=1e-6)

    def test_partial_edge_bricks_in_both_cpu_render_paths(self):
        volume = np.full((17, 13, 21), 255, dtype=np.uint8)
        volume[:4] = 0
        volume[4:12, 4:8, :8] = 0
        volume[16, 12, 20] = 0

        np.testing.assert_allclose(render(volume, method="hierarchical"), render(volume), rtol=0, atol=1e-6)
        for yaw, pitch in ((90, 0), (180, 0), (-130, -35), (45, 45)):
            for material in ("rock", "pores"):
                with self.subTest(yaw=yaw, pitch=pitch, material=material):
                    camera = Camera(yaw=yaw, pitch=pitch, size=27)
                    settings = {"camera": camera, "material": material}
                    fixed = render_view(volume, **settings)
                    hierarchical = render_view(volume, method="hierarchical", **settings)
                    np.testing.assert_allclose(hierarchical.image, fixed.image, rtol=0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
