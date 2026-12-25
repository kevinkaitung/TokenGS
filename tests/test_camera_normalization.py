import types
import unittest

import torch
import torch.nn.functional as F

from tokengs.data.provider import Provider

CENTER = torch.tensor([200.0, -150.0, 256.0])


def look_at_c2w(position, center=CENTER):
    """OpenCV c2w (x right, y down, z forward) at ``position``, aimed at ``center``."""
    forward = F.normalize(center - position, dim=0)
    world_down = torch.tensor([0.0, 1.0, 0.0])
    down = F.normalize(world_down - world_down.dot(forward) * forward, dim=0)
    c2w = torch.eye(4)
    c2w[:3] = torch.stack([torch.cross(down, forward, dim=0), down, forward, position], dim=1)
    return c2w


def ring_c2ws(degrees, radius=690.0):
    a = torch.deg2rad(torch.tensor(degrees))
    offsets = radius * torch.stack([torch.sin(a), torch.zeros_like(a), -torch.cos(a)], dim=1)
    return torch.stack([look_at_c2w(CENTER + o) for o in offsets])


def normalize(c2ws, num_input_views):
    provider = Provider.__new__(Provider)
    provider.opt = types.SimpleNamespace(num_input_views=num_input_views)
    return provider._normalize_camera_look_at(c2ws)


class TestLookAtNormalization(unittest.TestCase):
    def setUp(self):
        # six inputs around the object, then two targets
        self.c2ws = ring_c2ws([20.0, -20.0, 75.0, -75.0, 125.0, -125.0, 45.0, 170.0])
        self.out = normalize(self.c2ws, 6)

    def test_center_is_in_front_at_camera_distance(self):
        # every camera looks at the center, so walking 690 along its axis reaches it
        centers = self.out[:, :3, 3] + 690.0 * self.out[:, :3, 2]
        expected = torch.tensor([0.0, 0.0, 690.0]).expand_as(centers)
        torch.testing.assert_close(centers, expected, atol=1e-2, rtol=0)

    def test_is_rigid(self):
        def relative(c2ws):
            return torch.inverse(c2ws[:1].double()) @ c2ws.double()

        torch.testing.assert_close(relative(self.out), relative(self.c2ws), atol=1e-2, rtol=0)
        torch.testing.assert_close(torch.det(self.out[:, :3, :3]), torch.ones(8))
        self.assertEqual(self.out.dtype, self.c2ws.dtype)

    def test_targets_do_not_affect_reference(self):
        torch.testing.assert_close(normalize(self.c2ws[:6], 6), self.out[:6])

    def test_undefined_rigs_raise(self):
        parallel = torch.eye(4).repeat(3, 1, 1)
        parallel[:, 0, 3] = torch.arange(3.0)
        with self.assertRaisesRegex(ValueError, "parallel"):
            normalize(parallel, 3)
        with self.assertRaisesRegex(ValueError, "cancels out"):
            normalize(ring_c2ws([0.0, 90.0, 180.0, 270.0]), 4)


if __name__ == "__main__":
    unittest.main()
