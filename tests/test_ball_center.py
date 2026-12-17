import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
import trimesh

from stl_find_ball.ball_center import (
    _estimate_surface_candidates,
    locate_sphere_in_stl,
)
from stl_find_ball.cli import main


class ExteriorSphereDetectionTests(unittest.TestCase):
    def detect(self, mesh, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "markers.stl"
            mesh.export(path)
            with contextlib.redirect_stdout(io.StringIO()):
                return locate_sphere_in_stl(
                    str(path), min_ball_size=4.0, max_ball_siz=6.0, **kwargs
                )

    def test_noisy_exterior_markers_survive_rotation_and_sampling(self):
        # Flatten the markers, quantize their surfaces and remove the contact caps.
        centers = np.array([[-11, 4, 3], [2, 6, 3], [16, -5, 3]], dtype=float)
        base = trimesh.creation.box(extents=[60, 45, 24])
        base.apply_translation([0, 0, -12])
        pieces = [base]
        rng = np.random.default_rng(24)
        for center in centers:
            marker = trimesh.creation.icosphere(subdivisions=4)
            vertices = marker.vertices * [5.45, 4.85, 5.10]
            vertices += rng.normal(scale=0.06, size=vertices.shape)
            marker.vertices = np.round(vertices / 0.3) * 0.3 + center
            marker.update_faces(marker.triangles[:, :, 2].min(axis=1) > 0)
            pieces.append(marker)
        # An ideal sphere embedded inside the box must lose to the exposed ones.
        pieces.append(trimesh.creation.icosphere(subdivisions=3, radius=5)
                      .apply_translation([4, -2, -13]))
        mesh = trimesh.util.concatenate(pieces)
        for angles in ([0, 0, 0], [33, 78, -52]):
            with self.subTest(angles=angles):
                rotation = Rotation.from_euler("xyz", angles, degrees=True)
                rotated = mesh.copy()
                rotated.vertices = rotation.apply(mesh.vertices) + [50, -20, 11]
                result = self.detect(rotated, max_sample_points=3500, batch_size=512)
                self.assertEqual(len(result), len(centers))
                found = rotation.inv().apply(np.array([c for c, _, _ in result]) - [50, -20, 11])
                distances = KDTree(found).query(centers)[0]
                self.assertLess(distances.max(), 0.4)
                for _, r, _ in result:
                    self.assertAlmostEqual(r, 5.13, delta=0.25)

    def test_rejects_hidden_sphere_and_non_spherical_features(self):
        box = trimesh.creation.box(extents=[40, 40, 40])
        hidden = trimesh.creation.icosphere(subdivisions=3, radius=5.0)
        cylinder = trimesh.creation.cylinder(radius=5, height=30, sections=64)
        cylinder.apply_translation([35, 0, 0])
        mesh = trimesh.util.concatenate([box, hidden, cylinder])
        self.assertEqual(self.detect(mesh), [])

    def test_radius_limits_and_result_cap(self):
        balls = []
        for i, radius in enumerate([3.2, 4.0, 5.1, 6.0, 7.2]):
            ball = trimesh.creation.icosphere(subdivisions=3, radius=radius)
            ball.apply_translation([i * 20, 0, 0])
            if i == 2:
                ball.invert()
            balls.append(ball)
        mesh = trimesh.util.concatenate(balls)
        result = self.detect(mesh)
        np.testing.assert_allclose(sorted(r for _, r, _ in result), [4, 5.1, 6], atol=1e-4)
        self.assertEqual(len(self.detect(mesh, max_ball_cnt=2)), 2)

    def test_recovers_synthetic_sphere(self):
        mesh = trimesh.creation.icosphere(subdivisions=4, radius=2.0)
        mesh.apply_translation([12.0, -5.0, 3.0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sphere.stl"
            mesh.export(path)
            with contextlib.redirect_stdout(io.StringIO()):
                result = locate_sphere_in_stl(
                    str(path),
                    k=30,
                    dist_tol_ratio=0.08,
                    min_cluster_size=8,
                    max_ball_siz=3.0,
                    min_ball_size=1.0,
                    max_ball_cnt=1,
                    max_sample_points=0,
                )

        self.assertEqual(len(result), 1)
        center, radius, _score = result[0]
        np.testing.assert_allclose(center, [12.0, -5.0, 3.0], atol=1e-3)
        self.assertAlmostEqual(radius, 2.0, places=3)

    def test_rejects_inward_facing_spherical_surface(self):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=2.0)
        points = np.asarray(mesh.vertices, dtype=np.float32)
        normals = -points / np.linalg.norm(points, axis=1, keepdims=True)
        centers, radii, quality = _estimate_surface_candidates(
            points,
            normals,
            np.arange(len(points)),
            KDTree(points),
            k=30,
            max_ball_size=3.0,
            min_ball_size=1.0,
        )

        self.assertEqual(len(centers), 0)
        self.assertEqual(len(radii), 0)
        self.assertEqual(len(quality), 0)

    def test_cli_writes_center_and_radius_json(self):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=2.0)
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "sphere.stl"
            output_path = Path(directory) / "detected.json"
            mesh.export(input_path)
            with contextlib.redirect_stdout(io.StringIO()):
                status = main([
                    str(input_path),
                    "--output", str(output_path),
                    "--k", "20",
                    "--min-cluster-size", "5",
                    "--min-ball-size", "1",
                    "--max-ball-size", "3",
                    "--max-sample-points", "0",
                    "--quiet",
                ])

            result = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(status, 0)
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0][0], [0.0, 0.0, 0.0], atol=1e-3)
        self.assertAlmostEqual(result[0][1], 2.0, places=3)

    def test_open_xh_scan_meshes_recover_all_surface_markers(self):
        test_data = Path(__file__).resolve().parents[1] / "test_data"
        expected = {
            "XH-1-0103.stl": np.array([
                [127.13, -290.51, 300.94], [176.78, -294.76, 299.68],
                [126.56, -272.96, 243.98], [180.39, -204.27, 102.83],
                [186.96, -277.91, 242.07], [134.43, -228.89, 141.22],
                [218.45, -212.81, 142.44], [179.92, -237.63, 188.25],
            ]),
            "XH-2.stl": np.array([
                [137.44, -215.27, 174.41], [172.51, -198.64, 122.27],
                [87.72, -201.61, 132.54], [116.78, -236.96, 282.05],
                [68.71, -225.40, 275.38], [131.00, -188.74, 86.54],
                [78.29, -216.21, 217.14], [136.98, -230.27, 224.88],
            ]),
            "XH-3.stl": np.array([
                [180.05, -211.70, 123.26], [79.08, -229.10, 276.34],
                [126.65, -242.46, 283.41], [95.91, -204.52, 135.90],
                [89.03, -223.10, 217.13], [144.64, -224.84, 176.35],
                [139.31, -197.62, 88.53], [147.08, -238.65, 225.47],
            ]),
        }

        for filename, centers in expected.items():
            with self.subTest(filename=filename), contextlib.redirect_stdout(io.StringIO()):
                result = locate_sphere_in_stl(str(test_data / filename))

            self.assertEqual(len(result), 8)
            found = np.array([center for center, _, _ in result])
            rows, columns = linear_sum_assignment(
                np.linalg.norm(centers[:, None] - found[None, :], axis=2)
            )
            self.assertLess(np.max(np.linalg.norm(centers[rows] - found[columns], axis=1)), 0.4)

            radii = np.array([radius for _, radius, _ in result])
            expected_radius = 6.6 if filename == "XH-3.stl" else 7.0
            np.testing.assert_allclose(radii, expected_radius, atol=0.16)

    def test_previous_positive_stl_examples_keep_their_detections(self):
        test_data = Path(__file__).resolve().parents[1] / "test_data"
        expected = {
            "Bone-1.new.stl": np.array([
                [-4.799, -26.334, 0.305], [10.976, 19.176, 0.249],
                [-27.264, 6.644, -0.086], [21.494, 0.448, -0.342],
            ]),
            "fixed-needle.stl": np.array([
                [43.929, -36.469, 11.007], [-44.281, -11.040, 12.843],
                [-1.283, -68.805, 13.388], [0.465, 30.410, 13.425],
                [42.329, -36.009, -1.560], [-1.202, 84.486, 0.133],
            ]),
        }

        for filename, centers in expected.items():
            with self.subTest(filename=filename), contextlib.redirect_stdout(io.StringIO()):
                result = locate_sphere_in_stl(str(test_data / filename))

            self.assertEqual(len(result), len(centers))
            found = np.array([center for center, _, _ in result])
            rows, columns = linear_sum_assignment(
                np.linalg.norm(centers[:, None] - found[None, :], axis=2)
            )
            self.assertLess(np.max(np.linalg.norm(centers[rows] - found[columns], axis=1)), 0.03)


if __name__ == "__main__":
    unittest.main()
