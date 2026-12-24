import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from stl_find_ball.cli import main


class CheckCommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.stl = Path(directory.name) / "input scan.stl"
        self.stl.touch()
        self.blist = Path(directory.name) / "saved markers.blist"
        self.argv = ["check", str(self.stl), str(self.blist)]

    @patch("stl_find_ball.cli.locate_sphere_in_stl")
    @patch("stl_find_ball.cli.vtk_visualization")
    def test_displays_saved_spheres_without_detection_or_writes(self, viewer, detect):
        data = b"[[[12, -5.5, 3], 2.5], [[25, 0, 4], 30]]"
        self.blist.write_bytes(data)

        self.assertEqual(main(self.argv), 0)

        detect.assert_not_called()
        viewer.assert_called_once_with(
            str(self.stl), [((12, -5.5, 3), 2.5), ((25, 0, 4), 30)]
        )
        self.assertEqual(self.blist.read_bytes(), data)
        self.assertEqual(self.stl.read_bytes(), b"")
        self.assertFalse(self.stl.with_suffix(".blist").exists())

    @patch("stl_find_ball.cli.vtk_visualization")
    def test_empty_list_shows_mesh_alone(self, viewer):
        self.blist.write_text("[]", encoding="utf-8")
        self.assertEqual(main(self.argv), 0)
        viewer.assert_called_once_with(str(self.stl), [])

    @patch("stl_find_ball.cli.vtk_visualization")
    def test_rejects_invalid_sphere_lists_before_opening_viewer(self, viewer):
        for data in (
            "{", "{}", "[[[1, 2], 3]]", "[[[1, 2, 3], 0]]", "[[[1, 2, 3], -1]]",
            "[[[true, 2, 3], 4]]", "[[[1, 2, 3], NaN]]", "[[[1, 2, 1e999], 4]]",
        ):
            with self.subTest(data=data):
                self.blist.write_text(data, encoding="utf-8")
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as error:
                        main(self.argv)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(self.blist.name, stderr.getvalue())
        viewer.assert_not_called()

    @patch("stl_find_ball.cli.vtk_visualization")
    def test_missing_inputs(self, viewer):
        self.blist.write_text("[]", encoding="utf-8")
        for missing in (self.blist, self.stl):
            with self.subTest(missing=missing), contextlib.redirect_stderr(io.StringIO()) as stderr:
                missing.unlink()
                with self.assertRaises(SystemExit) as error:
                    main(self.argv)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(missing.name, stderr.getvalue())
                missing.touch()
        viewer.assert_not_called()
