import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from generation_artifacts import MAX_OBJ_BYTES, InvalidOBJ, OBJTooLarge, validate_obj
from generation_export import obj_records, save_obj
from model_converter import ModelConverter


class GenerationExportTests(unittest.TestCase):
    def setUp(self):
        vertices = np.array([
            [0.123456789, 0, -0.0], [1, 0.0000000123456789, 0], [0, 1, 0], [0, 0, 1],
        ], dtype=np.float32)
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
        colors = np.array([
            [0.721234567, 0.1, 0.2], [0.2, 0.432345678, 0.4], [0.5, 0.6, 0.7], [0.1, 0.2, 0.3],
        ], dtype=np.float32)
        self.colors = colors
        self.mesh = SimpleNamespace(verts=vertices, faces=faces, vertex_channels=dict(zip("RGB", colors.T)),
                                    has_vertex_colors=lambda: True)
        self.directory = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.target = self.directory / "compact.obj"

    def test_float32_positions_colors_and_face_order_survive_compact_export(self):
        self.assertEqual(save_obj(self.mesh, self.target), (4, 4))
        text = self.target.read_bytes()
        self.assertNotIn(b"\r", text)
        self.assertIn(b"e-08", text)
        lines = text.splitlines()
        vertices = np.array([line.split()[1:] for line in lines[:4]], dtype=np.float32)
        np.testing.assert_array_equal(vertices[:, :3].view(np.uint32), self.mesh.verts.view(np.uint32))
        np.testing.assert_array_equal(vertices[:, 3:].view(np.uint32), self.colors.view(np.uint32))
        self.assertEqual(lines[4:], [b"f 1 3 2", b"f 1 2 4", b"f 1 4 3", b"f 2 3 4"])
        with self.target.open("rb") as stream:
            validate_obj(stream)

    def test_converters_round_trip_all_existing_formats(self):
        save_obj(self.mesh, self.target)
        converter = ModelConverter(self.directory)
        baseline = trimesh.Trimesh(self.mesh.verts, self.mesh.faces, process=False)
        for fmt in ("obj", "stl", "ply", "glb", "dae", "off"):
            with self.subTest(format=fmt):
                result = converter.convert_model(self.target.name, fmt)
                self.assertTrue(result["success"], result)
                converted = trimesh.load(str(self.directory / "converted" / result["filename"]), process=False)
                if isinstance(converted, trimesh.Scene):
                    converted = converted.to_geometry()
                self.assertEqual(len(converted.faces), len(baseline.faces))
                self.assertTrue(math.isclose(converted.area, baseline.area, rel_tol=1e-6))
                np.testing.assert_allclose(converted.bounds, baseline.bounds, atol=1e-7)

    def test_exact_limit_publishes_and_one_extra_byte_keeps_previous_file(self):
        content = tuple(obj_records(self.mesh))
        pad = "#" + " " * 1022 + "\n"
        count, tail = divmod(MAX_OBJ_BYTES - sum(map(len, content)), len(pad))

        def streams(over):
            yield from content
            for _ in range(count):
                yield pad
            if tail:
                yield pad[:tail]
            if over:
                yield " "

        with patch("generation_export.obj_records", side_effect=lambda mesh: streams(False)):
            save_obj(self.mesh, self.target)
        self.assertEqual(self.target.stat().st_size, MAX_OBJ_BYTES)
        with self.target.open("rb") as stream:
            validate_obj(stream)
        previous = self.target.stat()
        rejected = self.directory / "rejected.obj"
        with patch("generation_export.obj_records", side_effect=lambda mesh: streams(True)):
            for target in (self.target, rejected):
                with self.subTest(target=target.name), self.assertRaises(OBJTooLarge):
                    save_obj(self.mesh, target)
        self.assertEqual(self.target.stat(), previous)
        self.assertEqual(list(self.directory.iterdir()), [self.target])

    def test_invalid_geometry_is_not_published(self):
        self.mesh.faces[0, 0] = len(self.mesh.verts)
        with self.assertRaises(InvalidOBJ):
            save_obj(self.mesh, self.target)
        self.assertEqual(list(self.directory.iterdir()), [])
