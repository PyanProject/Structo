"""Validate the colored triangle OBJ format written by the Shap-E CLI."""
from io import BytesIO
import re

# Allow headroom above the observed 16,991,645-byte Shap-E OBJ.
MAX_OBJ_BYTES = 32 * 1024 * 1024
MAX_RECORD_BYTES = 1024
MAX_COORDINATE = 3.402823466e38  # Three.js stores geometry in Float32Array.
OBJ_NUMBER = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _triangle_has_area(a, b, c):
    ab_x, ab_y, ab_z = (end - start for start, end in zip(a, b))
    ac_x, ac_y, ac_z = (end - start for start, end in zip(a, c))
    return (
        ab_y * ac_z != ab_z * ac_y
        or ab_z * ac_x != ab_x * ac_z
        or ab_x * ac_y != ab_y * ac_x
    )


def validate_obj(content):
    """Raise ValueError unless content is a bounded, self-contained Shap-E mesh."""
    if not 0 < len(content) <= MAX_OBJ_BYTES or not content.isascii() or b"\x00" in content:
        raise ValueError("Invalid OBJ size or encoding.")

    vertices = []
    has_surface = False
    with BytesIO(content) as stream:
        for line in iter(lambda: stream.readline(MAX_RECORD_BYTES + 1), b""):
            if len(line) > MAX_RECORD_BYTES:
                raise ValueError("OBJ record is too long.")
            record = line.strip()
            if not record or record.startswith(b"#"):
                continue
            kind, *fields = record.split()
            if kind == b"v" and len(fields) in {3, 6}:
                if not all(OBJ_NUMBER.fullmatch(value) for value in fields):
                    raise ValueError("Invalid OBJ vertex.")
                values = tuple(map(float, fields))
                if not all(abs(value) <= MAX_COORDINATE for value in values):
                    raise ValueError("Invalid OBJ vertex.")
                vertices.append(values[:3])
            elif kind == b"f" and len(fields) == 3:
                if not all(index.isdigit() for index in fields):
                    raise ValueError("Invalid OBJ face.")
                indices = tuple(map(int, fields))
                if len(set(indices)) != 3 or min(indices) < 1 or max(indices) > len(vertices):
                    raise ValueError("Invalid OBJ face.")
                if not has_surface:
                    has_surface = _triangle_has_area(*(vertices[index - 1] for index in indices))
            else:
                raise ValueError("Unsupported OBJ record.")
    if not has_surface:
        raise ValueError("OBJ contains no usable mesh.")
