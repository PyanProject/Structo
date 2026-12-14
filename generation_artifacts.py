"""Validate the colored triangle OBJ format written by the Shap-E CLI."""
from array import array
import re

# Allow headroom above the observed 43,433,135-byte Shap-E OBJ.
MAX_OBJ_BYTES = 64 * 1024 * 1024
MAX_RECORD_BYTES = 1024
MAX_COORDINATE = 3.402823466e38  # Three.js stores geometry in Float32Array.
OBJ_NUMBER = re.compile(rb"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
OBJ_TOO_LARGE_EXIT = 3
INVALID_OBJ_EXIT = 4
ARTIFACT_TOO_LARGE = "artifact_too_large"
WORKER_FAILURE_CODE_HEADER = "X-Structo-Failure-Code"


class OBJTooLarge(ValueError):
    pass


class InvalidOBJ(ValueError):
    pass


def _triangle_has_area(a, b, c):
    ab_x, ab_y, ab_z = (end - start for start, end in zip(a, b))
    ac_x, ac_y, ac_z = (end - start for start, end in zip(a, c))
    return (
        ab_y * ac_z != ab_z * ac_y
        or ab_z * ac_x != ab_x * ac_z
        or ab_x * ac_y != ab_y * ac_x
    )


def validate_obj(stream):
    """Validate a binary stream containing a bounded, self-contained Shap-E mesh."""
    coordinates = array("d")
    vertex_count = 0
    size = 0
    has_surface = False
    for line in iter(lambda: stream.readline(MAX_RECORD_BYTES + 1), b""):
        size += len(line)
        if size > MAX_OBJ_BYTES:
            raise OBJTooLarge("OBJ size exceeds 64 MiB.")
        if not line.isascii() or b"\x00" in line:
            raise ValueError("Invalid OBJ size or encoding.")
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
            vertex_count += 1
            if not has_surface:
                coordinates.extend(values[:3])
        elif kind == b"f" and len(fields) == 3:
            if not all(index.isdigit() for index in fields):
                raise ValueError("Invalid OBJ face.")
            indices = tuple(map(int, fields))
            if len(set(indices)) != 3 or min(indices) < 1 or max(indices) > vertex_count:
                raise ValueError("Invalid OBJ face.")
            if not has_surface:
                has_surface = _triangle_has_area(
                    *(coordinates[(index - 1) * 3:index * 3] for index in indices),
                )
                if has_surface:
                    del coordinates[:]
        else:
            raise ValueError("Unsupported OBJ record.")
    if not has_surface:
        raise ValueError("OBJ contains no usable mesh.")
