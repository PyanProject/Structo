"""Stream Shap-E triangle meshes as compact, bounded OBJ files."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from generation_artifacts import MAX_OBJ_BYTES, InvalidOBJ, OBJTooLarge


def obj_records(mesh):
    # Nine significant digits round-trip a float32 coordinate or color.
    if mesh.has_vertex_colors():
        for (x, y, z), red, green, blue in zip(
            mesh.verts, *(mesh.vertex_channels[channel] for channel in "RGB"), strict=True,
        ):
            yield f"v {x:.9g} {y:.9g} {z:.9g} {red:.9g} {green:.9g} {blue:.9g}\n"
    else:
        for x, y, z in mesh.verts:
            yield f"v {x:.9g} {y:.9g} {z:.9g}\n"
    for a, b, c in mesh.faces:
        yield f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n"


def save_obj(mesh, target, *, max_obj_bytes=MAX_OBJ_BYTES):
    verts, faces = mesh.verts, mesh.faces
    if (
        not len(verts)
        or not len(faces)
        or not np.isfinite(verts).all()
        or not np.ptp(verts, axis=0).max() > 0
        or faces.min() < 0
        or faces.max() >= len(verts)
    ):
        raise InvalidOBJ("Shap-E did not produce a valid mesh")
    with NamedTemporaryFile(mode="w", encoding="ascii", newline="\n", dir=target.parent,
                            suffix=".tmp", delete=False) as stream:
        staged = Path(stream.name)
        try:
            size = 0
            for record in obj_records(mesh):
                size += len(record)
                if max_obj_bytes is not None and size > max_obj_bytes:
                    raise OBJTooLarge("OBJ size exceeds 64 MiB.")
                stream.write(record)
            stream.close()
            staged.replace(target)
        finally:
            stream.close()
            staged.unlink(missing_ok=True)
    return len(verts), len(faces)
