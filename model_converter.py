import json
import shutil
import sys
import tempfile
from pathlib import Path, PureWindowsPath

import trimesh


class ModelConverter:
    """Конвертирует геометрию OBJ в выбранный формат."""

    SUPPORTED_FORMATS = {
        "obj": {"extension": ".obj", "description": "Wavefront OBJ"},
        "stl": {"extension": ".stl", "description": "STL (Standard Triangle Language)"},
        "ply": {"extension": ".ply", "description": "PLY (Polygon File Format)"},
        "glb": {"extension": ".glb", "description": "GLB (Binary glTF)"},
        "dae": {"extension": ".dae", "description": "COLLADA"},
        "off": {"extension": ".off", "description": "OFF (Object File Format)"},
    }

    def __init__(self, models_dir):
        self.models_dir = Path(models_dir).absolute()

    def convert_model(self, filename, target_format):
        if not isinstance(target_format, str) or target_format not in self.SUPPORTED_FORMATS:
            return {"success": False, "error": "Неподдерживаемый формат"}
        if (
            not isinstance(filename, str)
            or not Path(filename).stem
            or Path(filename).suffix.lower() != ".obj"
            or PureWindowsPath(filename).name != filename
            or PureWindowsPath(filename).is_reserved()
            or ":" in filename
            or "/" in filename
        ):
            return {"success": False, "error": "Некорректное имя файла"}

        source = self.models_dir / filename
        extension = self.SUPPORTED_FORMATS[target_format]["extension"]
        target = self.models_dir / "converted" / f"{source.stem}_{target_format}{extension}"
        try:
            if source.resolve() != source or not source.is_file() or target.resolve() != target:
                return {"success": False, "error": "Файл недоступен"}

            target.parent.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
                staged = Path(stream.name)
                try:
                    with source.open("rb") as original:
                        if target_format == "obj":
                            shutil.copyfileobj(original, stream)
                        else:
                            # OBJ material libraries can reference files outside the artifact directory.
                            mesh = trimesh.load(original, file_type="obj", skip_materials=True)
                            data = mesh.export(file_type=target_format)
                            stream.write(data.encode("utf-8") if isinstance(data, str) else data)
                    stream.close()
                    if staged.stat().st_size == 0:
                        return {"success": False, "error": "Конвертация вернула пустой файл"}
                    staged.replace(target)
                finally:
                    stream.close()
                    staged.unlink(missing_ok=True)
        except Exception:
            return {"success": False, "error": "Не удалось конвертировать модель"}
        return {"success": True, "filename": target.name}

    @classmethod
    def get_supported_formats(cls):
        return [
            {"id": key, "name": item["description"], "extension": item["extension"]}
            for key, item in cls.SUPPORTED_FORMATS.items()
        ]


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("Использование: python model_converter.py <каталог_модели> <имя_файла.obj> <формат>")
    print(json.dumps(ModelConverter(sys.argv[1]).convert_model(sys.argv[2], sys.argv[3]), ensure_ascii=False))
