#!/usr/bin/env python3
import os
import sys
import tempfile
import shutil
from pathlib import Path
import trimesh
import json

class ModelConverter:
    """Класс для конвертации 3D-моделей из OBJ в другие форматы"""
    
    SUPPORTED_FORMATS = {
        'obj': {'extension': '.obj', 'description': 'Wavefront OBJ'},
        'stl': {'extension': '.stl', 'description': 'STL (Standard Triangle Language)'},
        'ply': {'extension': '.ply', 'description': 'Stanford PLY'},
        'glb': {'extension': '.glb', 'description': 'GLB (Binary glTF)'},
        'dae': {'extension': '.dae', 'description': 'COLLADA'},
        'off': {'extension': '.off', 'description': 'OFF (Object File Format)'}
    }
    
    def __init__(self, models_dir='static/models'):
        """Инициализация конвертера
        
        Args:
            models_dir: Директория с моделями
        """
        self.models_dir = models_dir
        self.temp_dir = tempfile.mkdtemp()
        
        # Создаем директорию для конвертированных моделей, если она не существует
        self.converted_dir = os.path.join(models_dir, 'converted')
        os.makedirs(self.converted_dir, exist_ok=True)
    
    def convert_model(self, model_filename, target_format):
        """Конвертирует модель в указанный формат
        
        Args:
            model_filename: Имя файла модели (без пути)
            target_format: Целевой формат (например, 'stl', 'ply')
            
        Returns:
            dict: Результат конвертации с путем к новому файлу или сообщением об ошибке
        """
        if not isinstance(target_format, str) or target_format not in self.SUPPORTED_FORMATS:
            return {'success': False, 'error': 'Неподдерживаемый формат'}
        if not model_filename or Path(model_filename).name != model_filename:
            return {'success': False, 'error': 'Некорректное имя файла'}

        source = Path(self.models_dir) / model_filename
        if not source.is_file():
            return {'success': False, 'error': 'Файл не найден'}

        extension = self.SUPPORTED_FORMATS[target_format]['extension']
        target = Path(self.converted_dir) / f"{source.stem}_{target_format}{extension}"
        try:
            if not target.is_file() or target.stat().st_size == 0:
                with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
                    staged = Path(stream.name)
                    try:
                        if target_format == 'obj':
                            with source.open('rb') as original:
                                shutil.copyfileobj(original, stream)
                        else:
                            data = trimesh.load(source).export(file_type=target_format)
                            stream.write(data.encode('utf-8') if isinstance(data, str) else data)
                        stream.close()
                        if staged.stat().st_size == 0:
                            return {'success': False, 'error': 'Конвертация вернула пустой файл'}
                        staged.replace(target)
                    finally:
                        stream.close()
                        staged.unlink(missing_ok=True)
            return {
                'success': True,
                'filename': target.name,
                'path': str(target),
                'url': f'static/models/converted/{target.name}',
            }
        except Exception as error:
            return {'success': False, 'error': str(error)}

    @classmethod
    def get_supported_formats(cls):
        """Возвращает список поддерживаемых форматов
        
        Returns:
            list: Список словарей с информацией о форматах
        """
        formats = []
        for format_id, info in cls.SUPPORTED_FORMATS.items():
            formats.append({
                'id': format_id,
                'name': info['description'],
                'extension': info['extension']
            })
        return formats
    
    def cleanup(self):
        """Очищает временные файлы"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

# Если скрипт запущен напрямую, выполняем тестовую конвертацию
if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Использование: python model_converter.py <имя_файла.obj> <формат>")
        sys.exit(1)
    
    model_filename = sys.argv[1]
    target_format = sys.argv[2]
    
    converter = ModelConverter()
    result = converter.convert_model(model_filename, target_format)
    
    print(json.dumps(result, indent=2))
    converter.cleanup() 