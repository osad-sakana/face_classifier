import os
import shutil
from pathlib import Path
from typing import List, Tuple
import logging

logger = logging.getLogger(__name__)


def get_supported_image_extensions() -> List[str]:
    return ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']


def is_image_file(file_path: str) -> bool:
    """画像ファイルかどうかを判定する"""
    return Path(file_path).suffix.lower() in get_supported_image_extensions()


def get_image_files(directory: str) -> List[str]:
    """ディレクトリから画像ファイルのパスリストを取得する"""
    image_files = []
    directory_path = Path(directory)
    
    if not directory_path.exists():
        logger.warning(f"Directory does not exist: {directory}")
        return image_files
    
    for file_path in directory_path.iterdir():
        if file_path.is_file() and is_image_file(str(file_path)):
            image_files.append(str(file_path))
    
    return sorted(image_files)


def create_unique_filename(dest_path: str) -> str:
    """ファイル名が重複する場合、番号を付加してユニークなファイル名を作成する"""
    if not os.path.exists(dest_path):
        return dest_path
    
    path = Path(dest_path)
    counter = 1
    
    while True:
        new_name = f"{path.stem}_{counter:03d}{path.suffix}"
        new_path = path.parent / new_name
        if not new_path.exists():
            return str(new_path)
        counter += 1


def safe_copy_file(source_path: str, dest_path: str) -> str:
    """ファイルを安全にコピーする（重複回避付き）"""
    dest_dir = os.path.dirname(dest_path)
    os.makedirs(dest_dir, exist_ok=True)
    
    unique_dest_path = create_unique_filename(dest_path)
    
    try:
        shutil.copy2(source_path, unique_dest_path)
        logger.info(f"Copied: {source_path} -> {unique_dest_path}")
        return unique_dest_path
    except Exception as e:
        logger.error(f"Failed to copy file: {source_path} -> {unique_dest_path}, Error: {e}")
        raise


def setup_logging(level: int = logging.INFO) -> None:
    """ログ設定をセットアップする"""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('face_classifier.log', encoding='utf-8')
        ]
    )