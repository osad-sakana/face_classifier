import pytest
import os
import tempfile
import shutil
from pathlib import Path

from src.utils import (
    is_image_file,
    get_image_files,
    create_unique_filename,
    safe_copy_file,
    get_supported_image_extensions
)


class TestUtils:
    
    def test_get_supported_image_extensions(self):
        """サポートされる画像拡張子のテスト"""
        extensions = get_supported_image_extensions()
        expected = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']
        assert extensions == expected
    
    def test_is_image_file(self):
        """画像ファイル判定のテスト"""
        # 画像ファイル
        assert is_image_file("test.jpg") == True
        assert is_image_file("test.jpeg") == True
        assert is_image_file("test.png") == True
        assert is_image_file("test.bmp") == True
        assert is_image_file("test.tiff") == True
        assert is_image_file("test.gif") == True
        
        # 大文字小文字
        assert is_image_file("test.JPG") == True
        assert is_image_file("test.PNG") == True
        
        # 非画像ファイル
        assert is_image_file("test.txt") == False
        assert is_image_file("test.pdf") == False
        assert is_image_file("test") == False
    
    def test_get_image_files(self):
        """画像ファイル一覧取得のテスト"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # テスト用ファイルを作成
            test_files = [
                "image1.jpg",
                "image2.png",
                "document.txt",
                "image3.jpeg",
                "data.json"
            ]
            
            for filename in test_files:
                Path(temp_dir, filename).touch()
            
            # 画像ファイル一覧を取得
            image_files = get_image_files(temp_dir)
            
            # 結果の検証
            expected_images = [
                os.path.join(temp_dir, "image1.jpg"),
                os.path.join(temp_dir, "image2.png"),
                os.path.join(temp_dir, "image3.jpeg")
            ]
            
            assert len(image_files) == 3
            for expected in expected_images:
                assert expected in image_files
    
    def test_get_image_files_empty_directory(self):
        """空のディレクトリのテスト"""
        with tempfile.TemporaryDirectory() as temp_dir:
            image_files = get_image_files(temp_dir)
            assert image_files == []
    
    def test_get_image_files_nonexistent_directory(self):
        """存在しないディレクトリのテスト"""
        image_files = get_image_files("/nonexistent/directory")
        assert image_files == []
    
    def test_create_unique_filename(self):
        """ユニークファイル名生成のテスト"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # 最初のファイル（重複なし）
            file_path = os.path.join(temp_dir, "test.jpg")
            unique_path = create_unique_filename(file_path)
            assert unique_path == file_path
            
            # ファイルを作成して重複を発生させる
            Path(file_path).touch()
            
            # 重複した場合の処理
            unique_path = create_unique_filename(file_path)
            expected = os.path.join(temp_dir, "test_001.jpg")
            assert unique_path == expected
            
            # さらに重複させる
            Path(expected).touch()
            unique_path = create_unique_filename(file_path)
            expected = os.path.join(temp_dir, "test_002.jpg")
            assert unique_path == expected
    
    def test_safe_copy_file(self):
        """安全なファイルコピーのテスト"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # ソースファイルを作成
            source_dir = os.path.join(temp_dir, "source")
            os.makedirs(source_dir)
            source_file = os.path.join(source_dir, "test.jpg")
            
            with open(source_file, 'w') as f:
                f.write("test content")
            
            # 宛先ディレクトリ（存在しない）
            dest_dir = os.path.join(temp_dir, "dest")
            dest_file = os.path.join(dest_dir, "test.jpg")
            
            # ファイルコピー
            result_path = safe_copy_file(source_file, dest_file)
            
            # 結果の検証
            assert result_path == dest_file
            assert os.path.exists(dest_file)
            assert os.path.isdir(dest_dir)
            
            with open(dest_file, 'r') as f:
                content = f.read()
                assert content == "test content"
    
    def test_safe_copy_file_with_duplicate(self):
        """重複ファイルコピーのテスト"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # ソースファイルを作成
            source_file = os.path.join(temp_dir, "source.jpg")
            with open(source_file, 'w') as f:
                f.write("source content")
            
            # 宛先ファイル（既存）を作成
            dest_file = os.path.join(temp_dir, "dest.jpg")
            with open(dest_file, 'w') as f:
                f.write("existing content")
            
            # ファイルコピー（重複回避）
            result_path = safe_copy_file(source_file, dest_file)
            expected_path = os.path.join(temp_dir, "dest_001.jpg")
            
            # 結果の検証
            assert result_path == expected_path
            assert os.path.exists(expected_path)
            
            # 元のファイルは変更されていない
            with open(dest_file, 'r') as f:
                assert f.read() == "existing content"
            
            # 新しいファイルには正しい内容
            with open(expected_path, 'r') as f:
                assert f.read() == "source content"