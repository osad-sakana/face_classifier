import pytest
import os
import tempfile
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.classifier import FaceClassifier


class TestFaceClassifier:
    
    def test_init(self):
        """初期化のテスト"""
        classifier = FaceClassifier()
        assert classifier.tolerance == 0.6
        assert classifier.known_face_encodings == []
        assert classifier.person_names == []
        assert classifier.person_count == 0
        
        # カスタム tolerance
        classifier = FaceClassifier(tolerance=0.5)
        assert classifier.tolerance == 0.5
    
    def test_init_with_custom_tolerance(self):
        """カスタム tolerance での初期化テスト"""
        classifier = FaceClassifier(tolerance=0.8)
        assert classifier.tolerance == 0.8
    
    def test_register_new_person(self):
        """新しい人物登録のテスト"""
        classifier = FaceClassifier()
        
        # モックの顔エンコーディング
        mock_encoding = np.array([0.1, 0.2, 0.3])
        
        # 新しい人物を登録
        person_name = classifier._register_new_person(mock_encoding)
        
        # 結果の検証
        assert person_name == "person_000"
        assert len(classifier.known_face_encodings) == 1
        assert len(classifier.person_names) == 1
        assert classifier.person_names[0] == "person_000"
        assert classifier.person_count == 1
        
        # 2人目を登録
        mock_encoding2 = np.array([0.4, 0.5, 0.6])
        person_name2 = classifier._register_new_person(mock_encoding2)
        
        assert person_name2 == "person_001"
        assert classifier.person_count == 2
    
    @patch('face_recognition.compare_faces')
    @patch('face_recognition.face_distance')
    def test_identify_person_new_face(self, mock_face_distance, mock_compare_faces):
        """新しい顔の識別テスト"""
        classifier = FaceClassifier()
        mock_encoding = np.array([0.1, 0.2, 0.3])
        
        # 新しい顔（既知の顔がない場合）
        person_name = classifier._identify_person(mock_encoding)
        
        assert person_name == "person_000"
        assert classifier.person_count == 1
    
    @patch('face_recognition.compare_faces')
    @patch('face_recognition.face_distance')
    def test_identify_person_existing_face(self, mock_face_distance, mock_compare_faces):
        """既存の顔の識別テスト"""
        classifier = FaceClassifier()
        
        # 既知の顔を登録
        known_encoding = np.array([0.1, 0.2, 0.3])
        classifier._register_new_person(known_encoding)
        
        # 類似した顔をテスト
        test_encoding = np.array([0.1, 0.2, 0.3])
        
        # マッチするケース
        mock_compare_faces.return_value = [True]
        mock_face_distance.return_value = np.array([0.3])
        
        person_name = classifier._identify_person(test_encoding)
        
        assert person_name == "person_000"
        assert classifier.person_count == 1  # 新しい人物は追加されない
    
    @patch('face_recognition.compare_faces')
    @patch('face_recognition.face_distance')
    def test_identify_person_no_match(self, mock_face_distance, mock_compare_faces):
        """マッチしない顔の識別テスト"""
        classifier = FaceClassifier()
        
        # 既知の顔を登録
        known_encoding = np.array([0.1, 0.2, 0.3])
        classifier._register_new_person(known_encoding)
        
        # 異なる顔をテスト
        test_encoding = np.array([0.7, 0.8, 0.9])
        
        # マッチしないケース
        mock_compare_faces.return_value = [False]
        mock_face_distance.return_value = np.array([0.8])
        
        person_name = classifier._identify_person(test_encoding)
        
        assert person_name == "person_001"
        assert classifier.person_count == 2  # 新しい人物が追加される
    
    @patch('src.classifier.safe_copy_file')
    def test_copy_to_person_folder(self, mock_safe_copy):
        """人物フォルダへのコピーテスト"""
        classifier = FaceClassifier()
        
        image_path = "/test/image.jpg"
        person_name = "person_000"
        output_folder = "/output"
        
        classifier._copy_to_person_folder(image_path, person_name, output_folder)
        
        expected_dest = os.path.join(output_folder, person_name, "image.jpg")
        mock_safe_copy.assert_called_once_with(image_path, expected_dest)
    
    @patch('src.classifier.safe_copy_file')
    def test_handle_no_face_image(self, mock_safe_copy):
        """顔なし画像の処理テスト"""
        classifier = FaceClassifier()
        
        image_path = "/test/image.jpg"
        output_folder = "/output"
        
        classifier._handle_no_face_image(image_path, output_folder)
        
        expected_dest = os.path.join(output_folder, "no_face", "image.jpg")
        mock_safe_copy.assert_called_once_with(image_path, expected_dest)
        assert classifier.stats['photos_without_faces'] == 1
    
    @patch('face_recognition.load_image_file')
    @patch('face_recognition.face_locations')
    @patch('face_recognition.face_encodings')
    @patch('src.classifier.FaceClassifier._copy_to_person_folder')
    def test_process_single_image_with_face(self, mock_copy, mock_encodings, mock_locations, mock_load):
        """顔ありの画像処理テスト"""
        classifier = FaceClassifier()
        
        # モックの設定
        mock_load.return_value = np.array([[[0, 0, 0]]])  # ダミー画像
        mock_locations.return_value = [(0, 0, 100, 100)]  # 顔の位置
        mock_encodings.return_value = [np.array([0.1, 0.2, 0.3])]  # 顔のエンコーディング
        
        image_path = "/test/image.jpg"
        output_folder = "/output"
        
        classifier._process_single_image(image_path, output_folder)
        
        # 統計の確認
        assert classifier.stats['photos_with_faces'] == 1
        assert classifier.stats['total_faces_detected'] == 1
        
        # コピー処理が呼ばれたことを確認
        mock_copy.assert_called_once()
    
    @patch('face_recognition.load_image_file')
    @patch('face_recognition.face_locations')
    @patch('face_recognition.face_encodings')
    @patch('src.classifier.FaceClassifier._handle_no_face_image')
    def test_process_single_image_no_face(self, mock_handle_no_face, mock_encodings, mock_locations, mock_load):
        """顔なしの画像処理テスト"""
        classifier = FaceClassifier()
        
        # モックの設定（顔なし）
        mock_load.return_value = np.array([[[0, 0, 0]]])  # ダミー画像
        mock_locations.return_value = []  # 顔なし
        mock_encodings.return_value = []  # エンコーディングなし
        
        image_path = "/test/image.jpg"
        output_folder = "/output"
        
        classifier._process_single_image(image_path, output_folder)
        
        # no_face処理が呼ばれたことを確認
        mock_handle_no_face.assert_called_once_with(image_path, output_folder)
    
    def test_get_statistics(self):
        """統計情報取得のテスト"""
        classifier = FaceClassifier()
        
        # 統計を更新
        classifier.stats['total_photos'] = 5
        classifier.stats['photos_with_faces'] = 3
        
        stats = classifier.get_statistics()
        
        assert stats['total_photos'] == 5
        assert stats['photos_with_faces'] == 3
        
        # コピーが返されることを確認
        stats['total_photos'] = 10
        assert classifier.stats['total_photos'] == 5