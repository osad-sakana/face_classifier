import os
import face_recognition
import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import logging
from tqdm import tqdm

from .utils import get_image_files, safe_copy_file

logger = logging.getLogger(__name__)


class FaceClassifier:
    def __init__(self, tolerance: float = 0.6):
        """
        顔認識による写真分類クラス
        
        Args:
            tolerance (float): 顔の類似度閾値（0.0-1.0、小さいほど厳密）
        """
        self.tolerance = tolerance
        self.known_face_encodings: List[np.ndarray] = []
        self.person_names: List[str] = []
        self.person_count = 0
        self.stats = {
            'total_photos': 0,
            'photos_with_faces': 0,
            'photos_without_faces': 0,
            'total_faces_detected': 0,
            'persons_identified': 0
        }
    
    def classify_photos(self, input_folder: str, output_folder: str) -> Dict:
        """
        写真を顔ごとに分類する
        
        Args:
            input_folder (str): 入力写真フォルダのパス
            output_folder (str): 出力フォルダのパス
            
        Returns:
            Dict: 処理統計情報
        """
        logger.info(f"Starting photo classification: {input_folder} -> {output_folder}")
        
        # 出力フォルダを作成
        os.makedirs(output_folder, exist_ok=True)
        
        # 画像ファイル一覧を取得
        image_files = get_image_files(input_folder)
        if not image_files:
            logger.warning(f"No image files found in {input_folder}")
            return self.stats
        
        self.stats['total_photos'] = len(image_files)
        logger.info(f"Found {len(image_files)} image files")
        
        # 進捗バー付きで各画像を処理
        for image_path in tqdm(image_files, desc="Processing photos"):
            try:
                self._process_single_image(image_path, output_folder)
            except Exception as e:
                logger.error(f"Failed to process {image_path}: {e}")
                continue
        
        # 統計情報を更新
        self.stats['persons_identified'] = self.person_count
        
        logger.info("Classification completed")
        self._log_statistics()
        
        return self.stats
    
    def _process_single_image(self, image_path: str, output_folder: str) -> None:
        """単一の画像を処理する"""
        logger.debug(f"Processing image: {image_path}")
        
        # 画像を読み込み
        image = face_recognition.load_image_file(image_path)
        if image is None:
            logger.error(f"Failed to load image: {image_path}")
            return
        
        # 顔の位置と特徴量を検出
        face_locations = face_recognition.face_locations(image)
        face_encodings = face_recognition.face_encodings(image, face_locations)
        
        if not face_encodings:
            # 顔が検出されなかった場合
            self._handle_no_face_image(image_path, output_folder)
            return
        
        # 顔が検出された場合の統計更新
        self.stats['photos_with_faces'] += 1
        self.stats['total_faces_detected'] += len(face_encodings)
        
        # 各顔について人物を特定し、対応するフォルダにコピー
        for face_encoding in face_encodings:
            person_name = self._identify_person(face_encoding)
            self._copy_to_person_folder(image_path, person_name, output_folder)
    
    def _identify_person(self, face_encoding: np.ndarray) -> str:
        """
        顔の特徴量から人物を特定する
        
        Args:
            face_encoding: 顔の特徴量
            
        Returns:
            str: 人物名（person_XXX形式）
        """
        if not self.known_face_encodings:
            # 初回の顔の場合
            return self._register_new_person(face_encoding)
        
        # 既知の顔と比較
        matches = face_recognition.compare_faces(
            self.known_face_encodings, 
            face_encoding, 
            tolerance=self.tolerance
        )
        
        # マッチした場合、最も近い顔のインデックスを取得
        if True in matches:
            face_distances = face_recognition.face_distance(
                self.known_face_encodings, 
                face_encoding
            )
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                return self.person_names[best_match_index]
        
        # マッチしなかった場合、新しい人物として登録
        return self._register_new_person(face_encoding)
    
    def _register_new_person(self, face_encoding: np.ndarray) -> str:
        """新しい人物を登録する"""
        person_name = f"person_{self.person_count:03d}"
        self.known_face_encodings.append(face_encoding)
        self.person_names.append(person_name)
        self.person_count += 1
        
        logger.info(f"Registered new person: {person_name}")
        return person_name
    
    def _copy_to_person_folder(self, image_path: str, person_name: str, output_folder: str) -> None:
        """指定した人物のフォルダに画像をコピーする"""
        person_folder = os.path.join(output_folder, person_name)
        filename = os.path.basename(image_path)
        dest_path = os.path.join(person_folder, filename)
        
        try:
            safe_copy_file(image_path, dest_path)
        except Exception as e:
            logger.error(f"Failed to copy image to person folder: {e}")
    
    def _handle_no_face_image(self, image_path: str, output_folder: str) -> None:
        """顔が検出されなかった画像を処理する"""
        self.stats['photos_without_faces'] += 1
        
        no_face_folder = os.path.join(output_folder, "no_face")
        filename = os.path.basename(image_path)
        dest_path = os.path.join(no_face_folder, filename)
        
        try:
            safe_copy_file(image_path, dest_path)
            logger.debug(f"Moved to no_face folder: {image_path}")
        except Exception as e:
            logger.error(f"Failed to copy image to no_face folder: {e}")
    
    def _log_statistics(self) -> None:
        """処理統計情報をログに出力する"""
        logger.info("=== Classification Statistics ===")
        logger.info(f"Total photos processed: {self.stats['total_photos']}")
        logger.info(f"Photos with faces: {self.stats['photos_with_faces']}")
        logger.info(f"Photos without faces: {self.stats['photos_without_faces']}")
        logger.info(f"Total faces detected: {self.stats['total_faces_detected']}")
        logger.info(f"Persons identified: {self.stats['persons_identified']}")
        logger.info("=== End Statistics ===")
    
    def get_statistics(self) -> Dict:
        """処理統計情報を取得する"""
        return self.stats.copy()