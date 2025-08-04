#!/usr/bin/env python3
"""
顔認識による写真自動分類システム

Usage:
    python main.py --input input_photos --output classified_photos --tolerance 0.6
"""

import argparse
import sys
import os
from pathlib import Path

from src.classifier import FaceClassifier
from src.utils import setup_logging


def parse_arguments():
    """コマンドライン引数を解析する"""
    parser = argparse.ArgumentParser(
        description="顔認識による写真自動分類システム",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用例:
    python main.py --input input_photos --output classified_photos
    python main.py --input photos --output results --tolerance 0.5 --verbose
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        default='input_photos',
        help='入力写真フォルダのパス (default: input_photos)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='classified_photos',
        help='出力フォルダのパス (default: classified_photos)'
    )
    
    parser.add_argument(
        '--tolerance', '-t',
        type=float,
        default=0.6,
        help='顔認識の類似度閾値 (0.0-1.0, 小さいほど厳密) (default: 0.6)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='詳細なログを出力する'
    )
    
    return parser.parse_args()


def validate_arguments(args):
    """引数の妥当性をチェックする"""
    # 入力フォルダの存在確認
    if not os.path.exists(args.input):
        print(f"エラー: 入力フォルダが存在しません: {args.input}")
        return False
    
    if not os.path.isdir(args.input):
        print(f"エラー: 入力パスはディレクトリではありません: {args.input}")
        return False
    
    # tolerance値の範囲チェック
    if not (0.0 <= args.tolerance <= 1.0):
        print(f"エラー: tolerance値は0.0から1.0の範囲で指定してください: {args.tolerance}")
        return False
    
    return True


def print_results(stats):
    """処理結果を表示する"""
    print("\n" + "="*50)
    print("処理結果")
    print("="*50)
    print(f"処理した写真数: {stats['total_photos']}")
    print(f"顔ありの写真: {stats['photos_with_faces']}")
    print(f"顔なしの写真: {stats['photos_without_faces']}")
    print(f"検出された顔の総数: {stats['total_faces_detected']}")
    print(f"識別された人物数: {stats['persons_identified']}")
    
    if stats['total_photos'] > 0:
        face_detection_rate = (stats['photos_with_faces'] / stats['total_photos']) * 100
        print(f"顔検出率: {face_detection_rate:.1f}%")
    
    print("="*50)


def main():
    """メイン処理"""
    # コマンドライン引数の解析
    args = parse_arguments()
    
    # ログ設定
    log_level = 10 if args.verbose else 20  # DEBUG if verbose else INFO
    setup_logging(log_level)
    
    # 引数の妥当性チェック
    if not validate_arguments(args):
        sys.exit(1)
    
    print("顔認識による写真分類システム")
    print(f"入力フォルダ: {args.input}")
    print(f"出力フォルダ: {args.output}")
    print(f"類似度閾値: {args.tolerance}")
    print("-" * 50)
    
    try:
        # 分類器を初期化
        classifier = FaceClassifier(tolerance=args.tolerance)
        
        # 写真分類を実行
        stats = classifier.classify_photos(args.input, args.output)
        
        # 結果を表示
        print_results(stats)
        
        if stats['total_photos'] > 0:
            print(f"\n分類された写真は {args.output} フォルダに保存されました。")
        else:
            print(f"\n{args.input} フォルダに画像ファイルが見つかりませんでした。")
            print("対応形式: jpg, jpeg, png, bmp, tiff, gif")
    
    except KeyboardInterrupt:
        print("\n処理が中断されました。")
        sys.exit(1)
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()