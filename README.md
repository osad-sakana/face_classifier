# 顔認識による写真分類システム

写真から顔を検出し、同一人物の写真を自動的に分類するPythonアプリケーションです。

## 特徴

- **自動顔認識**: face_recognitionライブラリを使用した高精度な顔検出・識別
- **複数顔対応**: 1枚の写真に複数の顔がある場合、それぞれの人物ディレクトリにコピー
- **重複回避**: 同名ファイルが存在する場合、自動で番号を付加して保存
- **顔なし処理**: 顔が検出されない写真は専用の`no_face`ディレクトリに分類
- **進捗表示**: 処理の進捗と統計情報をリアルタイム表示
- **コマンドライン対応**: 豊富なオプションでカスタマイズ可能

## 必要環境

- Python 3.8以上
- Poetry（依存関係管理）

## インストール

1. **リポジトリをクローン**

   ```bash
   git clone <repository-url>
   cd face_classifier
   ```

2. **Poetryで依存関係をインストール**

   ```bash
   poetry install
   ```

3. **仮想環境をアクティベート**

   ```bash
   poetry shell
   ```

## 使用方法

### 基本的な使用方法

```bash
python main.py --input input_photos --output classified_photos
```

### コマンドラインオプション

```bash
python main.py [OPTIONS]

オプション:
  -i, --input TEXT     入力写真フォルダのパス (default: input_photos)
  -o, --output TEXT    出力フォルダのパス (default: classified_photos)
  -t, --tolerance FLOAT 顔認識の類似度閾値 (0.0-1.0, 小さいほど厳密) (default: 0.6)
  -v, --verbose        詳細なログを出力する
  --help              ヘルプメッセージを表示
```

### 使用例

```bash
# 基本的な分類
python main.py

# カスタムフォルダを指定
python main.py --input my_photos --output sorted_photos

# 厳密な顔認識（false positive を減らす）
python main.py --tolerance 0.4 --verbose

# 緩い顔認識（false negative を減らす）
python main.py --tolerance 0.8
```

## ディレクトリ構造

### 実行前

```text
face_classifier/
├── input_photos/          # ここに分類したい写真を配置
│   ├── photo1.jpg
│   ├── photo2.png
│   └── ...
└── ...
```

### 実行後

```text
face_classifier/
├── input_photos/          # 元の写真（変更されません）
├── classified_photos/     # 分類結果
│   ├── person_000/        # 最初に検出された人物
│   │   ├── photo1.jpg
│   │   └── photo5.jpg
│   ├── person_001/        # 2番目に検出された人物
│   │   ├── photo2.jpg
│   │   └── photo3.jpg
│   ├── person_002/        # 3番目に検出された人物
│   │   └── photo4.jpg
│   └── no_face/          # 顔が検出されなかった写真
│       └── landscape.jpg
└── ...
```

## 対応画像形式

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- TIFF (.tiff)
- GIF (.gif)

## 設定

### tolerance（類似度閾値）について

- **0.0 - 0.4**: 非常に厳密（同一人物でも別人と判定される可能性）
- **0.4 - 0.6**: 厳密（推奨、false positive が少ない）
- **0.6 - 0.8**: 標準（デフォルト値）
- **0.8 - 1.0**: 緩い（別人でも同一人物と判定される可能性）

## ログ

実行時に以下のファイルが生成されます：

- `face_classifier.log`: 詳細なログファイル

## 開発者向け

### テストの実行

```bash
poetry run pytest tests/ -v
```

### コード品質チェック

```bash
# コードフォーマット
poetry run black src/ tests/ main.py

# リンター
poetry run flake8 src/ tests/ main.py
```

### プロジェクト構造

```text
face_classifier/
├── src/
│   ├── __init__.py
│   ├── classifier.py      # FaceClassifierクラス
│   └── utils.py          # ユーティリティ関数
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py
│   └── test_utils.py
├── input_photos/         # 入力フォルダ
├── classified_photos/    # 出力フォルダ
├── main.py              # エントリーポイント
├── pyproject.toml       # Poetry設定
└── README.md
```

## トラブルシューティング

### よくある問題

1. **依存関係のインストールエラー**

   ```bash
   # システムの依存関係が不足している場合
   # Ubuntu/Debian:
   sudo apt-get install cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev
   
   # macOS (Homebrew):
   brew install cmake
   ```

2. **メモリ不足エラー**
   - 大量の高解像度画像を処理する場合、メモリ使用量が増加します
   - バッチサイズを小さくするか、画像を分割して処理してください

3. **顔認識精度の問題**
   - `--tolerance`値を調整してください
   - 照明条件や画像品質が影響する場合があります

### パフォーマンスチューニング

- **GPU加速**: `dlib`をGPU対応でコンパイルすると高速化できます
- **画像サイズ**: 入力画像のサイズを下げると処理速度が向上します
- **並列処理**: 大量の画像処理時は、バッチ処理の実装を検討してください

## ライセンス

このプロジェクトはMITライセンスの下で公開されています。

## 貢献

プルリクエストやイシューの報告を歓迎します。

1. フォークする
2. フィーチャーブランチを作成する (`git checkout -b feature/amazing-feature`)
3. 変更をコミットする (`git commit -m 'Add some amazing feature'`)
4. ブランチにプッシュする (`git push origin feature/amazing-feature`)
5. プルリクエストを開く

## 謝辞

- [face_recognition](https://github.com/ageitgey/face_recognition) - 高精度な顔認識ライブラリ
- [OpenCV](https://opencv.org/) - コンピュータビジョンライブラリ
- [dlib](http://dlib.net/) - 機械学習ライブラリ
