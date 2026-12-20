# 無価値価値 Webカメラモデル

このブランチは試作版 **0.14.28** です。FinderでZIPを展開し、同梱のHTMLをMacのGoogle Chromeで直接開きます。「開始」でカメラを許可し、正面を向いて口を閉じた状態で「正面を記録」を押してください。顔追跡ライブラリとモデルの読み込みにはインターネット接続が必要です。iPhone、VTube Studio、Node.js、中継サーバーは不要です。

[配布ZIP](https://github.com/98nryk89/-_Live2D/raw/refs/heads/codex/forelock-color-trial/dist/mukachi_kachi_webcam_0.14.28.zip) · [描画確認](docs/verification/repair_0.14.28) · [今回の変更と検査](docs/webcam-native-artwork.md)

静止時は添付PNGをそのまま表示し、瞬きや口だけが動くときは該当箇所に差分を重ねます。実Macカメラ、顔追跡の実動作、OBSは未確認です。引継ぎ元の原本・旧配布は [0.12.2の基準コミット](https://github.com/98nryk89/-Live2D/tree/4b3b9db5a9f261acf8c34814dc56ccdfb23352fb) にあります。

## 再生成

Python仮想環境で `requirements-validated.txt` を導入してから、次を順に実行します。

```sh
python tools/prepare_character.py
python tools/prepare_revision4.py
python tools/prepare_revised_base.py
python tools/build_character.py
python tools/export_webcam.py
```

新規添付の透過原本は `character_materials/mukachi_kachi/base_front.png`、旧原本は同ディレクトリの `base.png` です。配布HTMLとZIPは `dist/` に出力されます。

OBSで背景を抜くときは、ビューアーの「OBS用カラーキー」を押し、OBSで既存のクロマキーを無効にして「カラーキー」を追加します。カスタム色は `#D000FF`、開始値は類似性260、滑らかさ80です。
