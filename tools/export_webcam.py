"""Standalone webcam export following V/codex/webcam-distribution, without iPhone input/relay."""
from pathlib import Path
import json,base64,hashlib,zipfile
R=Path(__file__).resolve().parents[1];O=R/'projects/mukachi_kachi/out';D=R/'dist'
D.mkdir(parents=True,exist_ok=True)
rig=json.loads((O/'rig.json').read_text())
for part in rig['parts']:part['tex']='data:image/png;base64,'+base64.b64encode((O/part['tex']).read_bytes()).decode()
rig['original']='data:image/png;base64,'+base64.b64encode((O/rig['original']).read_bytes()).decode()
s=(R/'viewer/webcam.html').read_text()
for name in ['pendulum.js','runtime.js','tracking.js']:
 code=(R/'viewer'/name).read_text().replace('</script','<\\/script')
 s=s.replace(f'<script src="{name}"></script>','<script>'+code+'</script>')
s=s.replace('<script>\nconst q=','<script>window.__RIG__='+json.dumps(rig,ensure_ascii=False,separators=(',',':'))+';</script>\n<script>\nconst q=',1)
assert 'window.__RIG__=' in s
assert 'WebSocket(' not in s and 'iOSTrackingDataRequest' not in s
html=D/'mukachi_kachi_webcam.html';html.write_text(s)
readme='''無価値価値 Webカメラ専用版 0.14.25

GitHubからこのZIPを保存し、MacのFinderの「ダウンロード」で展開してください。
中の mukachi_kachi_webcam_0.14.25.html をGoogle Chromeで開き、カメラを選択して「開始」を押します。
Macで展開したファイルを直接開いてください。

元のVプロジェクトと同じ、単一HTML＋Webカメラ追跡方式です。
iPhone、VTube Studio、Node.js、npm、中継サーバーは不要です。
顔認識用ライブラリとモデルの読み込みにはインターネット接続が必要です。
正面・閉じ口で「正面を記録」。1=笑い目（目元のみ）、0=通常です。
静止時は提供された原本の姿勢と形を保ちます。原本の姿勢を基準に、画面左（熊側）は最大4.8度、反対側は最大3度の軽い傾きです。上下左右の視線には小さな平面移動を使います。V完成版を基準に頭・首・胴を分け、首は元絵の輪郭と陰影を使っています。
通常の瞬きは原本の開眼、半目3枚と閉眼を、目元だけで滑らかにつなぎます。口と目は提供済みの形を使い、新しい原本に合わせて色を調整しています。
イヤリング2点とタッセル7点の重力と、揺れ量の初期値は0.10です。熊の笑顔と約4秒ごとの瞬きも維持しています。
首元の支点と動きはV完成版の値をこのキャラの顎・襟の位置に対応させています。生成した首肌は使用しません。熊の耳と頭頂部には新しい原本の輪郭を使っています。描画確認画像を同梱しています。
体の移動は額・鼻筋・こめかみを使って追跡し、瞬きの間も続きます。
OBSで背景を抜く場合、「OBS用カラーキー」を押します。
OBSのキャプチャソースに既存の「クロマキー」があれば無効にし、「カラーキー」を追加します。キー色を「カスタム」、色を #D000FF（R208 G0 B255）に設定します。
類似性260、滑らかさ80を開始値にします。色補正の各項目は初期値で使います。
この版の実MacカメラとOBSは未確認です。
'''
archive=D/'mukachi_kachi_webcam_0.14.25.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 z.write(html,'Mukachi_Webcam_0.14.25/mukachi_kachi_webcam_0.14.25.html')
 z.writestr('Mukachi_Webcam_0.14.25/はじめに.txt',readme)
 for name in ['blink.jpg','eyelids.jpg','forelocks.jpg','features.jpg','obs-key-purple.png','obs-key-simulation.png','companion-outer-ear.jpg']:
  proof=R/'docs/verification/repair_0.14.25'/name
  if proof.exists():z.write(proof,'Mukachi_Webcam_0.14.25/確認画像/'+name)
 original=R/'character_materials/mukachi_kachi/base_front.png'
 z.writestr('Mukachi_Webcam_0.14.25/VERSION.txt',
            'Distribution 0.14.25\n'
            + 'HTML SHA256 '+hashlib.sha256(html.read_bytes()).hexdigest()+'\n'
            + 'Original PNG SHA256 '+hashlib.sha256(original.read_bytes()).hexdigest()+'\n'
            + 'Baseline: 98nryk89/-Live2D @4b3b9db5a9f261acf8c34814dc56ccdfb23352fb\n')
with zipfile.ZipFile(archive) as z:assert z.testzip() is None and z.read('Mukachi_Webcam_0.14.25/mukachi_kachi_webcam_0.14.25.html')==html.read_bytes()
print(archive)
