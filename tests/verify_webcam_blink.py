"""Drive the standalone webcam build with recorded-style detector responses."""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path='/usr/bin/chromium',
                                     args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport={'width': 1350, 'height': 1165})
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto('http://127.0.0.1:8765/mukachi_kachi_webcam.html?still=1')
        page.wait_for_function('window.READY===true')
        page.add_style_tag(content='html,body,#stage{background:white!important}'
                           '#app{display:block}#panel,#msg{display:none}'
                           '#stage{width:1350px;height:1165px}')
        page.evaluate('''()=>{
            M.stop(); M.opts.view=[0,0,1350,1165]; M.reset();
            window.t=new L2DTracker(M);
            window.feed=(time,blink=0,jaw=0,shift=0,roll=0,left=blink,scores={})=>{
                const landmarks=Array.from({length:478},()=>({x:.5+shift,y:.5}));
                const put=(i,x,y)=>landmarks[i]={x:x+shift,y};
                put(33,.38,.39);put(263,.62,.39);put(1,.5,.48);
                put(152,.5,.59);put(61,.46,.54);put(291,.54,.54);
                put(13,.5,.54);put(14,.5,.54+jaw*.045);
                const c=Math.cos(roll),s=Math.sin(roll);
                const categories=Object.entries({eyeBlinkLeft:left,eyeBlinkRight:blink,
                    jawOpen:jaw,...scores}).map(([categoryName,score])=>({categoryName,score}));
                t.landmarker={detectForVideo:()=>({faceLandmarks:[landmarks],
                    facialTransformationMatrixes:[{data:[c,s,0,0,-s,c,0,0,0,0,1,0,0,0,0,1]}],
                    faceBlendshapes:[{categories}]})};
                t.feed(null,time); M.renderStill();
            };
            window.motion=()=>Object.fromEntries(['BodyX','BodyY','AngleX','AngleY','AngleZ',
                'MouthOpen','MouthForm','Smile','Surprise'].map(key=>[key,M.params[key]]));
            feed(0);t.calibrate();feed(33);
        }''')

        def capture():
            return Image.open(io.BytesIO(page.locator('#c').screenshot())).convert('RGB')

        neutral = capture()
        before = page.evaluate('motion()')
        page.evaluate('feed(66,.35,.85,.12,.4)')
        assert page.evaluate('motion()') == before
        page.evaluate('feed(99,.95,.85,.12,.4);feed(132,.95,.85,.12,.4)')
        assert page.evaluate('motion()') == before
        assert page.evaluate('M.params.EyeLOpen<.17 && M.params.EyeROpen<.17 && M.usingOriginal')
        closed = capture()
        differences = np.any(np.asarray(neutral) != np.asarray(closed), axis=2)
        eye_pixels = np.zeros(differences.shape, dtype=bool)
        eye_pixels[245:360, 545:820] = True
        assert differences.any() and not np.any(differences & ~eye_pixels)
        page.evaluate('feed(165,.09,.8,.1,.35);feed(198,0,.8,.1,.35);feed(231,0,.8,.1,.35)')
        assert page.evaluate('motion()') == before
        page.evaluate('feed(264);feed(297)')
        assert page.evaluate('motion()') == before
        assert page.evaluate('M.params.EyeLOpen>.83 && M.params.EyeROpen>.83')
        opened = capture()
        assert np.array_equal(np.asarray(neutral), np.asarray(opened))

        # Speaking and body movement resume. A subsequent one-sided blink
        # holds the already-open mouth rather than closing or changing it.
        page.evaluate('feed(330,0,.65,.05,.10);feed(363,0,.65,.05,.10)')
        talking = page.evaluate('motion()')
        assert talking['MouthOpen'] > .3 and abs(talking['BodyX']) > .1
        page.evaluate('feed(396,0,0,-.1,-.35,.95);feed(429,0,0,-.1,-.35,.95)')
        assert page.evaluate('motion()') == talking
        assert page.evaluate('M.params.EyeLOpen<.17 && M.params.EyeROpen>.83')
        page.evaluate('''()=>{for(let i=1;i<=14;i++)feed(429+i*33);
            M.renderStill()}''')
        assert page.evaluate('M.params.MouthOpen < .005 && Math.abs(M.params.BodyX) < .005')
        assert not errors, errors

    proof = ROOT / 'docs/verification/repair_0.13.3'
    proof.mkdir(parents=True, exist_ok=True)
    sheet = Image.new('RGB', (1350, 408), 'white')
    for i, (label, image) in enumerate([('Before', neutral), ('Blink only', closed), ('After', opened)]):
        sheet.paste(image.resize((450, 388), Image.Resampling.LANCZOS), (i * 450, 20))
        ImageDraw.Draw(sheet).text((i * 450 + 6, 4), label, fill='black')
    sheet.save(proof / 'blink.jpg', quality=94)
    print(f'PASS: {differences.sum()} eye pixels changed; pose and mouth held through bilateral blink and wink.')


if __name__ == '__main__':
    main()
