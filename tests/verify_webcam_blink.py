"""Drive the standalone webcam build with recorded-style detector responses."""
import io
import base64
import os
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
        page.add_init_script('''Object.defineProperty(navigator.mediaDevices,'enumerateDevices',{
            value:async()=>[{kind:'videoinput',deviceId:'usb',label:'USB Camera'}]
        })''')
        port = os.environ.get('WEBCAM_TEST_PORT', '8765')
        page.goto(f'http://127.0.0.1:{port}/mukachi_kachi_webcam.html?still=1')
        page.wait_for_function('window.READY===true')
        assert page.locator('#surprise, #a_surprise').count() == 0
        assert page.evaluate("!('Surprise' in M.params) && M.parts.every(p=>!p.id.includes('surprise'))")
        assert page.evaluate("""()=>{
            const startup=M.params.AccessoryGain;
            M.setParam('AccessoryGain',1.3);
            document.querySelector('#reset').click();
            return startup===.25 && M.params.AccessoryGain===.25;
        }""")
        canvas_before = page.evaluate('M.canvas.toDataURL()')
        page.click('#bg_obs')
        assert page.locator('#bg_obs').get_attribute('aria-pressed') == 'true'
        assert page.locator('#stage').evaluate('node=>getComputedStyle(node).backgroundColor') == 'rgb(208, 0, 255)'
        assert page.evaluate('M.canvas.toDataURL()') == canvas_before
        key_capture = page.locator('#stage').screenshot()
        with Image.open(io.BytesIO(key_capture)) as image:
            assert image.convert('RGB').getpixel((4,4)) == (208,0,255)
        page.click('#bg')
        assert page.locator('#bg_obs').get_attribute('aria-pressed') == 'false'
        page.wait_for_function("document.querySelector('#camera_device option[value=usb]')")
        page.select_option('#camera_device','usb')
        page.click('#refresh_cameras')
        assert page.input_value('#camera_device') == 'usb'
        page.evaluate('''()=>{
            L2DTracker.prototype.start=async function(){this.running=true;window.cameraChoice=this.opts.deviceId};
            L2DTracker.prototype.calibrate=function(){window.calibrationShortcut=true};
        }''')
        page.click('#cam')
        page.wait_for_function("window.cameraChoice==='usb'")
        page.keyboard.press('c')
        assert page.evaluate('window.calibrationShortcut')
        page.click('#cam')
        # Reload to use the actual calibration and tracking functions below.
        page.reload()
        page.wait_for_function('window.READY===true')
        page.add_style_tag(content='html,body,#stage{background:white!important}'
                           '#app{display:block}#panel,#msg{display:none}'
                           '#stage{width:1350px;height:1165px}')
        page.evaluate('''()=>{
            M.stop(); M.opts.view=[0,0,1350,1165]; M.reset();
            window.t=new L2DTracker(M);
            window.feed=(time,blink=0,jaw=0,shift=0,roll=0,left=blink,scores={},eyeNoise=0,down=shift/2)=>{
                const landmarks=Array.from({length:478},()=>({x:.5+shift,y:.5+down}));
                const put=(i,x,y)=>landmarks[i]={x:x+shift,y:y+down};
                put(10,.50,.26);put(151,.50,.30);put(168,.50,.38);
                put(127,.34,.39);put(356,.66,.39);
                put(33,.38+eyeNoise,.39-eyeNoise);put(263,.62+eyeNoise,.39-eyeNoise);put(1,.5,.48);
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
                'MouthOpen','MouthForm','Smile'].map(key=>[key,M.params[key]]));
            feed(0);t.calibrate();feed(33);
        }''')

        def capture():
            return Image.open(io.BytesIO(page.locator('#c').screenshot())).convert('RGB')

        grouped = page.evaluate('''()=>{
            M.reset();window.t=new L2DTracker(M);
            const steps=[[.95,0,0],[.95,.95,33],[0,.95,66],[0,0,99]];
            return steps.map(([l,r,timestamp])=>{
                t.updateEyes(l,r,timestamp);M.render(1/60);
                return [M.params.EyeLOpen,M.params.EyeROpen,
                    M.lidMotion.EyeLOpen.closed,M.lidMotion.EyeROpen.closed];
            });
        }''')
        assert grouped[0] == [1,1,0,0]
        assert grouped[1][:2] == grouped[2][:2] == [0,0]
        assert all(left==right for _,_,left,right in grouped)
        assert grouped[3][:2] == [1,1]

        wink = page.evaluate('''()=>{
            M.reset();window.t=new L2DTracker(M);
            t.updateEyes(.95,0,0);
            t.updateEyes(.95,0,33);
            t.updateEyes(.95,0,66);
            M.render(1/60);
            const closing=[M.lidMotion.EyeLOpen.closed,M.lidMotion.EyeROpen.closed];
            M.render(1/60);
            const closed=M.lidMotion.EyeLOpen.closed;
            t.updateEyes(0,0,99);
            M.render(1/60);
            const open=M.lidMotion.EyeLOpen.closed;
            M.reset();M.renderStill();
            return {closing,closed,open};
        }''')
        assert wink['closing'][0] > 0 and wink['closing'][1] == 0
        assert wink['closed'] == 1
        assert abs(wink['closing'][0] - (1-wink['open'])) < 1e-6

        page.evaluate('window.t=new L2DTracker(M);feed(0);t.calibrate();feed(33)')

        neutral = capture()
        original = Image.open(ROOT/'character_materials/mukachi_kachi/base_front.png').convert('RGBA')
        expected = Image.new('RGBA', original.size, 'white')
        expected.alpha_composite(original)
        outer = np.ones((original.height,original.width),dtype=bool)
        outer[274:346,550:824] = False
        outer[473:551,326:401] = False
        assert np.abs(np.asarray(expected.convert('RGB'),dtype=np.int16)-np.asarray(neutral))[outer].max() <= 2
        neutral_locks = page.evaluate("['left','right'].map(s=>Array.from(M.byId['forelock_'+s]._pos))")
        before = page.evaluate('motion()')
        page.evaluate('feed(66,.35,.85,0,0,.35,{},.12)')
        partially_open = capture()
        assert page.evaluate('motion()') == before
        page.evaluate('feed(99,.95,.85,0,0,.95,{},.12);feed(132,.95,.85,0,0,.95,{},.12)')
        assert page.evaluate('motion()') == before
        assert page.evaluate('M.params.EyeLOpen<.17 && M.params.EyeROpen<.17 && M.usingOriginal')
        closed = capture()
        assert page.evaluate("['left','right'].map(s=>Array.from(M.byId['forelock_'+s]._pos))") == neutral_locks
        assert page.evaluate("M.parts.every(p=>!p.id.startsWith('lashes_over_hair_'))")
        page.evaluate('''()=>{for(const side of ['left','right'])
            M.byId['forelock_'+side].maskOnly=true; M.renderStill()}''')
        without_forelocks = capture()
        page.evaluate('''()=>{for(const side of ['left','right'])
            M.byId['forelock_'+side].maskOnly=false; M.renderStill()}''')
        for side in ('left','right'):
            part=page.evaluate("side=>{const p=M.byId['forelock_'+side];return {tex:p.tex,mesh:p.mesh,z:p.z,eye:M.byId['eye_'+side+'_0'].z}}",side)
            assert part['z']>part['eye'], side
            texture=Image.open(io.BytesIO(base64.b64decode(part['tex'].split(',',1)[1]))).convert('RGBA')
            w,h=texture.size
            x,y=np.rint(np.asarray(part['mesh']['verts'][:2]) -
                        np.asarray(part['mesh']['uvs'][:2])*[w,h]).astype(int)
            area=np.s_[y:y+h,x:x+w]
            rgba=np.asarray(texture,dtype=float)
            alpha=rgba[:,:,3:4]/255
            behind=np.asarray(without_forelocks,dtype=float)[area]
            visible=np.asarray(closed,dtype=float)[area]
            yy,xx=np.indices(alpha.shape[:2])
            corner = xx+x<593 if side=='left' else xx+x>780
            opaque = (alpha[:,:,0]>=.98) & corner & (yy+y>=301) & (yy+y<=329)
            assert np.count_nonzero(opaque)>=35, side
            assert np.max(np.abs(behind-rgba[:,:,:3]),axis=2)[opaque].max()>=12, side
            meaningful = opaque
            for frame in (neutral,partially_open,closed):
                pixels = np.asarray(frame,dtype=float)[area]
                error = np.max(np.abs(pixels-rgba[:,:,:3]),axis=2)
                assert np.quantile(error[meaningful],.95)<=8, (side,np.quantile(error[meaningful],.95))

        differences = np.any(np.asarray(neutral) != np.asarray(closed), axis=2)
        eye_pixels = np.zeros(differences.shape, dtype=bool)
        eye_pixels[245:360, 545:824] = True
        assert differences.any() and not np.any(differences & ~eye_pixels)
        page.evaluate('feed(165,.09,.8,0,0,.09,{},.1);feed(198,0,.8,0,0,0,{},.1);feed(231,0,.8,0,0,0,{},.1)')
        assert page.evaluate('motion()') == before
        page.evaluate('feed(264);feed(297)')
        assert page.evaluate('motion()') == before
        assert page.evaluate('M.params.EyeLOpen>.83 && M.params.EyeROpen>.83')
        opened = capture()
        assert np.array_equal(np.asarray(neutral), np.asarray(opened))

        # The same diagonal translation must give the same per-frame
        # BodyX/BodyY trace with or without a blink, including its reversal.
        traces = page.evaluate('''()=>{
            const trace = blinking => {
                M.reset();window.t=new L2DTracker(M);feed(0);t.calibrate();
                const shifts=[.01,.02,.03,.04,.05,.04,.03,.02,.01,0];
                return shifts.map((x,i)=>{
                    const closed=blinking&&i>=2&&i<=5;
                    feed((i+1)*33,closed?.96:0,0,x,0,closed?.96:0,{},closed?.12:0,-x/2);
                    return [M.params.BodyX,M.params.BodyY];
                });
            };
            return [trace(false),trace(true)];
        }''')
        assert traces[0] == traces[1]
        assert traces[1][4][0] < traces[1][2][0] < 0
        assert traces[1][4][1] < traces[1][2][1] < 0

        page.evaluate('M.reset();window.t=new L2DTracker(M);feed(0);t.calibrate()')
        moving_start = capture()
        # Simulate a transient kick in MediaPipe's head matrix on each
        # blink edge, independently from the stable body landmarks.
        pose_test = page.evaluate('''()=>{
            const trace = blink => {
                M.reset();window.t=new L2DTracker(M);feed(0);t.calibrate();
                return [0,0,.10,0,-.10,0,0,.05,.07,.09].map((roll,i)=>{
                    const closed=blink && ((i>=2 && i<=3) || i>=6);
                    feed((i+1)*33,closed?.96:0,0,0,roll);
                    return [M.params.AngleZ,M.params.EyeLOpen];
                });
            };
            return [trace(false),trace(true)];
        }''')
        assert [row[0] for row in pose_test[0]] == [row[0] for row in pose_test[1]]
        assert all(row[0] == 0 for row in pose_test[1][:7])
        assert pose_test[1][-1][0] > pose_test[1][-2][0] > 1
        assert pose_test[1][-1][1] == 0
        page.evaluate('M.reset();window.t=new L2DTracker(M);feed(0);t.calibrate()')
        page.evaluate('feed(33,.95,.8,.04,.04,.95,{},.08,-.02);feed(66,.95,.8,.065,.07,.95,{},.08,-.04)')
        assert page.evaluate('M.params.EyeLOpen<.17 && M.params.BodyX<-.15 && M.params.BodyY<-.1')
        assert page.evaluate('M.params.AngleZ>1 && M.params.MouthOpen===0')
        moving_blink = capture()
        page.evaluate('feed(99,0,0,.075,.07);feed(132,0,0,.08,.07);feed(165,0,0,.085,.07);feed(198,0,.65,.09,.07);feed(231,0,.65,.095,.07)')
        assert page.evaluate('M.params.MouthOpen>.3 && M.params.EyeLOpen>.83')
        moving_after = capture()
        # A neutral jaw bias must calibrate out. A small real opening should
        # register promptly, even below the former hard threshold of .18.
        page.evaluate('M.reset();window.t=new L2DTracker(M);feed(0,0,.09);t.calibrate();feed(33,0,.11)')
        assert page.evaluate('M.params.MouthOpen===0')
        page.evaluate('feed(66,0,.17);feed(99,0,.19);feed(132,0,.19)')
        assert page.evaluate('M.params.MouthOpen>.10 && M.params.MouthOpen<.45')
        page.evaluate('''()=>{for(let i=1;i<=14;i++)feed(132+i*33,0,.09)}''')
        assert page.evaluate('M.params.MouthOpen===0')

        page.evaluate('M.reset();M.renderStill()')
        plain = capture()
        page.keyboard.press('1')
        page.evaluate('M.renderStill()')
        smiling = capture()
        assert page.evaluate("M.byId.eye_left_smile._opacity===1 && M.byId.eye_right_smile._opacity===1")
        assert np.array_equal(np.asarray(plain)[365:430,631:739],np.asarray(smiling)[365:430,631:739])
        page.evaluate('M.setParams({MouthOpen:.85,MouthForm:2});M.renderStill()')
        assert page.evaluate("M.parts.some(p=>p.id.startsWith('mouth_2_')&&p._opacity===1)")
        page.keyboard.press('0')
        expressions = [('Neutral',plain),('Smile eyes / 1',smiling)]
        for form, label in enumerate(['A','I','E']):
            page.evaluate('form=>{M.reset();M.setParams({MouthOpen:1,MouthForm:form});M.renderStill()}',form)
            expressions.append((label,capture()))
        assert page.evaluate('''()=>{
            const ruby=M.byId.earring_red;
            M.setParams({AngleZ:-8,AngleY:5,Phys_earring_red:18});M.renderStill();
            const d=(positions,i)=>Math.hypot(positions[i]-positions[0],positions[i+1]-positions[1]);
            return ruby._rest.every((_,i)=>i%2!==0||Math.abs(d(ruby._rest,i)-d(ruby._pos,i))<.001);
        }''')
        page.evaluate('M.reset()')
        levels = []
        for amount in (1,.9,.75,.6,.45,.3,.15,0):
            page.evaluate('value=>{M.setParams({EyeLOpen:value,EyeROpen:value});M.renderStill()}',amount)
            levels.append(capture().crop((550,270,810,347)))
        assert len({im.tobytes() for im in levels}) == len(levels)
        assert not errors, errors

    proof = ROOT / 'docs/verification/repair_0.14.28'
    proof.mkdir(parents=True, exist_ok=True)
    (proof/'obs-key-purple.png').write_bytes(key_capture)
    sheet = Image.new('RGB', (1350, 816), 'white')
    for i, (label, image) in enumerate([('Before', neutral), ('Blink only', closed), ('After', opened)]):
        sheet.paste(image.resize((450, 388), Image.Resampling.LANCZOS), (i * 450, 20))
        ImageDraw.Draw(sheet).text((i * 450 + 6, 4), label, fill='black')
    for i, (label, image) in enumerate([('Motion starts', moving_start),
                                       ('Moving during blink', moving_blink), ('Still tracking', moving_after)]):
        sheet.paste(image.resize((450, 388), Image.Resampling.LANCZOS), (i * 450, 428))
        ImageDraw.Draw(sheet).text((i * 450 + 6, 412), label, fill='black')
    sheet.save(proof / 'blink.jpg', quality=94)
    locks = Image.new('RGB',(780,3*240),'white')
    for row,(label,frame) in enumerate([('Open',neutral),('Half-open',None),
                                       ('Closed',closed)]):
        ImageDraw.Draw(locks).text((8,row*240+4),label,fill='black')
        crop = levels[3].crop((0,4,260,76)) if frame is None else frame.crop((550,274,810,346))
        locks.paste(crop.resize((780,216)),(0,row*240+22))
    locks.save(proof/'forelocks.jpg',quality=96)
    eye_sheet = Image.new('RGB',(780,8*231),'white')
    for row, frame in enumerate(levels):
        eye_sheet.paste(frame.resize((780,231),Image.Resampling.LANCZOS),(0,row*231))
    eye_sheet.save(proof/'eyelids.jpg',quality=95)
    features = Image.new('RGB',(900,520),'white')
    for i,(label,frame) in enumerate(expressions):
        x,y = (i%3)*300,(i//3)*260
        ImageDraw.Draw(features).text((x+6,y+4),label,fill='black')
        features.paste(frame.crop((548,278,809,487)).resize((300,240),Image.Resampling.LANCZOS),(x,y+20))
    features.save(proof/'features.jpg',quality=95)
    print(f'PASS: {differences.sum()} eye pixels changed; translation matches the open-eye path on both axes while blinking.')


if __name__ == '__main__':
    main()
