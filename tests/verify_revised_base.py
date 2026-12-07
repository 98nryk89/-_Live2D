"""Render the standalone build over loopback and audit the approved rig."""
import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / 'docs/verification/repair_0.13.2'
VIEWER = ROOT / 'dist/mukachi_kachi_webcam.html'
NAMES = ('neutral', 'half blink', 'closed blink', 'mouth A', 'mouth I', 'mouth E',
         'smile', 'surprise', 'bear blink')
EXPRESSIONS = (
    {}, {'EyeLOpen': .5, 'EyeROpen': .5}, {'EyeLOpen': 0, 'EyeROpen': 0},
    {'MouthOpen': 1, 'MouthForm': 0}, {'MouthOpen': 1, 'MouthForm': 1},
    {'MouthOpen': 1, 'MouthForm': 2}, {'Smile': 1},
    {'Surprise': 1, 'Smile': 1, 'MouthOpen': 1}, {'CompanionEyeOpen': 0},
)
POSES = (
    ('front', {}), ('bear side -8', {'AngleZ': -8}), ('other side +5', {'AngleZ': 5}),
    ('left/down', {'AngleX': -5, 'AngleY': -10, 'AngleZ': -8}),
    ('right/up', {'AngleX': 5, 'AngleY': 5, 'AngleZ': 5}),
)


def rig(html):
    return json.JSONDecoder().raw_decode(html.split('window.__RIG__=', 1)[1])[0]


def sheet(name, panels, crop, columns, width):
    ratio = (crop[3] - crop[1]) / (crop[2] - crop[0])
    height = round(width * ratio) + 22
    rows = (len(panels) + columns - 1) // columns
    result = Image.new('RGB', (columns * width, rows * height), '#fafafa')
    label = ImageDraw.Draw(result)
    for i, (caption, frame) in enumerate(panels):
        x, y = i % columns * width, i // columns * height
        label.text((x + 5, y + 4), caption, fill='#222')
        result.paste(frame.crop(crop).resize((width, height - 22), Image.Resampling.LANCZOS),
                     (x, y + 22))
    result.save(PROOF / name, quality=94)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('baseline_zip', type=Path)
    parser.add_argument('--chromium', default='/usr/bin/chromium')
    parser.add_argument('--url', default='http://127.0.0.1:8765')

    args = parser.parse_args()
    PROOF.mkdir(parents=True, exist_ok=True)
    old_viewer = VIEWER.with_name('_verification_baseline.html')
    with zipfile.ZipFile(args.baseline_zip) as archive:
        old_viewer.write_bytes(archive.read(next(n for n in archive.namelist() if n.endswith('.html'))))
    baseline = rig(old_viewer.read_text())
    current = rig(VIEWER.read_text())
    def without_planar(value):
        if isinstance(value, dict):
            return {k: without_planar(v) for k, v in value.items() if k != 'planar'}
        if isinstance(value, list):
            return [without_planar(v) for v in value]
        return value

    old_params = {p['id']: p for p in baseline['params']}
    for param in current['params']:
        old = old_params[param['id']]
        if param['id'] == 'AccessoryGain':
            assert param == dict(old, default=.1)
        elif param['id'] == 'AngleZ':
            assert param == dict(old, label=param['label'])
        else:
            assert param == old
    assert baseline['physics'] == without_planar(current['physics'])
    for old, new in zip(baseline['parts'], current['parts'], strict=True):
        assert old == without_planar(new)

    original_path = ROOT / 'character_materials/mukachi_kachi/base_revised.png'
    assert base64.b64decode(current['original'].split(',', 1)[1]) == original_path.read_bytes()
    source = Image.open(original_path).convert('RGBA')
    native = np.asarray(source)
    native_parts = {p['id']: p for p in current['parts']}
    for part_id, minimum in [('body', .94), ('head', .96), ('companion', .99),
                             ('head_ear_left', .99), ('head_ear_right', .99)]:
        part = native_parts[part_id]
        raw = base64.b64decode(part['tex'].split(',', 1)[1])
        layer = np.asarray(Image.open(io.BytesIO(raw)).convert('RGBA'))
        h, w = layer.shape[:2]
        mesh = part['mesh']
        x, y = np.rint(np.array(mesh['verts'][:2]) - np.array(mesh['uvs'][:2]) * [w, h]).astype(int)
        matching = np.all(layer == native[y:y+h, x:x+w], axis=2)
        ratio = matching[layer[:, :, 3] > 220].mean()
        assert ratio >= minimum, (part_id, ratio)
    originals = []
    for background in ('white', '#262333'):
        composite = Image.new('RGBA', source.size, background)
        composite.alpha_composite(source)
        originals.append(composite.convert('RGB'))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=args.chromium,
            args=['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        errors = []

        def load(path):
            page = browser.new_page(viewport={'width': 1350, 'height': 1165})
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(args.url + '/' + path.name + '?still=1')
            page.wait_for_function('window.READY===true')
            page.evaluate('M.stop();M.opts.view=[0,0,1350,1165]')
            page.add_style_tag(content='html,body,#stage{background:transparent!important}'
                               '#app{display:block}#panel,#msg{display:none}'
                               '#stage{width:1350px;height:1165px}')
            return page

        def canvas(page, background):
            data = page.locator('#c').screenshot(omit_background=True)
            frame = Image.open(io.BytesIO(data)).convert('RGBA')
            bg = Image.new('RGBA', frame.size, background)
            bg.alpha_composite(frame)
            return bg.convert('RGB')

        def capture(page, values):
            page.evaluate('''values=>{M.reset();M.auto={blink:false,idle:false,breath:false,
                physics:true,companionBlink:false};M.setParams(values);M.renderStill(480)}''', values)
            return [canvas(page, bg) for bg in ('white', '#262333')]

        page = load(VIEWER)
        old = load(old_viewer)
        assert page.evaluate('''()=>{if(M.params.AccessoryGain!==.1)return false;
            M.setParam('AccessoryGain',1.3);document.querySelector('#reset').click();
            return M.params.AccessoryGain===.1}''')
        old_frames = capture(old, {})
        old_right_up = capture(old, POSES[-1][1])
        pose_frames = [(label, capture(page, values)) for label, values in POSES]
        assert not page.evaluate('M.usingOriginal')  # Last sample has full pose motion.
        # A compound pose applies a rotation and translation, so distances
        # across the head must match the original at every sampled vertex.
        assert page.evaluate('''()=>{const p=M.byId.head;
            const x=p._rest[0],y=p._rest[1],X=p._pos[0],Y=p._pos[1];
            for(let i=2;i<p._rest.length;i+=2){
                const before=Math.hypot(p._rest[i]-x,p._rest[i+1]-y);
                const after=Math.hypot(p._pos[i]-X,p._pos[i+1]-Y);
                if(Math.abs(before-after)>.001)return false;
            }
            return true
        }''')
        new_right_up = pose_frames[-1][1]
        sheet('right_up.jpg', [('Previous / '+bg, old_right_up[i]) for i,bg in enumerate(('white','dark'))]
              + [('Planar / '+bg, new_right_up[i]) for i,bg in enumerate(('white','dark'))],
              (480, 45, 875, 500), 2, 500)
        idle = capture(page, {})
        assert page.evaluate('M.usingOriginal')
        for expected, rendered in zip(originals, idle, strict=True):
            diff = np.abs(np.asarray(expected, dtype=np.int16) - np.asarray(rendered, dtype=np.int16))
            assert diff.max() <= 2, (diff.max(), np.mean(diff))
        sheet('original.jpg', [('Original PNG / white', originals[0]), ('Webcam / white', idle[0]),
                               ('Original PNG / dark', originals[1]), ('Webcam / dark', idle[1])],
              (0, 0, 1350, 1165), 2, 600)
        sheet('poses.jpg', [('previous '+bg, old_frames[i]) for i, bg in enumerate(('white', 'dark'))]
              + [(label+' '+bg, frames[i]) for label, frames in pose_frames
                 for i, bg in enumerate(('white', 'dark'))], (60, 0, 1350, 1165), 4, 390)
        sheet('details.jpg', [(label+' '+bg, frames[i]) for label, frames in pose_frames
                              for i, bg in enumerate(('white', 'dark'))], (345, 80, 850, 560), 2, 550)

        views = [('previous front', old_frames[0])]
        expected_mouths = ['','', '', 'mouth_0_32', 'mouth_1_32', 'mouth_2_32',
                           'mouth_smile', 'mouth_surprise', '']
        for label, values, mouth in zip(NAMES, EXPRESSIONS, expected_mouths, strict=True):
            frames = capture(page, values)
            views.extend([(label+' white', frames[0]), (label+' dark', frames[1])])
            active = page.evaluate('M.parts.filter(p=>p._opacity>0.99).map(p=>p.id)')
            assert [name for name in active if name.startswith('mouth_')] == ([mouth] if mouth else [])
            if label in ('neutral', 'half blink', 'closed blink', 'smile', 'surprise'):
                suffix = {'neutral': '2', 'half blink': '1', 'closed blink': '0',
                          'smile': 'smile', 'surprise': 'surprise'}[label]
                wanted = set() if label == 'neutral' else {f'eye_left_{suffix}', f'eye_right_{suffix}'}
                assert {n for n in active if n.startswith('eye_')} == wanted
            if label in ('smile', 'bear blink'):
                assert {'companion_eye_left_closed', 'companion_eye_right_closed'} <= set(active)
        sheet('expressions.jpg', views, (408, 232, 810, 448), 4, 430)
        assert page.evaluate('''()=>{M.reset();M.auto.companionBlink=true;M.companionPhase=3.86;
            M._drive(.02);let closed=M.params.CompanionEyeOpen;
            M._drive(.16);return closed<.5&&M.params.CompanionEyeOpen===1&&M.params.EyeLOpen===1}''')
        def drive_accessories(target):
            return target.evaluate('''()=>{M.auto.companionBlink=false;M.reset();M.renderStill(1);
                for(let n=1;n<=60;n++){
                    const t=n/240;M.setParam('BodyX',(.5*900*t*t)/135);M._drive(1/240)
                }
                M.render();return M.rig.physics.map(d=>Math.abs(M.params[d.output]))
            }''')

        previous_motion = drive_accessories(old)
        old_moving = canvas(old, 'white')
        motion = drive_accessories(page)
        assert min(motion) > .1, motion
        assert all(.4 < new / old < .6 for new, old in zip(motion, previous_motion, strict=True))
        assert not page.evaluate('M.usingOriginal')
        # Every displayed accessory mesh actually moves under a change in
        # pendulum angle, independently of the head/torso transforms.
        assert page.evaluate('''()=>M.rig.physics.every(d=>{
            const part=M.byId[d.part],p=M.params[d.output];
            M._deform(part);const moving=part._pos.slice();
            M.params[d.output]=0;M._deform(part);M.params[d.output]=p;
            return moving.some((value,i)=>Math.abs(value-part._pos[i])>.02)
        })''')
        page.evaluate('M.renderStill()')
        moving = canvas(page, 'white')
        page.evaluate('M.setParam("AngleZ",5); M.renderStill(720)')
        # Compare the deformed attachment and centre directly in render space.
        assert page.evaluate('''()=>M.rig.physics.every(d=>{
            const part={_rest:new Float32Array([...d.nativePivot,...d.nativeCom]),
                _canonical:new Float32Array([...d.pivot,...d.com]),_pos:new Float32Array(4),
                effects:M.byId[d.part].effects}; M._deform(part);
            return Math.abs(part._pos[2]-part._pos[0])<.06 && part._pos[3]>part._pos[1]})''')
        settled = canvas(page, 'white')
        sheet('ornaments.jpg', [('Previous / moving', old_moving), ('Reduced / moving', moving), ('Settled', settled)], (260, 340, 1100, 1140), 3, 510)
        page.evaluate('M.setParams({AngleZ:0,BodyX:0}); M.renderStill(720)')
        assert page.evaluate('M.usingOriginal')
        assert not errors, errors
        browser.close()
    old_viewer.unlink()
    print('PASS: native source pixels, neutral PNG render, poses, expressions, reset and nine pendulums')


if __name__ == '__main__':
    main()
