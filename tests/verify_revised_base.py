"""Render the standalone build over loopback and audit the approved rig."""
import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright


ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT / 'docs/verification/repair_0.13.0'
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
    assert baseline['params'] == current['params']
    assert baseline['physics'] == current['physics']
    for old, new in zip(baseline['parts'], current['parts'], strict=True):
        assert (old['id'], old['effects'], old['z']) == (new['id'], new['effects'], new['z'])
        assert old['tex'] != new['tex'], new['id']
    out = ROOT / 'projects/mukachi_kachi/out'
    base = np.asarray(Image.open(out.parent / 'aligned_revised/base.png'))
    bear = np.asarray(Image.open(out / 'companion.png'))
    head = np.asarray(Image.open(out / 'head.png'))
    for x0, y0, x1, y1 in [(425, 365, 478, 393), (476, 342, 525, 383)]:
        pixels = np.s_[y0:y1, x0:x1]
        owned = bear[pixels][:, :, 3] > 0
        assert np.count_nonzero(owned) > 100
        assert np.array_equal(bear[pixels][owned], base[pixels][owned])
        assert not np.any(head[pixels][:, :, 3][owned])
    neck = np.asarray(Image.open(out / 'neck.png'))
    visible_neck = (np.asarray(Image.open(out.parent / 'v_neck_visible_mask.png')) > 0)
    hidden_seam = (np.asarray(Image.open(out.parent / 'v_neck_occluded_repair_mask.png')) > 0)
    preserved = visible_neck & ~hidden_seam
    assert np.array_equal(neck[preserved], base[preserved])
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
        assert page.evaluate('''()=>{if(M.params.AccessoryGain!==.2)return false;
            M.setParam('AccessoryGain',1.3);document.querySelector('#reset').click();
            return M.params.AccessoryGain===.2}''')
        old_frames = capture(old, {})
        pose_frames = [(label, capture(page, values)) for label, values in POSES]
        sheet('poses.jpg', [('0.12.2 '+bg, old_frames[i]) for i, bg in enumerate(('white', 'dark'))]
              + [(label+' '+bg, frames[i]) for label, frames in pose_frames
                 for i, bg in enumerate(('white', 'dark'))], (60, 0, 1350, 1165), 4, 390)
        sheet('details.jpg', [(label+' '+bg, frames[i]) for label, frames in pose_frames
                              for i, bg in enumerate(('white', 'dark'))], (345, 80, 850, 560), 2, 550)

        views = [('0.12.2 front', old_frames[0])]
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
                assert {n for n in active if n.startswith('eye_')} == {
                    f'eye_left_{suffix}', f'eye_right_{suffix}'}
            if label in ('smile', 'bear blink'):
                assert {'companion_eye_left_closed', 'companion_eye_right_closed'} <= set(active)
        sheet('expressions.jpg', views, (408, 232, 810, 448), 4, 430)
        assert page.evaluate('''()=>{M.reset();M.auto.companionBlink=true;M.companionPhase=3.86;
            M._drive(.02);let closed=M.params.CompanionEyeOpen;
            M._drive(.16);return closed<.5&&M.params.CompanionEyeOpen===1&&M.params.EyeLOpen===1}''')
        page.evaluate('M.auto.companionBlink=false; M.reset(); M.renderStill(1)')
        motion = page.evaluate('''()=>{for(let n=1;n<=60;n++){
            const t=n/240;M.setParams({BodyX:(.5*900*t*t)/135,AngleZ:-8*t});M._drive(1/240)}
            M.render();return M.rig.physics.map(d=>Math.abs(M.params[d.output]))}''')
        assert min(motion) > .1
        moving = canvas(page, 'white')
        page.evaluate('M.renderStill(720)')
        # Compare the deformed attachment and centre directly in render space.
        assert page.evaluate('''()=>M.rig.physics.every(d=>{
            const part={_rest:new Float32Array([...d.pivot,...d.com]),_pos:new Float32Array(4),
                effects:M.byId[d.part].effects}; M._deform(part);
            return Math.abs(part._pos[2]-part._pos[0])<.06 && part._pos[3]>part._pos[1]})''')
        settled = canvas(page, 'white')
        sheet('ornaments.jpg', [('moving', moving), ('settled', settled)], (260, 340, 1100, 1140), 2, 630)
        assert not errors, errors
        browser.close()
    old_viewer.unlink()
    print('PASS: rig and physics, bear ownership, all rendered poses and expressions, reset and pendulum')


if __name__ == '__main__':
    main()
