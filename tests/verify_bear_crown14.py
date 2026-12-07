"""Audit crown restoration and reduced gain and white-background render, including tilted poses."""
from pathlib import Path
import json,io,base64,zipfile
import numpy as np
from PIL import Image,ImageDraw
from playwright.sync_api import sync_playwright
R=Path(__file__).resolve().parents[1];D=R/'docs/verification/repair_0.12.2';D.mkdir(exist_ok=True);checks=[]
def check(n,v):
 assert v,n
 checks.append(n);print('PASS',n,flush=True)
def rig(s):return json.JSONDecoder().raw_decode(s.split('window.__RIG__=',1)[1])[0]
with zipfile.ZipFile(R/'dist/mukachi_kachi_webcam_0.12.1.zip') as z:oldhtml=z.read('Mukachi_Webcam_0.12.1/mukachi_kachi_webcam_0.12.1.html').decode()
new=rig((R/'dist/mukachi_kachi_webcam.html').read_text());old=rig(oldhtml);oparts={p['id']:p for p in old['parts']}
check('all motion ranges and physics unchanged',[{k:v for k,v in p.items() if not(p['id']=='AccessoryGain' and k=='default')} for p in new['params']]==[{k:v for k,v in p.items() if not(p['id']=='AccessoryGain' and k=='default')} for p in old['params']] and new['physics']==old['physics'])
check('accessory gain default is 0.20',next(p for p in new['params'] if p['id']=='AccessoryGain')['default']==.20)
source=np.array(Image.open(R/'character_materials/mukachi_kachi/base.png').convert('RGBA'));changed=[]
for p in new['parts']:
 o=oparts[p['id']];check('effects unchanged '+p['id'],p['effects']==o['effects'])
 a=np.array(Image.open(io.BytesIO(base64.b64decode(p['tex'].split(',',1)[1]))));b=np.array(Image.open(io.BytesIO(base64.b64decode(o['tex'].split(',',1)[1]))));diff=np.any(a!=b,axis=2)
 if diff.any():
  changed.append(p['id']);yy,xx=np.where(diff);check('change restricted to crown junction '+p['id'],xx.min()>=420 and xx.max()<485 and yy.min()>=360 and yy.max()<400)
 if p['id']=='companion':
  check('restored crown has exact source RGB and alpha',np.array_equal(a[diff],source[diff]));check('missing crown outline restored',int(np.count_nonzero(diff & (a[:,:,3]>200) & (a[:,:,:3].max(axis=2)<110)))>=15);check('approved ear unchanged',np.array_equal(a[340:365,478:525],b[340:365,478:525]))
check('only companion and neighboring hair ownership changed',set(changed)=={'companion','head'})
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path='/usr/bin/chromium',args=['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']);errors=[]
 def setup(url):
  p=b.new_page(viewport={'width':1350,'height':1165});p.on('pageerror',lambda e:errors.append(str(e)));p.goto(url);p.wait_for_function('window.READY===true');p.evaluate('M.stop();M.reset();M.auto={blink:false,idle:false,breath:false,physics:false,companionBlink:false};M.opts.view=[0,0,1350,1165]');p.add_style_tag(content='html,body,#stage{background:white!important}#app{display:block}#panel,#msg{display:none}#stage{width:1350px;height:1165px}');return p
 tmp=R/'dist/_before_crown14.html';tmp.write_text(oldhtml);p=setup('http://127.0.0.1:8089/mukachi_kachi_webcam.html');op=setup('http://127.0.0.1:8089/_before_crown14.html')
 check('startup and reset restore gain 0.20',p.evaluate('()=>{const startup=M.params.AccessoryGain;M.setParam("AccessoryGain",1);M.reset();return startup===.20 && M.params.AccessoryGain===.20}'))
 sheet=Image.new('RGB',(1400,600),'white');draw=ImageDraw.Draw(sheet)
 for i,(pg,label,z) in enumerate([(op,'Before / white',0),(p,'Restored / white',0),(p,'Bear-side tilt 8',-8),(p,'Other-side tilt 5',5)]):
  pg.evaluate('z=>{M.reset();M.setParam("AngleZ",z);M.renderStill()}',z);im=Image.open(io.BytesIO(pg.locator('#c').screenshot())).convert('RGB');sheet.paste(im.crop((350,320,610,565)).resize((350,330)),(i*350,35));sheet.paste(im.crop((425,360,480,396)).resize((350,230)),(i*350,370));draw.text((i*350+8,10),label,fill='black')
 sheet.save(D/'bear_crown_white.jpg');check('no rendering script errors',not errors);op.close();p.close();tmp.unlink();b.close()
(D/'bear_crown14_results.json').write_text(json.dumps({'passed':checks,'scope':'source preservation and Chromium render on white; physical Mac camera and OBS unverified'},indent=2))
