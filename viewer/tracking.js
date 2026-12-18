/* Webcam face tracking -> model params, using MediaPipe Face Landmarker (loaded from CDN in the user's browser).
 * Verified in the headless dev container with a closed-loop test (tools/track_test.py): the model is rendered at known
 * poses, mirrored like a webcam selfie, fed through MediaPipe, and the recovered params are compared with the input.
 * A real camera was NOT available there; the invert checkboxes and the "calibrate" button remain for per-setup tuning.
 */
(function (global) {
  'use strict';
  const OVR = global.L2D_MP || {};      // tests / offline use can point these at local copies
  const CDN = OVR.cdn || 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14';
  const MODEL = OVR.model || 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  // Forehead, nose bridge and temple landmarks, outside the eyelids and lips.
  const BODY_POINTS = [10, 151, 168, 127, 356];
  const median = values => values.sort((a,b) => a-b)[Math.floor(values.length / 2)];

  // MediaPipe uses a column-major 4x4 face transform. Translation and scale
  // must not masquerade as neck rotation. Euler angles are in camera degrees.
  function rotationFromMatrix(data) {
    if (!data || data.length !== 16 || !Array.from(data).every(Number.isFinite)) return null;
    if (Math.hypot(data[0],data[1],data[2]) < .5 || Math.hypot(data[6],data[10]) < .1) return null;
    const degrees = 180 / Math.PI;
    return {
      yaw: Math.atan2(-data[2], Math.hypot(data[0],data[1])) * degrees,
      pitch: Math.atan2(data[6],data[10]) * degrees,
      roll: Math.atan2(data[1],data[0]) * degrees,
    };
  }

  // Detector samples for the two eyes can cross the blink threshold one
  // camera frame apart. Classify once at onset, then follow the live sample.
  function pairBlinkInput(state,left,right,time) {
    const closing = .78, reopened = .84, pairingMs = 45;
    if (state.mode==='paired') {
      if (Math.min(left,right)>=reopened) state.mode=null;
      const shared = Math.min(left,right);
      return [shared,shared];
    }
    if (state.mode==='single') {
      if (Math.min(left,right)>=reopened) state.mode=null;
      return [left,right];
    }
    const starts = left<=closing || right<=closing;
    if (!state.first && !starts) return [left,right];
    state.first ??= {time,left:1,right:1};
    const first = state.first;
    if (time-first.time <= pairingMs) {
      first.left=Math.min(first.left,left);
      first.right=Math.min(first.right,right);
      if (first.left<=closing && first.right<=closing) {
        state.first=null;
        state.mode='paired';
        const shared=Math.min(first.left,first.right);
        return [shared,shared];
      }
      if (time-first.time < pairingMs) return state.previous || [1,1];
    }
    state.first=null;
    state.mode='single';
    return [Math.min(left,first.left),Math.min(right,first.right)];
  }

  function cameraMessage(error) {
    if(error?.name==='CameraContextError')return error.message;
    if(error?.cameraStage==='camera'){
      if(['NotAllowedError','PermissionDeniedError'].includes(error.name)||/permission denied/i.test(error.message||''))
        return 'カメラへのアクセスが拒否されました。Macの「システム設定 → プライバシーとセキュリティ → カメラ」でGoogle ChromeをONにし、Chromeを⌘Qで終了して開き直してください。Chromeのこのページのカメラ許可も確認してください。チャット内プレビューではなく、ChromeでHTMLを直接開いてください。';
      if(['NotFoundError','DevicesNotFoundError'].includes(error.name))return 'カメラが見つかりません。Macにカメラが接続されているか確認してください。';
      if(['NotReadableError','TrackStartError'].includes(error.name))return 'カメラを読み取れません。Zoomなどカメラを使うアプリを終了して、もう一度試してください。';
    }
    if(error?.cameraStage==='tracker')return 'カメラの取得は成功しましたが、顔追跡の読み込みに失敗しました。インターネット接続を確認してください。詳細：'+error.message;
    return '開始できません：'+(error?.message||String(error));
  }
  global.L2DCamera={message:cameraMessage};

  class Tracker {
    constructor(model, opts = {}) {
      this.m = model; this.opts = Object.assign({ invX: false, invY: false, invZ: false, smooth: 0.45, gainX: 1, gainY: 1, gainZ: 1, gainMove: 1, autoSmile: true, autoSurprise: true }, opts);
      this.neutral = { yaw: 0, pitch: 0.45, rotation: null };
      this.bodySample = null; this.bodyNeutral = null;
      this.raw = null; this.state = {}; this.running = false;
      this.eyePair = {};
      this.blinkGuard = false; this.eyesOpenSince = null;
      this.smileHold = 0; this.smileRelease = 0; this.autoSmiling = false; this.lastSmileTime = null;
      this.surpriseHold = 0; this.surpriseRelease = 0; this.autoSurprised = false;
      this.mouthActive = false; this.mouthForm = 0; this.mouthCandidate = 0; this.mouthCandidateMs = 0;
    }

    async load(delegate = 'GPU') {
      const vision = await import(CDN + '/vision_bundle.mjs');
      const fileset = await vision.FilesetResolver.forVisionTasks(CDN + '/wasm');
      this.landmarker = await vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL, delegate },
        outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true, runningMode: 'VIDEO', numFaces: 1,
      });
    }

    async start(video, onStatus = () => {}) {
      const contextError=message=>Object.assign(new Error(message),{name:'CameraContextError'});
      if(global.isSecureContext===false||!navigator.mediaDevices?.getUserMedia)throw contextError('この画面ではカメラを使えません。ダウンロードしたHTMLをChromeで直接開くか、HTTPSのページで開いてください。');
      const policy=document.permissionsPolicy||document.featurePolicy;
      if(policy?.allowsFeature&&!policy.allowsFeature('camera'))throw contextError('このプレビュー画面ではカメラが許可されていません。チャット内ではなく、ChromeでHTMLを直接開いてください。');
      onStatus('カメラを起動中…');
      try {
        const camera = this.opts.deviceId
          ? { deviceId: { exact: this.opts.deviceId } } : { facingMode: 'user' };
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {width: 640, height: 480, ...camera}, audio: false
        });
        video.srcObject = stream;this.video=video;await video.play();
      }catch(error){error.cameraStage='camera';throw error}
      onStatus('カメラを取得しました。顔追跡を読み込み中…');
      try{await this.load()}catch(error){error.cameraStage='tracker';throw error}
      this.video = video; this.running = true; this._lastT = -1; this._onStatus = onStatus; this._miss = 0;
      onStatus('トラッキング中');
      const loop = () => { if (!this.running) return; this._step(); requestAnimationFrame(loop); };
      loop();
    }

    stop() {
      this.running = false;
      if (this.video && this.video.srcObject) this.video.srcObject.getTracks().forEach(t => t.stop());
    }

    setAutoSmile(enabled) {
      this.opts.autoSmile = !!enabled;
      this.smileHold = 0; this.smileRelease = 0; this.autoSmiling = false; this.lastSmileTime = null;
      if (enabled) this.m.setParam('Smile',0);
    }

    setAutoSurprise(enabled) {
      this.opts.autoSurprise = !!enabled;
      this.surpriseHold = 0; this.surpriseRelease = 0; this.autoSurprised = false;
      this.lastSmileTime = null;
      if (enabled) this.m.setParam('Surprise',0);
    }

    calibrate() {
      if (!this.bodySample) return;
      this.bodyNeutral = this.bodySample;
      this.eyePair = {};
      if (this.raw) this.neutral = { ...this.raw };
      for (const key of ['BodyX','BodyY','AngleX','AngleY','AngleZ']) this.state[key] = 0;
      this.m.setParams({ BodyX: 0, BodyY: 0, AngleX: 0, AngleY: 0, AngleZ: 0 });
      this.mouthActive = false;
      this.mouthCandidateMs = 0;
      this.state.MouthOpen = 0;
      this.m.setParam('MouthOpen',0);
      this.setAutoSmile(this.opts.autoSmile);
      this.setAutoSurprise(this.opts.autoSurprise);
    }

    _step() {
      const v = this.video; if (!v || v.readyState < 2 || v.currentTime === this._lastT) return;
      this._lastT = v.currentTime;
      const ok = this.feed(v, performance.now());
      if (!ok) { if (++this._miss === 30 && this._onStatus) this._onStatus('顔が検出できません。明るさ・カメラの向きを確認してください'); }
      else { if (this._miss >= 30 && this._onStatus) this._onStatus('トラッキング中'); this._miss = 0; }
    }

    updateBody(landmarks) {
      const points = BODY_POINTS.map(i => landmarks[i]);
      if (!points.every(p => p && Number.isFinite(p.x) && Number.isFinite(p.y))) return;
      const span = Math.hypot(points[4].x-points[3].x, points[4].y-points[3].y);
      if (span < .001) return;
      this.bodySample = {points, scale: span * .75};
      this.bodyNeutral ??= this.bodySample;
      const reference = this.bodyNeutral;
      for (const [axis, key, sign] of [['x','BodyX',this.opts.invX ? 1 : -1],
                                      ['y','BodyY',this.opts.invY ? -1 : 1]]) {
        const shift = median(points.map((point,i) => point[axis]-reference.points[i][axis])) / reference.scale;
        const movement = Math.sign(shift) * Math.max(0, Math.abs(shift) - .012);
        const target = clamp(sign * movement * 1.5 * this.opts.gainMove, -1, 1);
        const previous = this.state[key] ?? 0;
        this.state[key] = previous + (target-previous) * (1-this.opts.smooth);
        this.m.setParam(key,this.state[key]);
      }
    }

    updateEyes(blinkLeft, blinkRight, tsMs) {
      const dt = this.lastEyeTime == null ? 1/30 : clamp((tsMs-this.lastEyeTime)/1000,0,.1);
      this.lastEyeTime = tsMs;
      const open = blink => clamp(1 - (blink - .15)/.5,0,1);
      const left=open(blinkLeft), right=open(blinkRight);
      if (this.m.rig?.eyeMode==='native-blink') {
        const values=pairBlinkInput(this.eyePair,left,right,tsMs);
        this.eyePair.previous=values;
        this.m.setParams({EyeLOpen:values[0],EyeROpen:values[1]});
        return;
      }
      for (const [key,target] of [['EyeLOpen',left],['EyeROpen',right]]) {
        const previous=this.state[key] ?? 1;
        this.state[key]=previous+(target-previous)*(1-Math.exp(-dt/(target<previous?.018:.03)));
        this.m.setParam(key,this.state[key]);
      }
    }

    // process one frame (video element, canvas or image) taken by an UN-mirrored camera
    feed(source, tsMs) {
      const res = this.landmarker.detectForVideo(source, tsMs);
      if (!res.faceLandmarks || !res.faceLandmarks.length) {
        this.eyePair = {};
        if (this.opts.autoSmile) this.setAutoSmile(true);
        if (this.opts.autoSurprise) this.setAutoSurprise(true);
        return false;
      }
      const bs = {};
      if (res.faceBlendshapes?.[0]) {
        for (const c of res.faceBlendshapes[0].categories) bs[c.categoryName] = c.score;
      }
      const g = k => bs[k] || 0;
      const blinkLeft = g('eyeBlinkLeft'), blinkRight = g('eyeBlinkRight');
      const blink = Math.max(blinkLeft, blinkRight);
      this.updateEyes(blinkLeft, blinkRight, tsMs);
      // The mouth and automatic expressions can spike during a blink.
      if (blink >= (this.blinkGuard ? .17 : .27)) {
        if (!this.blinkGuard) {
          this.smileHold = this.smileRelease = this.surpriseHold = this.surpriseRelease = 0;
          this.mouthCandidateMs = 0;
        }
        this.blinkGuard = true;
        this.eyesOpenSince = null;
      } else if (this.blinkGuard) {
        this.eyesOpenSince ??= tsMs;
        if (tsMs - this.eyesOpenSince >= 90) this.blinkGuard = false;
      }
      const L = res.faceLandmarks[0];
      this.updateBody(L);
      this.lastMatrix = res.facialTransformationMatrixes?.[0]
        ? Array.from(res.facialTransformationMatrixes[0].data) : null;
      const P = i => L[i];
      const left = P(127), right = P(356), nose = P(1), chin = P(152);
      const mid = {x:(left.x+right.x)/2, y:(left.y+right.y)/2};
      const span = Math.hypot(right.x-left.x,right.y-left.y) || 1e-3;
      const ex = (right.x-left.x)/span, ey = (right.y-left.y)/span;
      const nx = nose.x-mid.x, ny = nose.y-mid.y, cx = chin.x-mid.x, cy = chin.y-mid.y;
      const yaw = (nx*ex+ny*ey)/span;
      const pitch = (-nx*ey+ny*ex)/((-cx*ey+cy*ex)||1e-3);
      const roll = Math.atan2(ey,ex)*180/Math.PI;
      const rotation = rotationFromMatrix(this.lastMatrix);
      const o = this.opts, n = this.neutral;
      n.roll ??= roll;
      if (rotation && !n.rotation) n.rotation = rotation;
      const delta = (a,b) => ((a-b+540)%360)-180;
      const ax = rotation ? -delta(rotation.yaw,n.rotation.yaw) : -(yaw-n.yaw)*13;
      const ay = rotation ? -delta(rotation.pitch,n.rotation.pitch) : -(pitch-n.pitch)*30;
      const az = rotation ? delta(rotation.roll,n.rotation.roll) : -(roll-n.roll);
      const pose = {
        AngleX: clamp(ax*o.gainX*(o.invX?-1:1),-5,5),
        AngleY: clamp(ay*o.gainY*(o.invY?-1:1),-10,5),
        AngleZ: clamp(az*o.gainZ*(o.invZ?-1:1),-8,5),
      };
      for (const [key,target] of Object.entries(pose)) {
        const previous = this.state[key] ?? target;
        this.state[key] = previous + (target-previous)*(1-o.smooth);
        this.m.setParam(key,this.state[key]);
      }
      if (this.blinkGuard) {
        this.lastSmileTime = tsMs;
        this.lastMouthTime = tsMs;
        return true;
      }
      const eyeDist = Math.hypot(P(263).x-P(33).x,P(263).y-P(33).y) || 1e-3;
      const lipWidth = Math.hypot(P(291).x-P(61).x,P(291).y-P(61).y) || 1e-3;
      const mouthWidth = lipWidth/eyeDist;
      const aspect = Math.hypot(P(14).x-P(13).x,P(14).y-P(13).y)/lipWidth;
      const jawScore = g('jawOpen');
      const stretchScore = (g('mouthStretchLeft')+g('mouthStretchRight'))/2;
      this.raw = {yaw,pitch,roll,rotation,mouthWidth,lipAspect:aspect,jawScore,stretchScore};
      n.jawScore ??= jawScore;
      n.stretchScore ??= stretchScore;
      n.lipAspect ??= aspect;
      n.mouthWidth ??= mouthWidth;
      const t = {};
      if (o.autoSmile || o.autoSurprise) {
        const dt = this.lastSmileTime != null && tsMs>this.lastSmileTime ? Math.min((tsMs-this.lastSmileTime)/1000,.1) : 1/30;
        this.lastSmileTime = tsMs;
        if (o.autoSurprise) {
          const wideScore = Math.min(g('eyeWideLeft'),g('eyeWideRight'));
          if (!this.autoSurprised) {
            this.surpriseHold = wideScore>.80 && blink<.25 ? this.surpriseHold+dt : 0;
            if (this.surpriseHold>=.45) { this.autoSurprised = true; this.surpriseRelease = 0; }
          } else {
            this.surpriseRelease = wideScore<.55 || blink>.5 ? this.surpriseRelease+dt : 0;
            if (this.surpriseRelease>=.35) { this.autoSurprised = false; this.surpriseHold = 0; }
          }
          this.m.setParam('Surprise',this.autoSurprised ? 1 : 0);
          if (this.autoSurprised) this.m.setParam('Smile',0);
        }
        if (o.autoSmile) {
        const score = Math.min(g('mouthSmileLeft'),g('mouthSmileRight'));
        if (this.m.params.Surprise>.5) {
          this.autoSmiling = false; this.smileHold = 0; this.smileRelease = 0;
        } else if (!this.autoSmiling) {
          this.smileHold = score>.80 ? this.smileHold+dt : 0;
          if (this.smileHold>=.45) { this.autoSmiling = true; this.smileRelease = 0; }
        } else {
          this.smileRelease = score<.55 ? this.smileRelease+dt : 0;
          if (this.smileRelease>=.35) { this.autoSmiling = false; this.smileHold = 0; }
        }
        this.m.setParam('Smile',this.autoSmiling ? 1 : 0);
        }
      }
      // Calibrate detector scores at rest, as in the reference viewers.
      // MediaPipe scores and lip landmarks jointly reject small false openings.
      const jaw = Math.max(0,jawScore-n.jawScore);
      const stretch = Math.max(0,stretchScore-n.stretchScore);
      const widthRatio = mouthWidth/(n.mouthWidth || mouthWidth || 1);
      const lipDelta = Math.max(0,aspect-(n.lipAspect || 0));
      if (this.mouthActive) {
        if (jaw<.04 && lipDelta<.025 && stretch<.09) this.mouthActive = false;
      } else if (jaw>.08 || lipDelta>.045 || (stretch>.13 && widthRatio>1.05)) {
        this.mouthActive = true;
      }
      const wide = stretch>Math.max(.12,jaw*.85) || widthRatio>1.13;
      const desired = jaw>.50 || aspect>.36 ? 0
        : wide && aspect<.22 && jaw<.38 ? 1
        : stretch>.09 && (jaw>.10 || lipDelta>.06) ? 2 : 0;
      const mouthDt = clamp(tsMs-(this.lastMouthTime ?? tsMs-33),0,80);
      this.lastMouthTime = tsMs;
      if (desired!==this.mouthCandidate) {
        this.mouthCandidate = desired;
        this.mouthCandidateMs = 0;
      } else {
        this.mouthCandidateMs += mouthDt;
      }
      if (!this.mouthActive || this.mouthCandidateMs>=50) this.mouthForm = desired;
      this.m.setParam('MouthForm',this.mouthForm);
      const baseOpen = clamp((jaw-.04)/.40,0,1);
      const lipOpen = clamp((lipDelta-.025)/.22,0,1);
      const stretchOpen = this.mouthForm ? clamp((stretch-.09)/.42,0,1) : 0;
      t.MouthOpen = this.mouthActive ? Math.max(baseOpen,lipOpen,stretchOpen) : 0;
      t.EyeBallX = clamp(((g('eyeLookOutRight') + g('eyeLookInLeft')) - (g('eyeLookOutLeft') + g('eyeLookInRight'))) / 1.2, -1, 1);
      t.EyeBallY = clamp(((g('eyeLookUpLeft') + g('eyeLookUpRight')) - (g('eyeLookDownLeft') + g('eyeLookDownRight'))) / 1.2, -1, 1);
      const k = 1 - o.smooth;
      for (const key in t) {
        const prev = this.state[key] != null ? this.state[key] : (key === 'MouthOpen' ? 0 : t[key]);
        const kk = key === 'MouthOpen' ? 1-Math.exp(-mouthDt/(t[key]>prev?32:48)) : k;
        this.state[key] = prev + (t[key] - prev) * kk;
        if (key === 'MouthOpen') {
          if (t[key] === 0 && this.state[key] < 0.005) this.state[key] = 0;
          if (t[key] === 1 && this.state[key] > 0.995) this.state[key] = 1;
        }
        this.m.setParam(key, this.state[key]);
      }
      return true;
    }
  }
  global.L2DTracker = Tracker;
})(window);
