'use strict';
import * as THREE from 'three';

// ===== Constants =====
export const WHITE_W = 22.5;
export const WHITE_GAP = 1.08;
export const WHITE_PITCH = WHITE_W + WHITE_GAP;
export const BLACK_W = 10.0;
export const BLACK_LEN = 95;
export const KEY_BACK = -135;
export const KEY_FRONT = 15;
const W = 1240;
const M = 16;
const X_LEFT = 625;
const X_RIGHT = -625;
const S = (W - 2 * M) / (X_LEFT - X_RIGHT);
const Y_TOP = -150;
const Y_BOTTOM_HAND = 235;
const Y_BOTTOM_BODY = 640;
const Z_BOTTOM = -80;
const Z_TOP_HAND = 190;
const Z_TOP_BODY = 640;

export const MARKERS = ['Wrist', 'TC', 'TM', 'TD', 'TF', 'IM', 'IP', 'ID', 'IF', 'MM', 'MP', 'MD', 'MF',
  'RM', 'RP', 'RD', 'RF', 'LM', 'LP', 'LD', 'LF'];
export const SEGS = [[0, 1], [0, 5], [0, 9], [0, 13], [0, 17],
  [1, 2], [2, 3], [3, 4], [5, 6], [6, 7], [7, 8],
  [9, 10], [10, 11], [11, 12], [13, 14], [14, 15], [15, 16],
  [17, 18], [18, 19], [19, 20]];
export const TIPS = new Set([4, 8, 12, 16, 20]);
export const BODY_MARKERS = ['RFHD', 'LFHD', 'RBHD', 'LBHD', 'C7', 'T10', 'CLAV', 'STRN',
  'RSHO', 'RELB', 'RWRA', 'RWRB', 'RFIN',
  'LSHO', 'LELB', 'LWRA', 'LWRB', 'LFIN'];
export const BODY_SEGS = [[0, 1], [0, 2], [1, 3], [2, 3], [2, 4],
  [4, 6], [6, 7], [7, 5], [5, 4], [4, 8], [4, 13],
  [8, 9], [9, 10], [10, 11], [11, 12], [10, 12],
  [13, 14], [14, 15], [15, 16], [16, 17], [15, 17]];
export const PNO_MARKERS = ['Rightant', 'Rightpost', 'Leftant', 'Leftpost'];
export const COLORS = { pL: '#1f77b4', pR: '#ff7f0e', pBody: '#7b3294',
  gL: '#2ca02c', gR: '#d62728', gBody: '#a6761d' };
export const BLACK = new Set([1, 3, 6, 8, 10]);

// ===== State =====
let pred = null;
let gt = null;
let mosa = null;
let errors = null;
let meanError = NaN;
let bodyErrors = null;
let bodyMeanError = NaN;
let fps = 120;
let total = 0;
let frame = 0;
let playing = false;
let audioNotes: any[] = [];
let audioCtx = null;
let scheduledNodes = [];
let loopScheduledUntil = 0;
let audioStartTime = null;
let audioOffset = 0;
let realOffset = 0;
let playSpeed = 1;
let speedOriginReal = 0;
let speedOriginMotion = 0;
let loopPlay = false;
let showGt = true;
let showPred = true;
let audioOn = true;

let canvasA = null;
let viewA = 'iso';
let zoomA = 1;
let panA = { x: 0, y: 0 };

let renderer = null;
let scene = null;
let camera = null;
let root = null;
let keyEntries = [];
let predSkels = [];
let gtSkels = [];
let mosaSkel = null;
let curW = 620;
let curH = 320;

let onState = null;
let rafId = null;

function notify() {
  if (onState) onState({ frame, total, playing, status: '' });
}

// ===== Helpers =====
function whiteKeyIndex(midi) {
  let idx = 0;
  for (let m = 21; m < midi; m++) {
    const pc = m % 12;
    if ([0, 2, 4, 5, 7, 9, 11].includes(pc)) idx++;
  }
  return idx;
}
function isWhite(midi) { return [0, 2, 4, 5, 7, 9, 11].includes(midi % 12); }
export function keyx(midi) {
  if (isWhite(midi)) {
    return 592.80 - whiteKeyIndex(midi) * WHITE_PITCH;
  }
  const lowerWhite = midi - 1;
  const wi = whiteKeyIndex(lowerWhite);
  const lowerCenter = 592.80 - wi * WHITE_PITCH;
  const shift = ([1, 3].includes(midi % 12)) ? 1.0 : 2.0;
  return lowerCenter - WHITE_PITCH / 2 + shift;
}

function sx(x) { return M + (X_LEFT - x) * S; }
function ty(y) { return M + (y - Y_TOP) * S; }
function sy(z) { return M + (Z_TOP_HAND - z) * S; }

// ===== CSV parsing =====
function num(f, k) {
  if (k < 0 || k >= f.length) return NaN;
  const s = f[k].trim();
  return s === '' ? NaN : Number(s);
}
function strictNum(f, k, li, header) {
  if (k < 0 || k >= f.length) throw new Error('行 ' + (li + 1) + ': 列が足りません');
  const s = f[k].trim();
  if (s === '') return NaN;
  const v = Number(s);
  if (!Number.isFinite(v)) throw new Error('行 ' + (li + 1) + ': 数値ではない値があります（' + header[k] + ' = "' + s + '"）');
  return v;
}
function csvLines(text) {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/);
  let hi = 0;
  while (hi < lines.length && !lines[hi].trim()) hi++;
  if (hi >= lines.length) throw new Error('ファイルが空です');
  return { lines, hi };
}
export function parseMotionCsv(text, wantBody) {
  const { lines, hi } = csvLines(text);
  const header = lines[hi].split(',').map(s => s.trim());
  const col = new Map<string, number>(header.map((n, k) => [n, k]));
  const cols = [];
  let present = 0;
  for (const h of ['L', 'R']) for (const m of MARKERS) for (const a of ['x', 'y', 'z']) {
    const k = col.get(h + m + '_' + a);
    cols.push(k === undefined ? -1 : k);
    if (k !== undefined) present++;
  }
  if (present < 126) throw new Error('手の列が足りません（' + present + ' / 126 列。LWrist_x などの列が必要です）');
  const bodyIdx = [];
  for (const m of BODY_MARKERS) for (const a of ['x', 'y', 'z']) {
    const k = col.get(m + '_' + a);
    bodyIdx.push(k === undefined ? -1 : k);
  }
  const bodyPresent = bodyIdx.filter(k => k >= 0).length;
  if (wantBody && bodyPresent > 0 && bodyPresent < bodyIdx.length) {
    throw new Error('上半身の列が足りません（' + bodyPresent + ' / ' + bodyIdx.length + '）');
  }
  const wantB = Boolean(wantBody) && bodyPresent === bodyIdx.length;
  const ti = col.has('time_s') ? col.get('time_s') : -1;
  const rows = [], body = wantB ? [] : null, times = [];
  for (let li = hi + 1; li < lines.length; li++) {
    const line = lines[li];
    if (!line || !line.trim()) continue;
    const f = line.split(',');
    const r = new Float32Array(126);
    for (let j = 0; j < 126; j++) r[j] = strictNum(f, cols[j], li, header);
    rows.push(r);
    if (wantB) {
      const b = new Float32Array(54);
      for (let j = 0; j < 54; j++) b[j] = strictNum(f, bodyIdx[j], li, header);
      body.push(b);
    }
    if (ti >= 0) times.push(num(f, ti));
  }
  if (!rows.length) throw new Error('フレームがありません');
  return { rows, body, times: ti >= 0 ? times : null };
}

export function parseMosaCsv(text) {
  // (same as original) - abbreviated import
  const { lines, hi } = csvLines(text);
  const header = lines[hi].split(',').map(s => s.trim().toLowerCase());
  const col = new Map<string, number>(header.map((n, k) => [n, k]));
  const find = name => {
    const k = col.get(name.toLowerCase());
    if (k === undefined) throw new Error('MOSA の列がありません: ' + name);
    return k;
  };
  const idx = [], pIdx = [];
  for (const m of BODY_MARKERS) for (const a of ['X', 'Y', 'Z']) idx.push(find(m + '_' + a));
  for (const m of PNO_MARKERS) for (const a of ['X', 'Y', 'Z']) pIdx.push(find(m + '_' + a));
  const raw = [];
  for (let li = hi + 1; li < lines.length; li++) {
    const line = lines[li];
    if (!line || !line.trim()) continue;
    const f = line.split(',');
    const b = new Float32Array(54), p = new Float32Array(12);
    for (let j = 0; j < 54; j++) b[j] = strictNum(f, idx[j], li, header);
    for (let j = 0; j < 12; j++) p[j] = strictNum(f, pIdx[j], li, header);
    raw.push({ b, p });
  }
  if (!raw.length) throw new Error('フレームがありません');
  const v3 = (a, o) => [a[o], a[o + 1], a[o + 2]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
  let toBody = 0, bodyCnt = 0, toRight = 0, rightCnt = 0;
  for (const fr of raw) {
    const p = fr.p, b = fr.b;
    const c = mid(mid(v3(p, 0), v3(p, 3)), mid(v3(p, 6), v3(p, 9)));
    if (!c.every(Number.isFinite)) continue;
    const d = sub(mid(v3(p, 0), v3(p, 6)), mid(v3(p, 3), v3(p, 9)));
    const u = sub(v3(p, 0), v3(p, 6));
    for (let m = 0; m < 18; m++) {
      const pt = sub(v3(b, m * 3), c);
      if (!pt.every(Number.isFinite)) continue;
      toBody += dot(pt, d);
      bodyCnt++;
    }
    const sh = sub(v3(b, 8 * 3), v3(b, 13 * 3));
    if (sh.every(Number.isFinite)) {
      toRight += dot(sh, u);
      rightCnt++;
    }
  }
  const flipD = bodyCnt > 0 && toBody > 0;
  const flipU = rightCnt > 0 && toRight < 0;
  const out = [];
  for (const fr of raw) {
    const p = fr.p, b = fr.b;
    const r = new Float32Array(54).fill(NaN);
    const c = mid(mid(v3(p, 0), v3(p, 3)), mid(v3(p, 6), v3(p, 9)));
    if (!c.every(Number.isFinite)) { out.push(r); continue; }
    let u = sub(v3(p, 0), v3(p, 6));
    let d = sub(mid(v3(p, 0), v3(p, 6)), mid(v3(p, 3), v3(p, 9)));
    if (flipU) u = [-u[0], -u[1], -u[2]];
    if (flipD) d = [-d[0], -d[1], -d[2]];
    const ul = Math.hypot(u[0], u[1], u[2]);
    if (!(ul > 1e-9)) { out.push(r); continue; }
    u = [u[0] / ul, u[1] / ul, u[2] / ul];
    const du = dot(d, u);
    d = [d[0] - du * u[0], d[1] - du * u[1], d[2] - du * u[2]];
    const dl = Math.hypot(d[0], d[1], d[2]);
    if (!(dl > 1e-9)) { out.push(r); continue; }
    d = [d[0] / dl, d[1] / dl, d[2] / dl];
    const n = [u[1] * d[2] - u[2] * d[1], u[2] * d[0] - u[0] * d[2], u[0] * d[1] - u[1] * d[0]];
    for (let m = 0; m < 18; m++) {
      const pt = sub(v3(b, m * 3), c);
      if (!pt.every(Number.isFinite)) continue;
      r[m * 3] = -dot(pt, u);
      r[m * 3 + 1] = -dot(pt, d);
      r[m * 3 + 2] = dot(pt, n);
    }
    out.push(r);
  }
  return out;
}

// ===== Errors =====
function markerErrors(predRows, gtRows) {
  const n = Math.min(predRows.length, gtRows.length);
  const errs = new Float32Array(n);
  const m = predRows[0].length / 3;
  let sumAll = 0, cntAll = 0;
  for (let i = 0; i < n; i++) {
    const p = predRows[i], g = gtRows[i];
    let sum = 0, c = 0;
    for (let j = 0; j < m * 3; j += 3) {
      const gx = g[j], gy = g[j + 1], gz = g[j + 2];
      const px = p[j], py = p[j + 1], pz = p[j + 2];
      if (!Number.isFinite(gx + gy + gz) || !Number.isFinite(px + py + pz)) continue;
      const dx = px - gx, dy = py - gy, dz = pz - gz;
      sum += Math.sqrt(dx * dx + dy * dy + dz * dz);
      c++;
    }
    if (c) { errs[i] = sum / c; sumAll += sum; cntAll += c; }
    else errs[i] = NaN;
  }
  return { errs, mean: cntAll ? sumAll / cntAll : NaN };
}
function predTimeAtFrame(f) {
  if (pred && pred.times && f < pred.times.length && Number.isFinite(pred.times[f])) return pred.times[f];
  return f / fps;
}
function timeOrigin(times) {
  return times && times.length && Number.isFinite(times[0]) ? times[0] : 0;
}
function gtRowAtFrame(f) {
  if (!gt) return null;
  if (!gt.times || gt.times.length < 2) return f < gt.rows.length ? gt.rows[f] : null;
  const ts = gt.times;
  const target = predTimeAtFrame(f) - timeOrigin(pred && pred.times);
  const base = timeOrigin(ts);
  const lastRel = ts[ts.length - 1] - base;
  if (target <= 0) return gt.rows[0];
  if (target >= lastRel) return gt.rows[ts.length - 1];
  let lo = 0, hi = ts.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] - base <= target) lo = mid; else hi = mid;
  }
  return (target - (ts[lo] - base) <= (ts[hi] - base) - target) ? gt.rows[lo] : gt.rows[hi];
}
function computeErrors() {
  errors = null; meanError = NaN; bodyErrors = null; bodyMeanError = NaN;
  if (pred && gt) {
    let gtRows = gt.rows;
    if (gt.times && gt.times.length >= 2) {
      gtRows = pred.rows.map((_, i) => {
        const r = gtRowAtFrame(i);
        return r || new Float32Array(126).fill(NaN);
      });
    }
    const r = markerErrors(pred.rows, gtRows); errors = r.errs; meanError = r.mean;
  }
  if (pred && pred.body && mosa) { const r = markerErrors(pred.body, mosa); bodyErrors = r.errs; bodyMeanError = r.mean; }
}

// ===== Three.js 3D rendering =====
// Three.js uses Y-up. Map world (x, y(depth), z(height)) to Three (x, z, y).
const C3 = new THREE.Vector3(0, 80, -60);
const VIEW_DIRS = {
  iso: new THREE.Vector3(1, 1, 1).normalize(),
  bottom: new THREE.Vector3(0, -1, 0),
  front: new THREE.Vector3(0, 0, 1),
  back: new THREE.Vector3(0, 0, -1),
  right: new THREE.Vector3(1, 0, 0),
  left: new THREE.Vector3(-1, 0, 0)
};

function updateCamera(view) {
  if (!camera) return;
  const dist = 2000;
  const dir = view === 'top' ? new THREE.Vector3(0, 1, 0) : (VIEW_DIRS[view] || VIEW_DIRS.iso);
  const up = view === 'top' ? new THREE.Vector3(0, 0, -1)
    : view === 'bottom' ? new THREE.Vector3(0, 0, 1)
    : new THREE.Vector3(0, 1, 0);
  camera.position.copy(C3).addScaledVector(dir, dist);
  camera.up.copy(up);
  camera.lookAt(C3);
  camera.zoom = zoomA;
  if (panA.x || panA.y) camera.setViewOffset(curW, curH, -panA.x, -panA.y, curW, curH);
  else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  if (root) root.scale.x = view === 'top' ? -1 : 1;
}

function buildKeyboard() {
  const group = new THREE.Group();
  for (let p = 21; p <= 108; p++) {
    const isBlack = BLACK.has(p % 12);
    const w = isBlack ? BLACK_W : WHITE_W;
    const xc = keyx(p);
    const yBack = KEY_BACK;
    const yFront = isBlack ? KEY_BACK + BLACK_LEN : KEY_FRONT;
    const depth = yFront - yBack;
    const geo = new THREE.PlaneGeometry(w, depth);
    const mat = new THREE.MeshBasicMaterial({ color: isBlack ? 0x262a30 : 0xffffff, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(xc, isBlack ? 0.4 : 0, (yBack + yFront) / 2);
    group.add(mesh);
    keyEntries.push({ mat, midi: p, isBlack });
  }
  root.add(group);
}

function makeSkeleton(segs, color, dashed, markerCount) {
  const linePos = new Float32Array(segs.length * 6);
  const lineGeo = new THREE.BufferGeometry();
  lineGeo.setAttribute('position', new THREE.BufferAttribute(linePos, 3));
  const lineMat = dashed
    ? new THREE.LineDashedMaterial({ color, dashSize: 8, gapSize: 5 })
    : new THREE.LineBasicMaterial({ color });
  const lines = new THREE.LineSegments(lineGeo, lineMat);
  const ptPos = new Float32Array(markerCount * 3);
  const ptGeo = new THREE.BufferGeometry();
  ptGeo.setAttribute('position', new THREE.BufferAttribute(ptPos, 3));
  const ptMat = new THREE.PointsMaterial({ color, size: 10, sizeAttenuation: true });
  const points = new THREE.Points(ptGeo, ptMat);
  const group = new THREE.Group();
  group.add(lines);
  group.add(points);
  root.add(group);
  return {
    group, lines, points,
    update(row, start) {
      const P = new Array(markerCount);
      for (let m = 0; m < markerCount; m++) {
        const o = start + m * 3;
        const x = row ? row[o] : NaN;
        const y = row ? row[o + 1] : NaN;
        const z = row ? row[o + 2] : NaN;
        P[m] = Number.isFinite(x + y + z) ? [x, z, y] : null;
      }
      for (let m = 0; m < markerCount; m++) {
        const q = P[m];
        if (q) { ptPos[m * 3] = q[0]; ptPos[m * 3 + 1] = q[1]; ptPos[m * 3 + 2] = q[2]; }
        else { ptPos[m * 3] = 0; ptPos[m * 3 + 1] = -100000; ptPos[m * 3 + 2] = 0; }
      }
      ptGeo.attributes.position.needsUpdate = true;
      for (let i = 0; i < segs.length; i++) {
        const a = P[segs[i][0]], b = P[segs[i][1]];
        const k = i * 6;
        if (a && b) {
          linePos[k] = a[0]; linePos[k + 1] = a[1]; linePos[k + 2] = a[2];
          linePos[k + 3] = b[0]; linePos[k + 4] = b[1]; linePos[k + 5] = b[2];
        } else {
          linePos[k] = 0; linePos[k + 1] = -100000; linePos[k + 2] = 0;
          linePos[k + 3] = 0; linePos[k + 4] = -100000; linePos[k + 5] = 0;
        }
      }
      lineGeo.attributes.position.needsUpdate = true;
      if (dashed) lines.computeLineDistances();
      lineGeo.computeBoundingSphere();
    }
  };
}

function buildSkeletons() {
  predSkels = [
    makeSkeleton(SEGS, COLORS.pL, false, 21),
    makeSkeleton(SEGS, COLORS.pR, false, 21),
    makeSkeleton(BODY_SEGS, COLORS.pBody, false, 18)
  ];
  gtSkels = [
    makeSkeleton(SEGS, COLORS.gL, true, 21),
    makeSkeleton(SEGS, COLORS.gR, true, 21)
  ];
  mosaSkel = makeSkeleton(BODY_SEGS, COLORS.gBody, true, 18);
}

function updateKeyboardHighlight() {
  const t = currentTime();
  const active = new Set<number>();
  if (audioNotes && audioNotes.length) {
    for (const n of audioNotes) {
      if (n.start <= t && t < n.end) active.add(n.pitch);
    }
  }
  for (const k of keyEntries) {
    const on = active.has(k.midi);
    k.mat.color.setHex(on ? (k.isBlack ? 0xff8c00 : 0xffc400) : (k.isBlack ? 0x262a30 : 0xffffff));
  }
}

function initThree(canvas) {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(35, 620 / 320, 1, 10000);
  root = new THREE.Group();
  scene.add(root);
  curW = Math.max(1, canvas.clientWidth || 620);
  curH = Math.max(1, Math.round(curW * 320 / 620));
  renderer.setSize(curW, curH, false);
  camera.aspect = curW / curH;
  camera.updateProjectionMatrix();
  buildKeyboard();
  buildSkeletons();
  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver(() => {
      if (!canvasA || !renderer || !camera) return;
      const w = Math.max(1, canvasA.clientWidth || 620);
      const h = Math.max(1, Math.round(w * 320 / 620));
      curW = w; curH = h;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      draw();
    });
    ro.observe(canvas);
  }
}

export function draw() {
  if (!renderer || !scene || !camera || !root) return;
  updateCamera(viewA);
  updateKeyboardHighlight();
  const hasPred = !!(pred && showPred);
  const pr = hasPred && frame < pred.rows.length ? pred.rows[frame] : null;
  predSkels[0].group.visible = hasPred;
  predSkels[1].group.visible = hasPred;
  predSkels[0].update(pr, 0);
  predSkels[1].update(pr, 63);
  const hasPredBody = !!(hasPred && pred.body && frame < pred.body.length);
  predSkels[2].group.visible = hasPredBody;
  predSkels[2].update(hasPredBody ? pred.body[frame] : null, 0);
  const hasGt = !!(gt && showGt);
  const gr = hasGt ? gtRowAtFrame(frame) : null;
  gtSkels[0].group.visible = hasGt;
  gtSkels[1].group.visible = hasGt;
  gtSkels[0].update(gr, 0);
  gtSkels[1].update(gr, 63);
  const showMosa = !!(mosa && showGt && frame < mosa.length);
  mosaSkel.group.visible = showMosa;
  mosaSkel.update(showMosa ? mosa[frame] : null, 0);
  renderer.render(scene, camera);
}

// ===== Time / playback =====
export function playerTime() {
  if (!playing || audioStartTime == null) return realOffset;
  return realOffset + (audioCtx ? (audioCtx.currentTime - audioStartTime) : 0);
}
export function currentTime() {
  let t = playing ? speedOriginMotion + (playerTime() - speedOriginReal) * playSpeed : audioOffset;
  if (loopPlay) {
    const loopDur = (total > 0 && fps > 0) ? (total / fps) : 0;
    if (loopDur > 0) t = ((t % loopDur) + loopDur) % loopDur;
  }
  return t;
}

function stopMidi() {
  for (const it of scheduledNodes) { try { it.osc.stop(0); } catch (e) { } try { it.osc.disconnect(); } catch (e) { } }
  scheduledNodes = [];
}
function scheduleNote(n, schedStart, schedEnd) {
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = 'triangle';
  osc.frequency.value = 440 * Math.pow(2, (n.pitch - 69) / 12);
  gain.gain.setValueAtTime(0.0001, schedStart);
  gain.gain.linearRampToValueAtTime(Math.min(0.25, n.vel / 127 * 0.25), schedStart + 0.01);
  gain.gain.exponentialRampToValueAtTime(0.0001, schedEnd);
  osc.connect(gain).connect(audioCtx.destination);
  osc.start(schedStart);
  osc.stop(schedEnd + 0.05);
  scheduledNodes.push({ osc, end: schedEnd + 0.05 });
}
function scheduleLoopPass(startCtxTime, loopDur) {
  if (!audioCtx || !audioOn || !audioNotes.length) return;
  const ctxNow = audioCtx.currentTime;
  scheduledNodes = scheduledNodes.filter((it) => it.end > ctxNow);
  for (const n of audioNotes) {
    if (n.start >= loopDur) continue;
    const end = Math.min(n.end, loopDur);
    const schedStart = startCtxTime + n.start / playSpeed;
    const schedEnd = startCtxTime + end / playSpeed;
    if (schedEnd <= schedStart) continue;
    scheduleNote(n, schedStart, schedEnd);
  }
}

export function playMidiFrom(offsetSec) {
  stopMidi();
  if (!audioCtx) audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
  const now = audioCtx.currentTime;
  audioStartTime = now;
  audioOffset = offsetSec;
  speedOriginReal = realOffset;
  speedOriginMotion = offsetSec;
  const loopDur = (total > 0 && fps > 0) ? (total / fps) : 0;
  loopScheduledUntil = (loopPlay && loopDur > 0) ? loopDur : 0;
  if (!audioNotes.length || !audioOn) return;
  for (const n of audioNotes) {
    let absStart = n.start;
    let absEnd = n.end;
    if (loopPlay && loopDur > 0) {
      if (absStart >= loopDur) continue;
      if (absEnd > loopDur) absEnd = loopDur;
    }
    if (absEnd <= offsetSec) continue;
    let schedStart = now + (absStart - offsetSec) / playSpeed;
    let schedEnd = now + (absEnd - offsetSec) / playSpeed;
    if (schedStart < now) schedStart = now;
    if (schedEnd <= schedStart) continue;
    scheduleNote(n, schedStart, schedEnd);
  }
}

export function parseMidi(buf) {
  const u = new Uint8Array(buf);
  let pos = 0;
  function readStr(n) { const s = String.fromCharCode.apply(null, u.slice(pos, pos + n)); pos += n; return s; }
  function readU16() { const v = (u[pos] << 8) | u[pos + 1]; pos += 2; return v; }
  function readU32() { const v = (u[pos] << 24) | (u[pos + 1] << 16) | (u[pos + 2] << 8) | u[pos + 3]; pos += 4; return v >>> 0; }
  function readVar() { let v = 0; while (true) { const b = u[pos++]; v = (v << 7) | (b & 0x7f); if (!(b & 0x80)) break; } return v; }
  if (readStr(4) !== 'MThd') throw new Error('not midi');
  const hlen = readU32();
  readU16(); readU16(); const division = readU16();
  pos += hlen - 6;
  const tracks = [];
  while (pos < u.length) {
    if (readStr(4) !== 'MTrk') break;
    const tlen = readU32();
    const end = pos + tlen;
    const events = [];
    let absTick = 0;
    let running = 0;
    while (pos < end) {
      const delta = readVar();
      absTick += delta;
      let status = u[pos];
      if (status < 0x80) {
        status = running;
      } else {
        pos++;
        if (status >= 0xf0) {
          if (status === 0xff) {
            const metaType = u[pos++];
            const len = readVar();
            const data = u.slice(pos, pos + len);
            pos += len;
            events.push({ tick: absTick, type: 'meta', metaType, data });
          } else if (status === 0xf0 || status === 0xf7) {
            const len = readVar();
            pos += len;
            events.push({ tick: absTick, type: 'sysex' });
          }
          continue;
        }
        running = status;
      }
      const type = status & 0xf0;
      const channel = status & 0x0f;
      if (type === 0x80 || type === 0x90 || type === 0xa0 || type === 0xb0 || type === 0xe0) {
        const d1 = u[pos++];
        const d2 = u[pos++];
        events.push({ tick: absTick, type: 'channel', typeCode: type, channel, d1, d2 });
      } else if (type === 0xc0 || type === 0xd0) {
        const d1 = u[pos++];
        events.push({ tick: absTick, type: 'channel', typeCode: type, channel, d1, d2: 0 });
      }
    }
    pos = end;
    tracks.push({ events });
  }
  const tempoChanges = [{ tick: 0, usPerQuarter: 500000 }];
  for (const tr of tracks) {
    for (const ev of tr.events) {
      if (ev.type === 'meta' && ev.metaType === 0x51) {
        const us = (ev.data[0] << 16) | (ev.data[1] << 8) | ev.data[2];
        tempoChanges.push({ tick: ev.tick, usPerQuarter: us });
      }
    }
  }
  tempoChanges.sort((a, b) => a.tick - b.tick);
  const tc = [];
  for (const c of tempoChanges) {
    if (tc.length && tc[tc.length - 1].tick === c.tick) tc[tc.length - 1] = c;
    else tc.push(c);
  }
  function tickToSeconds(tick) {
    let sec = 0, prevTick = 0, uspq = tc[0].usPerQuarter;
    for (let i = 1; i < tc.length; i++) {
      if (tick <= tc[i].tick) break;
      const segTicks = tc[i].tick - prevTick;
      sec += segTicks * (uspq / 1e6) / division;
      prevTick = tc[i].tick;
      uspq = tc[i].usPerQuarter;
    }
    const segTicks = tick - prevTick;
    sec += segTicks * (uspq / 1e6) / division;
    return sec;
  }
  const pending = new Map();
  const notes = [];
  for (const tr of tracks) {
    for (const ev of tr.events) {
      if (ev.type !== 'channel') continue;
      if (ev.typeCode === 0x90 && ev.d2 > 0) {
        pending.set(ev.channel + '-' + ev.d1, { tick: ev.tick, vel: ev.d2 });
      } else if (ev.typeCode === 0x80 || (ev.typeCode === 0x90 && ev.d2 === 0)) {
        const key = ev.channel + '-' + ev.d1;
        const p = pending.get(key);
        if (p) {
          const start = tickToSeconds(p.tick);
          const end = tickToSeconds(ev.tick);
          notes.push({ start, end: Math.max(end, start + 0.05), pitch: ev.d1, vel: p.vel });
          pending.delete(key);
        }
      }
    }
  }
  notes.sort((a, b) => a.start - b.start);
  return notes;
}

// ===== Public API =====
export function init(canvasAEl, _canvasBEl, stateCb) {
  canvasA = canvasAEl;
  onState = stateCb;
  if (canvasA) initThree(canvasA);
  draw();
}

export function setViewA(v) { viewA = v; draw(); }
export function setViewB(_v) { }
export function setZoom(_view, z) { zoomA = Math.max(0.1, Math.min(20, z)); draw(); }
export function setPan(_view, x, y) { panA.x = x; panA.y = y; draw(); }
export function getPan(_view) { return { x: panA.x, y: panA.y }; }
export function resetPan(_view) { panA.x = 0; panA.y = 0; draw(); }
export function getZoom(_view) { return zoomA; }
function stopPlayback() {
  if (!playing) return;
  audioOffset = currentTime();
  realOffset = playerTime();
  audioStartTime = null;
  stopMidi();
  playing = false;
}
function restartAudioAt(curMotion) {
  audioOffset = curMotion;
  stopMidi();
  playMidiFrom(curMotion);
  speedOriginReal = playerTime();
  speedOriginMotion = curMotion;
}
export function setLoop(v) {
  if (loopPlay === v) return;
  const curMotion = currentTime();
  loopPlay = v;
  if (playing) restartAudioAt(curMotion);
  else audioOffset = curMotion;
}
export function setAudioOn(v) {
  if (audioOn === v) return;
  audioOn = v;
  if (playing) restartAudioAt(currentTime());
}
export function setSpeed(v) {
  const curMotion = currentTime();
  playSpeed = v;
  if (playing) restartAudioAt(curMotion);
  else {
    speedOriginReal = playerTime();
    speedOriginMotion = curMotion;
  }
  draw();
}
export function setShowGt(v) { showGt = v; draw(); }
export function setShowPred(v) { showPred = v; draw(); }

export function getFrame() { return frame; }
export function getTotal() { return total; }
export function getFps() { return fps; }
export function getDuration() { return (total > 0 && fps > 0) ? (total / fps) : 0; }
export function isPlaying() { return playing; }

export function setFrame(k) {
  if (!total) { frame = 0; draw(); notify(); return; }
  frame = ((k % total) + total) % total;
  draw();
  notify();
}

export function togglePlay() {
  if (playing) {
    stopPlayback();
  } else {
    audioOffset = currentTime();
    if (!audioCtx) audioCtx = new (window.AudioContext || (window as any).webkitAudioContext)();
    playMidiFrom(audioOffset);
    speedOriginReal = playerTime();
    speedOriginMotion = audioOffset;
    playing = true;
    if (!rafId) rafId = requestAnimationFrame(tick);
  }
  notify();
  draw();
}

function tick() {
  rafId = null;
  if (!playing) return;
  try {
    let t = speedOriginMotion + (playerTime() - speedOriginReal) * playSpeed;
    const loopDur = (total > 0 && fps > 0) ? (total / fps) : 0;
    if (loopPlay && loopDur > 0) {
      if (audioCtx && audioOn && audioNotes.length && loopScheduledUntil > 0) {
        if (t >= loopScheduledUntil) {
          const wrapped = ((t % loopDur) + loopDur) % loopDur;
          restartAudioAt(wrapped);
          t = wrapped;
        } else {
          const leadReal = Math.min(1, (loopDur / playSpeed) * 0.5);
          const remainReal = (loopScheduledUntil - t) / playSpeed;
          if (remainReal <= leadReal) {
            scheduleLoopPass(audioCtx.currentTime + remainReal, loopDur);
            loopScheduledUntil += loopDur;
          }
        }
      }
      t = ((t % loopDur) + loopDur) % loopDur;
    } else if (loopDur > 0 && t >= loopDur) {
      audioOffset = 0; audioStartTime = null; realOffset = 0; speedOriginReal = 0; speedOriginMotion = 0;
      stopMidi(); playing = false;
      notify(); draw();
      return;
    }
    const newFrame = (total > 0) ? Math.min(total - 1, Math.max(0, Math.round(t * fps))) : 0;
    if (newFrame !== frame) {
      frame = newFrame;
      notify();
    }
    draw();
    rafId = requestAnimationFrame(tick);
  } catch (e) {
    console.error('tick error', e);
    playing = false;
    notify();
  }
}

function applyPredData(data) {
  stopPlayback();
  pred = data;
  fps = 120;
  if (data.times && data.times.length >= 2) {
    const k = Math.min(data.times.length - 1, 600);
    const dt = (data.times[k] - data.times[0]) / k;
    if (dt > 0) fps = 1 / dt;
  }
  frame = 0;
  audioOffset = 0;
  realOffset = 0;
  audioStartTime = null;
  speedOriginReal = 0;
  speedOriginMotion = 0;
  refreshTotal();
  computeErrors();
  draw();
  notify();
}

export async function runPrediction(file) {
  if (!file) return;
  const res = await fetch('/run', { method: 'POST', headers: { 'X-Filename': file.name }, body: file });
  const json = await res.json();
  if (!res.ok) throw new Error(json.error || res.status);
  const r = await fetch(json.csv);
  const text = await r.text();
  applyPredData(parseMotionCsv(text, true));
  if (json.notes && json.notes.length) audioNotes = json.notes;
  return { frames: json.frames, notes: json.notes || [] };
}

export function loadPredCsvText(text) {
  applyPredData(parseMotionCsv(text, true));
}
export function loadGtCsvText(text) { gt = parseMotionCsv(text, false); refreshTotal(); computeErrors(); draw(); notify(); }
export function loadMosaCsvText(text) { mosa = parseMosaCsv(text); refreshTotal(); computeErrors(); draw(); notify(); }
function refreshTotal() {
  let gtFrames = gt ? gt.rows.length : 0;
  if (gt && gt.times && gt.times.length >= 2) {
    const base = timeOrigin(gt.times);
    const last = gt.times[gt.times.length - 1];
    if (Number.isFinite(base) && Number.isFinite(last)) gtFrames = Math.max(gtFrames, Math.ceil((last - base) * fps) + 1);
  }
  total = Math.max(pred ? pred.rows.length : 0, gtFrames, mosa ? mosa.length : 0);
  if (frame >= total) frame = 0;
}
export function setAudioNotes(n) { audioNotes = n || []; }

export function seek(v) {
  stopPlayback();
  setFrame(v);
  audioOffset = (pred && pred.times && frame < pred.times.length) ? pred.times[frame] : (frame / fps);
  speedOriginReal = realOffset;
  speedOriginMotion = audioOffset;
  notify();
}
export function seekEnd(v) {
  setFrame(v);
}
export function getErrorsInfo() {
  const parts = [];
  if (errors) {
    let e;
    if (frame < errors.length && Number.isFinite(errors[frame])) e = errors[frame].toFixed(1) + ' mm';
    else if (frame >= errors.length) e = '—（範囲外）';
    else e = '—（GT に値なし）';
    if (Number.isFinite(meanError)) e += '（平均 ' + meanError.toFixed(1) + ' mm）';
    parts.push('手 ' + e);
  }
  if (bodyErrors) {
    let e;
    if (frame < bodyErrors.length && Number.isFinite(bodyErrors[frame])) e = bodyErrors[frame].toFixed(1) + ' mm';
    else if (frame >= bodyErrors.length) e = '—（範囲外）';
    else e = '—（GT に値なし）';
    if (Number.isFinite(bodyMeanError)) e += '（平均 ' + bodyMeanError.toFixed(1) + ' mm）';
    parts.push('上半身 ' + e);
  }
  return parts.join('　｜　');
}

