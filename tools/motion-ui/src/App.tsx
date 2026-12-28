import React, { useState, useRef, useEffect } from 'react';
import { Provider, defaultTheme, Button, Checkbox, Slider, FileTrigger, Flex, View, Text, Heading, Picker, Item } from '@adobe/react-spectrum';
import * as V from './viewer';

function fmtTime(sec) {
  const t = Number.isFinite(sec) && sec > 0 ? sec : 0;
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  const ss = s.toFixed(1).padStart(4, '0');
  return m + ':' + ss;
}

export default function App() {
  const [status, setStatus] = useState('ファイルを選択してください');
  const [fileName, setFileName] = useState('選択されていません');
  const [playing, setPlaying] = useState(false);
  const [frame, setFrameState] = useState(0);
  const [total, setTotal] = useState(0);
  const [loop, setLoop] = useState(false);
  const [audioOn, setAudioOn] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [viewA, setViewAState] = useState('iso');
  const [zoomA, setZoomAState] = useState(1);
  const [panning, setPanning] = useState(false);
  const panStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0, view: 'A' });
  const [seeking, setSeeking] = useState(false);
  const [csvError, setCsvError] = useState('');
  const [errInfo, setErrInfo] = useState('');
  const [csvNames, setCsvNames] = useState({ pred: '', gt: '', mosa: '' });

  const canvasARef = useRef(null);
  const predCsvRef = useRef(null);
  const gtCsvRef = useRef(null);
  const mosaCsvRef = useRef(null);

  // init viewer once canvases mounted
  useEffect(() => {
    if (canvasARef.current) {
      V.init(canvasARef.current, null, (s) => {
        setFrameState(s.frame);
        setTotal(s.total);
        setPlaying(s.playing);
        setErrInfo(V.getErrorsInfo());
      });
      setErrInfo(V.getErrorsInfo());
    }
  }, []);

  // wheel zoom
  useEffect(() => {
    const cv = canvasARef.current;
    if (!cv) return;
    function onWheel(e) {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1;
      const factor = Math.exp(-e.deltaY * unit * 0.0012);
      V.setZoom('A', V.getZoom('A') * factor);
      setZoomAState(V.getZoom('A'));
    }
    cv.addEventListener('wheel', onWheel, { passive: false });
    return () => cv.removeEventListener('wheel', onWheel);
  }, []);

  // keep viewer state in sync
  useEffect(() => { V.setLoop(loop); }, [loop]);
  useEffect(() => { V.setAudioOn(audioOn); }, [audioOn]);

  async function runFile(file) {
    if (!file) return;
    setFileName(file.name);
    setStatus('実行中…');
    try {
      const res = await fetch('/run', { method: 'POST', headers: { 'X-Filename': file.name }, body: file });
      const json = await res.json();
      if (!res.ok) { setStatus('エラー: ' + (json.error || res.status)); return; }
      const r = await fetch(json.csv);
      const text = await r.text();
      V.loadPredCsvText(text);
      let audio = json.notes || [];
      const nm = (file.name || '').toLowerCase();
      if (nm.endsWith('.mid') || nm.endsWith('.midi')) {
        try {
          const buf = await file.arrayBuffer();
          audio = V.parseMidi(buf);
        } catch (e) { audio = []; }
      }
      V.setAudioNotes(audio);
      setStatus('完了: ' + json.frames + ' フレーム');
      // update frame/total from viewer
      setFrameState(V.getFrame());
      setTotal(V.getTotal());
    } catch (e) {
      setStatus('エラー: ' + (e && e.message ? e.message : e));
    }
  }

  function handleFileInput(e) {
    const f = e.target.files && e.target.files[0];
    if (f) runFile(f);
  }

  function togglePlay() {
    V.togglePlay();
    setPlaying(V.isPlaying());
  }

  function seek(v) {
    setSeeking(true);
    setFrameState(v);
    V.seek(v);
  }
  function seekEnd(v) {
    setSeeking(false);
    setFrameState(v);
    V.seekEnd(v);
    setPlaying(V.isPlaying());
  }
  function changeSpeed(v) {
    setSpeed(v);
    V.setSpeed(v);
  }
  function changeViewA(v) {
    setViewAState(v);
    V.setViewA(v);
  }

  // fallback resume
  useEffect(() => {
    function onUp() {
      if (seeking) {
        setSeeking(false);
        if (playing) {
          V.seekEnd(frame);
        }
      }
    }
    window.addEventListener('mouseup', onUp);
    window.addEventListener('touchend', onUp);
    return () => {
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('touchend', onUp);
    };
  }, [seeking, playing, frame]);

  // pan drag handling
  useEffect(() => {
    if (!panning) return;
    function onMove(e) {
      const dx = e.clientX - panStartRef.current.x;
      const dy = e.clientY - panStartRef.current.y;
      const v = panStartRef.current.view;
      V.setPan(v, panStartRef.current.panX + dx, panStartRef.current.panY + dy);
    }
    function onUp() { setPanning(false); }
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    };
  }, [panning]);

  // load gt/mosa via native inputs
  async function loadCsv(e, kind) {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const label = kind === 'pred' ? '予測 CSV' : kind === 'gt' ? 'GT' : 'MOSA';
    try {
      setCsvError('');
      const text = await f.text();
      if (kind === 'pred') V.loadPredCsvText(text);
      else if (kind === 'gt') V.loadGtCsvText(text);
      else V.loadMosaCsvText(text);
      setCsvNames((n) => ({ ...n, [kind]: f.name }));
      setFrameState(V.getFrame()); setTotal(V.getTotal());
      setErrInfo(V.getErrorsInfo());
    } catch (err) {
      const msg = (err && err.message) ? err.message : String(err);
      setCsvError(label + ' の形式が正しくありません: ' + msg);
    }
  }
  async function loadGt(e) { return loadCsv(e, 'gt'); }
  async function loadMosa(e) { return loadCsv(e, 'mosa'); }

  function startPan(view, e) {
    const p = V.getPan(view);
    panStartRef.current = { x: e.clientX, y: e.clientY, panX: p.x, panY: p.y, view };
    setPanning(true);
  }

  const maxFrame = Math.max(total - 1, 0);
  const curTime = V.currentTime();
  const dur = V.getDuration();

  return (
    <Provider theme={defaultTheme}>
      <Flex direction="column" gap="size-200" margin="size-200">
        <Heading level={1} marginTop="size-100" marginBottom="size-50">手と指の動きビューア</Heading>
        <Flex gap="size-200" alignItems="center" wrap>
          <FileTrigger acceptedFileTypes={['.mid', '.midi', '.xml', '.musicxml', '.mxl']} onSelect={(files) => { if (files && files.length) runFile(files[0]); }}>
            <Button variant="secondary">ファイルを選択</Button>
          </FileTrigger>
          <Text UNSAFE_style={{ fontSize: 13 }}>{fileName}</Text>
          <Text UNSAFE_style={{ fontSize: 13, opacity: 0.75 }}>{status}</Text>
          <Checkbox isSelected={audioOn} onChange={setAudioOn}>MIDI音を再生</Checkbox>
        </Flex>
        <Flex gap="size-250" alignItems="center" wrap>
          {([['pred', '予測 CSV', '.csv,.gz', loadCsv], ['gt', 'GT', '.csv,.gz', loadGt], ['mosa', 'MOSA', '.csv', loadMosa]] as any[]).map(([kind, label, accept, handler]) => (
            <Flex key={kind} gap="size-100" alignItems="center">
              <label style={{ fontSize: 13, padding: '5px 10px', border: '1px solid #888', borderRadius: 6, cursor: 'pointer', whiteSpace: 'nowrap' }}>
                {label} を選択
                <input type="file" accept={accept} ref={kind === 'pred' ? predCsvRef : kind === 'gt' ? gtCsvRef : mosaCsvRef} onChange={(e) => handler(e, kind)} style={{ display: 'none' }} />
              </label>
              <Text UNSAFE_style={{ fontSize: 12, opacity: 0.7 }}>{csvNames[kind]}</Text>
            </Flex>
          ))}
        </Flex>
        {csvError && <div style={{ color: '#c62828', fontSize: 13 }}>{csvError}</div>}
        <View borderWidth="thin" borderColor="gray-300" borderRadius="medium" padding="size-200">
          <Flex direction="column" gap="size-150">
            <Flex gap="size-300" alignItems="center" wrap>
              <Button variant="primary" onPress={togglePlay} width="size-1000">{playing ? '一時停止' : '再生'}</Button>
              <Text UNSAFE_style={{ fontSize: 20, fontWeight: 600, fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}>
                {fmtTime(curTime)} / {fmtTime(dur)}
              </Text>
              <Text UNSAFE_style={{ fontSize: 12, opacity: 0.7, fontVariantNumeric: 'tabular-nums', whiteSpace: 'nowrap' }}>
                フレーム {frame} / {maxFrame}
              </Text>
              <Checkbox isSelected={loop} onChange={setLoop}>ループ再生</Checkbox>
              <Picker label="速さ" selectedKey={String(speed)} onSelectionChange={(k) => changeSpeed(Number(k))} width="size-1000">
                <Item key="0.25">0.25x</Item>
                <Item key="0.5">0.5x</Item>
                <Item key="0.75">0.75x</Item>
                <Item key="1">1x</Item>
                <Item key="2">2x</Item>
              </Picker>
              <Picker label="ビュー" selectedKey={viewA} onSelectionChange={(k) => changeViewA(k)} width="size-1000">
                <Item key="iso">斜め</Item>
                <Item key="top">上</Item>
                <Item key="bottom">下</Item>
                <Item key="front">正面</Item>
                <Item key="back">背面</Item>
                <Item key="right">右横</Item>
                <Item key="left">左横</Item>
              </Picker>
            </Flex>
            <Slider label="シーク" minValue={0} maxValue={total > 1 ? maxFrame : 1} value={total > 1 ? frame : 0} showValueLabel={false} isDisabled={total <= 1} onChange={seek} onChangeEnd={seekEnd} UNSAFE_style={{ width: '100%' }} />
          </Flex>
        </View>
        {errInfo && <Text UNSAFE_style={{ fontSize: 13 }}>{errInfo}</Text>}
        <Flex wrap>
          <div style={{ flex: 1, minWidth: 280, maxWidth: 1000, position: 'relative' }}>
            <canvas ref={canvasARef} onMouseDown={(e) => startPan('A', e)} onDoubleClick={() => V.resetPan('A')} title="ドラッグで移動、ダブルクリックでリセット" style={{ width: '100%', height: 'auto', display: 'block', border: '1px solid #ccc', borderRadius: 8, cursor: panning ? 'grabbing' : 'grab' }} />
            <div style={{ position: 'absolute', top: 8, right: 8, display: 'flex', gap: 4, alignItems: 'center', background: 'rgba(0,0,0,0.6)', padding: '4px 6px', borderRadius: 6, color: '#fff', fontSize: 12 }}>
              <button onClick={() => { const z = V.getZoom('A') / 1.25; V.setZoom('A', z); setZoomAState(V.getZoom('A')); }} style={{ background: 'transparent', color: '#fff', border: '1px solid #888', borderRadius: 4, cursor: 'pointer' }}>-</button>
              <span>{zoomA.toFixed(2)}x</span>
              <button onClick={() => { const z = V.getZoom('A') * 1.25; V.setZoom('A', z); setZoomAState(V.getZoom('A')); }} style={{ background: 'transparent', color: '#fff', border: '1px solid #888', borderRadius: 4, cursor: 'pointer' }}>+</button>
              <button onClick={() => V.resetPan('A')} style={{ background: 'transparent', color: '#fff', border: '1px solid #888', borderRadius: 4, cursor: 'pointer' }}>リセット</button>
            </div>
          </div>
        </Flex>
      </Flex>
    </Provider>
  );
}
