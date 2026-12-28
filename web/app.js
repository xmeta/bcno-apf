const $=id=>document.getElementById(id);
const LIMIT=4194304, FINGERS=['親指','人差し指','中指','薬指','小指'];
let worker=null, output=null, name='', current='', timer=null, ticker=null, generation=0, source=null;
const isMidi=n=>/\.midi?$/i.test(n);
const formatOf=n=>isMidi(n)?2:/\.mxl$/i.test(n)?1:/\.(xml|musicxml)$/i.test(n)?0:-1;
const modeInputs=()=>[...document.querySelectorAll('input[name="mode"]')];
const selectedMode=()=>Number(modeInputs().find(i=>i.checked)?.value??0);
const size=b=>b<1024?b+' B':b<1048576?(b/1024).toFixed(1)+' KB':(b/1048576).toFixed(2)+' MB';
function setStatus(message,{busy=false,error=false}={}){
 $('status').textContent=message;
 document.body.classList.toggle('busy',busy);
 document.body.classList.toggle('error',error);
}
function lock(running){
 $('run').disabled=running; $('cancel').disabled=!running; $('file').disabled=running;
 for(const i of modeInputs()) i.disabled=running || (isMidi(current) && i.value!=='1');
 for(const id of ['reattack','repair','adaptive']) $(id).disabled=running;
}
function stop(message,error=false){
 generation++; if(worker) worker.terminate(); worker=null; clearTimeout(timer); clearInterval(ticker);
 lock(false); setStatus(message,{error});
}
function clearResult(){
 output=null; source=null; $('save').disabled=true; $('open-ivory').disabled=true;
 $('preview').hidden=true; $('result').hidden=true;
}
function chooseFile(){
 clearResult();
 const f=$('file').files[0]; current=f?f.name:'';
 $('filename').textContent=f?f.name+'（'+size(f.size)+'）':'';
 $('drop').classList.toggle('has-file',!!f);
 $('drop-title').textContent=f?'別のファイルに変える':'ここにファイルをドロップ';
 const midi=!!f && isMidi(f.name);
 $('midi-options').hidden=!midi; $('mode-note').hidden=!midi;
 for(const i of modeInputs()){i.disabled=midi && i.value!=='1'; if(midi) i.checked=i.value==='1';}
 if(!f) setStatus('楽譜ファイルを選択してください');
 else if(formatOf(f.name)<0) setStatus('未対応のファイル形式です。MusicXML（.musicxml .xml）、MXL、MIDI（.mid .midi）を選んでください',{error:true});
 else if(!f.size||f.size>LIMIT) setStatus('4 MiB以下の空でないファイルを選択してください',{error:true});
 else setStatus('「運指を生成」を押してください');
}
$('file').onchange=chooseFile;
for(const type of ['dragenter','dragover']) $('drop').addEventListener(type,()=>$('drop').classList.add('over'));
for(const type of ['dragleave','drop']) $('drop').addEventListener(type,()=>$('drop').classList.remove('over'));
$('cancel').onclick=()=>stop('中止しました');

// Summaries use the playback plan: every note with its hand and finger.
function summarize(plan,ms,report){
 const notes=plan.notes, hands={right:[0,0,0,0,0],left:[0,0,0,0,0]};
 for(const n of notes) hands[n.hand][n.finger-1]++;
 const total=h=>hands[h].reduce((a,b)=>a+b,0);
 $('stats').innerHTML='';
 for(const [label,value,cls] of [['音符',notes.length,''],['右手',total('right'),'r'],['左手',total('left'),'l'],['処理時間',(ms/1000).toFixed(2)+' 秒','']]){
  const d=document.createElement('div'); if(cls) d.className=cls;
  const b=document.createElement('b'); b.textContent=value; const s=document.createElement('span'); s.textContent=label;
  d.append(b,s); $('stats').append(d);
 }
 $('fingers').innerHTML='';
 for(const [hand,label,color] of [['right','右手の指','var(--right)'],['left','左手の指','var(--left)']]){
  const box=document.createElement('div'); const h=document.createElement('h3'); h.textContent=label; box.append(h);
  const max=hands[hand].reduce((a,b)=>Math.max(a,b),1);
  hands[hand].forEach((count,i)=>{
   const row=document.createElement('div'); row.className='bar'; row.title=FINGERS[i];
   const n=document.createElement('span'); n.textContent=i+1;
   const bar=document.createElement('i'); bar.style.setProperty('--w',(100*count/max)+'%'); bar.style.setProperty('--c',color);
   const c=document.createElement('span'); c.textContent=count; row.append(n,bar,c); box.append(row);
  });
  $('fingers').append(box);
 }
 const list=$('notes'); list.innerHTML='';
 const note=text=>{const li=document.createElement('li'); li.textContent=text; list.append(li);};
 if(report){
  const repairs=Object.values(report.midi_repairs||{}).reduce((a,b)=>a+(Number(b)||0),0);
  if(repairs) note('MIDI の乱れを '+repairs+' か所直して読みました。');
  const shortened=report.notes.filter(n=>n.physical_end_tick<n.end_tick).length;
  if(shortened) note(shortened+' 音は、次の打鍵に間に合うよう鍵を早めに離します。');
  const parts=report.segments;
  if(parts) note('長い曲のため、'+parts.length+' 区間に分けて解きました。区間の境目の運指は少し不自然になることがあります。');
  const beams=(parts?parts.flatMap(p=>p.attempted_beams||[]):report.attempted_beams||[]).map(b=>typeof b==='object'?b.beam??b.width:b).filter(Number.isFinite);
  if(new Set(beams).size>1) note('解けるまで探索を広げました（候補の数 '+[...new Set(beams)].join(' → ')+'）。');
  if(report.rolled_chords) note('同時に弾けない和音 '+report.rolled_chords.length+' か所を、下の音から順にずらして弾きます。');
 }
 drawRoll(notes);
}
function drawRoll(notes){
 const canvas=$('roll'), ratio=Math.min(2,devicePixelRatio||1), width=canvas.clientWidth||1100;
 // Rolled chords (#362) sound at physical_onset_tick; other notes have only onset_tick.
 const onset=n=>n.physical_onset_tick??n.onset_tick;
 let start=Infinity, end=-Infinity, low=Infinity, high=-Infinity;
 for(const n of notes){start=Math.min(start,onset(n)); end=Math.max(end,n.physical_end_tick); low=Math.min(low,n.pitch); high=Math.max(high,n.pitch);}
 const span=notes.length?high-low+5:24, height=Math.max(180,Math.min(440,span*9+20));
 canvas.width=width*ratio; canvas.height=height*ratio; const g=canvas.getContext('2d'); g.scale(ratio,ratio);
 g.clearRect(0,0,width,height);
 if(!notes.length) return;
 const lo=low-2, hi=high+2, pad=10;
 const x=t=>pad+(t-start)/Math.max(1,end-start)*(width-2*pad), row=(height-2*pad)/(hi-lo+1), y=p=>pad+(hi-p)*row;
 g.fillStyle='#ffffff08';
 for(let p=lo;p<=hi;p++) if([1,3,6,8,10].includes(p%12)) g.fillRect(0,y(p),width,row);
 g.strokeStyle='#ffffff14'; g.lineWidth=1;
 for(let p=lo;p<=hi;p++) if(p%12===0){g.beginPath(); g.moveTo(0,y(p)+row); g.lineTo(width,y(p)+row); g.stroke();}
 const h=Math.max(3,Math.min(14,row-1)), font=Math.min(11,h);
 g.font='600 '+font+'px system-ui'; g.textBaseline='middle';
 for(const n of notes){
  const x0=x(onset(n)), w=Math.max(font>=7?font*.7+3:2,x(n.physical_end_tick)-x0-1), y0=y(n.pitch)+(row-h)/2;
  g.fillStyle=n.hand==='right'?'#ffc777':'#7fc3ff'; g.beginPath(); g.roundRect?g.roundRect(x0,y0,w,h,2):g.rect(x0,y0,w,h); g.fill();
  if(w>=font*.7+2 && font>=7){g.fillStyle='#14110c'; g.fillText(String(n.finger),x0+2,y0+h/2+.5);}
 }
}
$('run').onclick=async()=>{
 const f=$('file').files[0]; if(!f || !f.size || f.size>LIMIT){setStatus('4 MiB以下の空でないファイルを選択してください',{error:true});return;}
 const format=formatOf(f.name);
 if(format<0){setStatus('未対応のファイル形式です',{error:true});return;}
 const mode=selectedMode();
 if(format===2 && mode!==1){setStatus('MIDIは自動割当を選択してください',{error:true});return;}
 const id=++generation; clearResult();
 lock(true);
 const started=performance.now(), message='運指を生成しています…';
 setStatus(message,{busy:true});
 ticker=setInterval(()=>{if(id===generation) setStatus(message+' '+((performance.now()-started)/1000).toFixed(0)+' 秒',{busy:true});},500);
 try{
  const input=await f.arrayBuffer(); if(id!==generation)return;
  const copy=input.slice(0);
  worker=new Worker('worker.js'); timer=setTimeout(()=>stop('処理時間が120秒を超えました。長い曲は CLI 版をお使いください',true),120000);
  worker.onerror=()=>stop('Workerの実行に失敗しました',true);
  worker.onmessage=({data})=>{
   if(id!==generation)return;
   if(data.error){stop('止まりました: '+data.error,true);return;}
   try {
    name=f.name.replace(/\.[^.]+$/,'')+'.fingered.'+(format===2?'json':'musicxml');
    const payload=JSON.parse(data.result);
    output=format===2?data.result:payload.xml;
    if(typeof output!=='string') throw Error('出力が空です');
    source={input:copy,name:f.name,mode,flags:midiFlags()};
    $('save').disabled=false; $('open-ivory').disabled=false;
    $('preview').textContent=output.slice(0,4000); $('preview').hidden=false;
    $('result').hidden=false;
    let shown=true;
    try{summarize(format===2?payload:payload.plan,data.ms,format===2?payload:null);}
    catch(error){shown=false; console.warn('Summary failed',error); $('notes').innerHTML=''; const li=document.createElement('li'); li.textContent='結果の要約を表示できませんでした。運指の付いたファイルは保存できます。'; $('notes').append(li);}
    stop('完了 ・ '+(data.ms/1000).toFixed(2)+' 秒 ・ WASM '+(data.memory/1048576).toFixed(2)+' MiB'+(shown?'':' ・ 要約は表示できませんでした'));
    $('result').scrollIntoView({behavior:'smooth',block:'start'});
   } catch(error){clearResult(); stop(String(error.message||error),true);}
  };
  worker.postMessage({input,format,mode:format===2?mode+midiFlags():mode+256},[input]);
 }catch(error){if(id===generation)stop(String(error.message||error),true);}
};
function midiFlags(){return ($('reattack').checked?512:0)+($('repair').checked?1024:0)+($('adaptive').checked?2048:0);}
$('save').onclick=()=>{
 if(output===null)return;
 const url=URL.createObjectURL(new Blob([output],{type:name.endsWith('.json')?'application/json':'application/xml'}));
 const a=document.createElement('a'); a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
// IVORY asks for the score once it is ready; the file is converted again there.
let handoff=null;
function endHandoff(message){
 if(!handoff)return;
 removeEventListener('message',handoff.answer); clearInterval(handoff.watch); clearTimeout(handoff.timeout); handoff=null;
 if(message) setStatus(message,{error:true});
}
$('open-ivory').onclick=()=>{
 if(!source)return;
 endHandoff();
 const sent=source, view=window.open('ivory/?from=main','_blank');
 if(!view){setStatus('新しいタブを開けませんでした。ポップアップを許可するか、IVORY で楽譜を開いてください',{error:true});return;}
 const answer=e=>{
  if(e.source!==view || e.origin!==location.origin || e.data!=='ivory-ready')return;
  endHandoff();
  view.postMessage({type:'bcno-apf-score',name:sent.name,mode:sent.mode,flags:sent.flags,input:sent.input.slice(0)},location.origin);
 };
 handoff={answer,
  watch:setInterval(()=>{if(view.closed) endHandoff('IVORY のタブが閉じられたため、楽譜を渡しませんでした');},500),
  timeout:setTimeout(()=>endHandoff('IVORY の準備が30秒以内に終わらなかったため、楽譜を渡しませんでした。IVORY で楽譜を開いてください'),30000)};
 addEventListener('message',answer);
};
window.bcnoHandoffPending=()=>handoff!==null;
