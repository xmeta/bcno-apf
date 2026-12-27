const $=id=>document.getElementById(id);
let worker=null, output=null, name='', timer=null, generation=0;
function stop(message){
 generation++; if(worker) worker.terminate(); worker=null; clearTimeout(timer);
 $('run').disabled=false; $('cancel').disabled=true; $('file').disabled=false; $('mode').disabled=false;
 $('status').textContent=message;
}
$('file').onchange=()=>{
 output=null; $('save').disabled=true; $('preview').hidden=true;
 const f=$('file').files[0]; $('filename').textContent=f?f.name:'';
 $('midi-options').hidden=!(f && /\.midi?$/i.test(f.name));
 if(f && /\.midi?$/i.test(f.name)) $('mode').value='1';
};
$('cancel').onclick=()=>stop('中止しました');
$('run').onclick=async()=>{
 const f=$('file').files[0]; if(!f || !f.size || f.size>4194304){$('status').textContent='4 MiB以下の空でないファイルを選択してください';return;}
 const format=/\.midi?$/i.test(f.name)?2:/\.mxl$/i.test(f.name)?1:/\.(xml|musicxml)$/i.test(f.name)?0:-1;
 if(format<0){$('status').textContent='未対応のファイル形式です';return;}
 const mode=Number($('mode').value);
 if(format===2 && mode!==1){$('status').textContent='MIDIは自動割当を選択してください';return;}
 const id=++generation; output=null; $('save').disabled=true; $('preview').hidden=true;
 $('run').disabled=true; $('cancel').disabled=false; $('file').disabled=true; $('mode').disabled=true;
 $('status').textContent='運指を生成しています…';
 try{
  const input=await f.arrayBuffer(); if(id!==generation)return;
  worker=new Worker('worker.js'); timer=setTimeout(()=>stop('処理時間が120秒を超えました'),120000);
  worker.onerror=()=>stop('Workerの実行に失敗しました');
  worker.onmessage=({data})=>{
   if(id!==generation)return;
   if(data.error){stop(data.error);return;}
   try {
   output=data.result; name=f.name.replace(/\.[^.]+$/,'')+'.fingered.'+(format===2?'json':'musicxml');
   let diagnostics='';
   if(format===2){const report=JSON.parse(output); const shortened=report.notes.filter(n=>n.physical_end_tick<n.end_tick).length; const parts=report.segments; diagnostics='MIDI repairs: '+JSON.stringify(report.midi_repairs||{})+'; shortened notes: '+shortened+'; beams: '+JSON.stringify(parts?parts.map(p=>p.attempted_beams):report.attempted_beams)+(parts?'; segments: '+parts.length:'')+(report.rolled_chords?'; rolled chords: '+report.rolled_chords.length:'')+'\n';}
   $('save').disabled=false; $('preview').textContent=diagnostics+output.slice(0,4000); $('preview').hidden=false;
   stop('完了 ・ '+(data.ms/1000).toFixed(2)+' 秒 ・ WASM '+(data.memory/1048576).toFixed(2)+' MiB');
   } catch(error){output=null; $('save').disabled=true; $('preview').hidden=true; stop(String(error));}
  };
  worker.postMessage({input,format,mode:mode+(format===2?(($('reattack').checked?512:0)+($('repair').checked?1024:0)+($('adaptive').checked?2048:0)):0)},[input]);
 }catch(error){if(id===generation)stop(String(error));}
};
$('save').onclick=()=>{
 if(output===null)return;
 const url=URL.createObjectURL(new Blob([output],{type:name.endsWith('.json')?'application/json':'application/xml'}));
 const a=document.createElement('a'); a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
