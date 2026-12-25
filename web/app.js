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
 if(f && /\.midi?$/i.test(f.name)) $('mode').value='1';
};
$('cancel').onclick=()=>stop('???????');
$('run').onclick=async()=>{
 const f=$('file').files[0]; if(!f || !f.size || f.size>4194304){$('status').textContent='4 MiB???????????????';return;}
 const format=/\.midi?$/i.test(f.name)?2:/\.mxl$/i.test(f.name)?1:/\.(xml|musicxml)$/i.test(f.name)?0:-1;
 if(format<0){$('status').textContent='?????????';return;}
 const mode=Number($('mode').value);
 if(format===2 && mode!==1){$('status').textContent='MIDI???????????????';return;}
 const id=++generation; output=null; $('save').disabled=true; $('preview').hidden=true;
 $('run').disabled=true; $('cancel').disabled=false; $('file').disabled=true; $('mode').disabled=true;
 $('status').textContent='????????????';
 try{
  const input=await f.arrayBuffer(); if(id!==generation)return;
  worker=new Worker('worker.js'); timer=setTimeout(()=>stop('????????120?????????'),120000);
  worker.onerror=()=>stop('Worker???????????');
  worker.onmessage=({data})=>{
   if(id!==generation)return;
   if(data.error){stop(data.error);return;}
   output=data.result; name=f.name.replace(/\.[^.]+$/,'')+'.fingered.'+(format===2?'json':'musicxml');
   $('save').disabled=false; $('preview').textContent=output.slice(0,4000); $('preview').hidden=false;
   stop('?? ? '+(data.ms/1000).toFixed(2)+' ? ? WASM '+(data.memory/1048576).toFixed(2)+' MiB');
  };
  worker.postMessage({input,format,mode},[input]);
 }catch(error){if(id===generation)stop(String(error));}
};
$('save').onclick=()=>{
 if(output===null)return;
 const url=URL.createObjectURL(new Blob([output],{type:name.endsWith('.json')?'application/json':'application/xml'}));
 const a=document.createElement('a'); a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
};
