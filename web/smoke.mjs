import {execFileSync} from 'node:child_process';
import os from 'node:os';
import path from 'node:path';
﻿import fs from 'node:fs';
import assert from 'node:assert/strict';
const wasm=fs.readFileSync('target/wasm32-unknown-unknown/release/bcno-apf.wasm');
const model=fs.readFileSync(process.argv[2]);
const module=await WebAssembly.compile(wasm);
async function run(input,format,mode,weights=model){
 const {exports:e}=await WebAssembly.instantiate(module);
 assert.equal(e.browser_prepare(input.length,weights.length),1);
 new Uint8Array(e.memory.buffer,e.browser_input_ptr(),input.length).set(input);
 new Uint8Array(e.memory.buffer,e.browser_model_ptr(),weights.length).set(weights);
 const ok=e.browser_run(format,mode);
 const result=new TextDecoder().decode(new Uint8Array(e.memory.buffer,e.browser_output_ptr(),e.browser_output_len()));
 assert.equal(e.browser_prepare(input.length,weights.length),0);
 return {ok,result,memory:e.memory.buffer.byteLength};
}
const input=fs.readFileSync('examples/scale.musicxml');
for(const mode of [0,1]){
 const r=await run(input,0,mode);
 console.log('XML',mode,r.ok,r.memory,r.result.slice(0,250));
 assert.equal(r.ok,1);
 assert.match(r.result,/<fingering/);
}
for(const mode of [0,1]){
 const original=await run(input,0,mode);
 const playback=await run(input,0,mode+256);
 assert.equal(playback.ok,1,playback.result);
 const {xml,plan}=JSON.parse(playback.result);
 assert.equal(xml,original.result);
 assert.equal(plan.schema,'joint-attack-v1');
 assert.equal(plan.status,'feasible');
 assert.ok(plan.notes.length>0);
 for(const n of plan.notes){
  assert.ok(Number.isInteger(n.pitch)&&n.pitch>=21&&n.pitch<=108);
  assert.ok(['right','left'].includes(n.hand));
  assert.ok(Number.isInteger(n.finger)&&n.finger>=1&&n.finger<=5);
  assert.ok(n.physical_end_tick>n.onset_tick);
 }
 console.log('Playback envelope',mode,plan.notes.length,'XML exact parity');
}
const fixture=Buffer.from(`<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>4</divisions></attributes><note><grace/><pitch><step>D</step><octave>4</octave></pitch></note><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="start"/><voice>1</voice><staff>1</staff></note><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/><voice>1</voice><staff>1</staff></note><note><cue/><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note><note><pitch><step>E</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note></measure></part></score-partwise>`);
for(const mode of [0,1]){
 const r=await run(fixture,0,256+mode);
 assert.equal(r.ok,1,r.result);
 const {plan}=JSON.parse(r.result);
 console.log('Special notes',mode,plan.notes);
 assert.equal(plan.notes.length,2);
 assert.deepEqual(plan.notes.map(n=>n.pitch),[60,64]);
 assert.equal(plan.notes[0].physical_end_tick-plan.notes[0].onset_tick,2*plan.divisions);
}
const duplicate=Buffer.from('<score-partwise><part id="P"><measure><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><notations><technical><fingering>2</fingering></technical></notations></note><backup><duration>2</duration></backup><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration></note></measure></part></score-partwise>');
for(const mode of [0,1]){
 const result=await run(duplicate,0,256+mode);
 assert.equal(result.ok,1,result.result);
 const {plan}=JSON.parse(result.result);
 assert.equal(plan.notes.length,1);
 assert.equal(plan.notes[0].pitch,60);
 assert.equal(plan.notes[0].physical_end_tick,4);
}
const chord=['D','E','F','G','A'].map((step,i)=>'<note>'+(i?'<chord/>':'')+'<pitch><step>'+step+'</step><octave>4</octave></pitch><duration>4</duration></note>').join('');
const release=Buffer.from('<score-partwise><part id="P"><measure number="1"><attributes><divisions>4</divisions></attributes><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="start"/></note></measure><measure number="2"><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><tie type="stop"/></note><backup><duration>4</duration></backup>'+chord+'</measure></part></score-partwise>');
const released=await run(release,0,256);
assert.equal(released.ok,1,released.result);
const releasedPlan=JSON.parse(released.result).plan;
assert.equal(releasedPlan.notes.length,6);
assert.equal(releasedPlan.notes.find(n=>n.pitch===60).physical_end_tick,4);
console.log('Duplicate attacks and forced release passed');
const midi=Buffer.from('4d546864000000060000000101e04d54726b0000001600903c408360803c0000904040836080400000ff2f00','hex');
const r=await run(midi,2,1);
console.log('MIDI',r.ok,r.result);
assert.equal(r.ok,1);
assert.equal(JSON.parse(r.result).notes.length,2);
assert.equal((await run(input,0,0,Buffer.from('invalid'))).ok,0);
assert.equal((await run(Buffer.from('invalid xml'),0,0)).ok,0);
// Format 1: two tracks strike the same key at different ticks.
const track = hex => {const bytes=Buffer.from(hex,'hex');const header=Buffer.alloc(8);header.write('MTrk');header.writeUInt32BE(bytes.length,4);return Buffer.concat([header,bytes]);};
const overlap=Buffer.concat([Buffer.from('4d546864000000060001000201e0','hex'),track('00903d408360803d0000ff2f00'),track('8170903d408360803d0000ff2f00')]);
assert.equal((await run(overlap,2,1)).ok,0);
for(const flags of [512,512+1024+2048]){
 const repaired=await run(overlap,2,1+flags);
 assert.equal(repaired.ok,1,repaired.result);
 const notes=JSON.parse(repaired.result).notes;
 assert.equal(notes.length,2);
 assert.deepEqual(notes.map(n=>n.pitch),[61,61]);
 assert.equal(notes[0].physical_end_tick,notes[1].onset_tick);
 assert.equal(notes[0].end_tick,480);
}
assert.equal((await run(input,0,512)).ok,0);
// Synthetic long chord sequence: the former 5M adaptive budget stopped at tick 10560.
function repeatedChord(count) {
 const pitches=[48,52,55,60,64,67], bytes=[];
 for(let i=0;i<count;i++) {
  for(const pitch of pitches) bytes.push(0,144,pitch,64);
  for(let k=0;k<pitches.length;k++) bytes.push(k?0:120,128,pitches[k],0);
 }
 bytes.push(0,255,47,0);
 return Buffer.concat([Buffer.from('4d546864000000060000000101e0','hex'),track(Buffer.from(bytes).toString('hex'))]);
}
const longMidi=repeatedChord(100);
for(const mode of [1,2049]) {
 const long=await run(longMidi,2,mode);
 assert.equal(long.ok,1,long.result);
 const plan=JSON.parse(long.result);
 assert.equal(plan.notes.length,600);
 assert.equal(plan.finger_overlap_pairs,0);
 assert.ok(long.memory<=32*1024*1024);
 for(let i=0;i<100;i++) assert.deepEqual(plan.notes.filter(n=>n.onset_tick===120*i).map(n=>n.pitch).sort((a,b)=>a-b),[48,52,55,60,64,67]);
}
// Longer than one search: solved in parts (#362).
const parted=await run(repeatedChord(683),2,2049);
assert.equal(parted.ok,1,parted.result);
const parts=JSON.parse(parted.result);
assert.equal(parts.notes.length,4098);
assert.equal(parts.segments.length,2);
assert.equal(parts.divisions,480);
assert.deepEqual(parts.tempo_changes,[]);
assert.ok(parts.segments.every(s=>s.attacks<=4096));
for(const n of parts.notes) assert.ok(['right','left'].includes(n.hand)&&n.finger>=1&&n.finger<=5);
const tooLong=await run(repeatedChord(10923),2,2049);
assert.equal(tooLong.ok,0);
assert.match(tooLong.result,/65536/);
console.log('Long MIDI adaptive budget regression passed');
console.log('WASM smoke tests passed');

if(process.argv[3]){
 const dir=fs.mkdtempSync(path.join(os.tmpdir(),'bcno-parity-'));
 try{
  for(const mode of [0,1]){
   const out=path.join(dir,'mode'+mode+'.musicxml');
   execFileSync(process.argv[3],['examples/scale.musicxml',out,'--history-model',process.argv[2],'--beam','16',...(mode===1?['--auto-hands','--cross-weight','20']:[])]);
   const result=await run(input,0,mode);
   assert.equal(result.ok,1);
   assert.equal(result.result,fs.readFileSync(out,'utf8'));
   console.log('Native/WASM exact XML parity',mode);
  }
  const source=path.join(dir,'input.mid'),out=path.join(dir,'output.json');
  fs.writeFileSync(source,midi);
  execFileSync(process.argv[3],[source,out,'--history-model',process.argv[2],'--beam','16','--auto-hands','--cross-weight','20']);
  assert.deepEqual(JSON.parse(r.result),JSON.parse(fs.readFileSync(out,'utf8')));
  console.log('Native/WASM MIDI JSON parity');
 }finally{fs.rmSync(dir,{recursive:true,force:true});}
}
