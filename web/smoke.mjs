import fs from 'node:fs';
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
const midi=Buffer.from('4d546864000000060000000101e04d54726b0000001600903c408360803c0000904040836080400000ff2f00','hex');
const r=await run(midi,2,1);
console.log('MIDI',r.ok,r.result);
assert.equal(r.ok,1);
assert.equal(JSON.parse(r.result).notes.length,2);
assert.equal((await run(input,0,0,Buffer.from('invalid'))).ok,0);
assert.equal((await run(Buffer.from('invalid xml'),0,0)).ok,0);
console.log('WASM smoke tests passed');
