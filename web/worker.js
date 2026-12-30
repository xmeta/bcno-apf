self.onmessage = async ({data}) => {
 try {
  const start = performance.now();
  const [wasm, model] = await Promise.all(['bcno-apf.wasm','joint.model'].map(async name => {
   const r = await fetch(new URL(name,self.location.href));
   if (!r.ok) throw new Error('Cannot load '+name);
   return r.arrayBuffer();
  }));
  const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',model)),b=>b.toString(16).padStart(2,'0')).join('');
  if(hash !== '458f516e67b1b281012efbcfb55711cfd535e41d5c98a748f7d825427becad33') throw new Error('Model checksum mismatch');
  const {instance:{exports:e}} = await WebAssembly.instantiate(wasm);
  const input = new Uint8Array(data.input);
  if(!e.browser_prepare(input.length,model.byteLength)) throw new Error('Input or model size rejected');
  new Uint8Array(e.memory.buffer,e.browser_input_ptr(),input.length).set(input);
  new Uint8Array(e.memory.buffer,e.browser_model_ptr(),model.byteLength).set(new Uint8Array(model));
  const ok=e.browser_run(data.format,data.mode);
  const result=new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array(e.memory.buffer,e.browser_output_ptr(),e.browser_output_len()));
  if(!ok) throw new Error(result);
  self.postMessage({result,ms:performance.now()-start,memory:e.memory.buffer.byteLength});
 } catch(error) { self.postMessage({error:String(error.message || error)}); }
};
