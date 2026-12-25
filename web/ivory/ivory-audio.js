// Independently implemented piano-like sound synthesizer for IVORY.
// Additive strings, transient hammer noise, stereo imaging and short room impulse.
export class PianoSynthesis {
  constructor(context) {
    this.ctx=context;this.voices=new Set();
    const compressor=context.createDynamicsCompressor();
    compressor.threshold.value=-18;compressor.knee.value=9;
    compressor.ratio.value=2.5;compressor.attack.value=.004;
    compressor.release.value=.24;compressor.connect(context.destination);
    this.master=compressor;
    const impulse=context.createBuffer(2,Math.ceil(context.sampleRate*.9),context.sampleRate);
    let seed=44321;
    for(let ch=0;ch<2;ch++) {
      const samples=impulse.getChannelData(ch);
      for(let i=0;i<samples.length;i++){
        seed=(Math.imul(seed,1664525)+1013904223)>>>0;
        samples[i]=((seed/0xffffffff)*2-1)*Math.exp(-i/(context.sampleRate*.21))*.42;
      }
    }
    this.reverb=context.createConvolver();this.reverb.buffer=impulse;
    const wet=context.createGain();wet.gain.value=.14;this.reverb.connect(wet).connect(compressor);
    const noise=context.createBuffer(1,Math.ceil(context.sampleRate*.06),context.sampleRate);
    const arr=noise.getChannelData(0);
    for(let i=0;i<arr.length;i++){
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      arr[i]=(seed/0xffffffff)*2-1;
    }
    this.hammerBuffer=noise;
  }
  play(note,rate=1) {
    const ac=this.ctx,now=ac.currentTime,pitch=note.p;
    const fundamental=440*Math.pow(2,(pitch-69)/12)*rate;
    const sustain=Math.max(.06,(note.e-note.t)/rate);
    const release=Math.min(3.4,sustain+.85);
    const pan=ac.createStereoPanner();
    pan.pan.value=Math.max(-.5,Math.min(.5,(pitch-64)*.008+(note.h?.08:-.08)));
    const volume=ac.createGain();
    volume.gain.value=.095;
    pan.connect(volume);volume.connect(this.master);
    volume.connect(this.reverb);
    const oscillators=[];
    const amplitudes=[1,.31,.16,.085,.047,.027,.017];
    const inharmonicity=.000045+Math.max(0,pitch-72)*.000003;
    for(let k=1;k<=amplitudes.length;k++){
      if(fundamental*k>ac.sampleRate*.45)break;
      const copies=k<=2?3:1;
      for(let j=0;j<copies;j++){
        const osc=ac.createOscillator(),g=ac.createGain();
        const detune=copies===3?(j-1)*.68:0;
        osc.frequency.value=fundamental*k*Math.sqrt(1+inharmonicity*k*k);
        osc.detune.value=detune;
        const amp=amplitudes[k-1]/copies;
        const fade=Math.min(release,.36+(2.1/k));
        g.gain.setValueAtTime(.00001,now);
        g.gain.exponentialRampToValueAtTime(Math.max(.00002,amp),now+.004+(k%3)*.001);
        g.gain.exponentialRampToValueAtTime(Math.max(.00002,amp*.34),now+.13);
        g.gain.exponentialRampToValueAtTime(.00001,now+Math.max(.15,fade));
        osc.connect(g).connect(pan);
        osc.start(now);osc.stop(now+Math.max(.17,fade)+.025);
        oscillators.push(osc);
      }
    }
    // Short, filtered hammer attack. Avoids a pure-sine onset.
    const hammer=ac.createBufferSource(),filter=ac.createBiquadFilter(),env=ac.createGain();
    hammer.buffer=this.hammerBuffer;filter.type='bandpass';
    filter.frequency.value=Math.min(6800,1500+pitch*25);filter.Q.value=.95;
    env.gain.setValueAtTime(.009,now);
    env.gain.exponentialRampToValueAtTime(.00001,now+.045);
    hammer.connect(filter).connect(env).connect(pan);
    hammer.start(now);hammer.stop(now+.06);
    oscillators.push(hammer);
    const voice={stop:()=>{for(const o of oscillators)try{o.stop()}catch{}}};
    this.voices.add(voice);
    const last=oscillators[0];
    if(last)last.onended=()=>this.voices.delete(voice);
    return voice;
  }
  stopAll() { for(const v of this.voices)v.stop();this.voices.clear(); }
}
