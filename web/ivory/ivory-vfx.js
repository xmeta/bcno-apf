// Original IVORY VFX implementation. No notefall code/assets are included.
import * as T from 'three';
import { RoundedBoxGeometry } from './addons/geometries/RoundedBoxGeometry.js';
import { EffectComposer } from './addons/postprocessing/EffectComposer.js';
import { RenderPass } from './addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from './addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from './addons/postprocessing/OutputPass.js';

function glowTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 128;
  const c = canvas.getContext('2d');
  const grad = c.createRadialGradient(64, 64, 3, 64, 64, 62);
  grad.addColorStop(0, 'rgba(255,255,255,1)');
  grad.addColorStop(.16, 'rgba(255,255,255,.75)');
  grad.addColorStop(.4, 'rgba(255,255,255,.2)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  c.fillStyle = grad;
  c.fillRect(0, 0, 128, 128);
  const tex = new T.CanvasTexture(canvas);
  tex.colorSpace = T.SRGBColorSpace;
  return tex;
}

export function createPerformanceVfx({scene, camera, renderer, keys}) {
  const capacity = 550;
  const rounded = new RoundedBoxGeometry(1, 1, 1, 3, .12);
  const noteMaterial = new T.MeshPhysicalMaterial({
    color: 0xffffff, metalness: .32, roughness: .13,
    clearcoat: 1, clearcoatRoughness: .08,
    emissive: 0xffffff, emissiveIntensity: .13
  });
  // Rest-space faceting: keeps the prism highlight attached to each falling block.
  noteMaterial.onBeforeCompile = shader => {
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vPrismLocal;')
      .replace('#include <begin_vertex>', 'vPrismLocal = position;\n#include <begin_vertex>');
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vPrismLocal;')
      .replace('#include <color_fragment>', '#include <color_fragment>\nfloat prismatic = abs(sin(vPrismLocal.x*18.0 + vPrismLocal.z*7.0));\nfloat edgeTint = smoothstep(0.22, 0.86, prismatic);\ndiffuseColor.rgb *= 0.71 + 0.27*edgeTint;');
  };
  const noteMesh = new T.InstancedMesh(rounded, noteMaterial, capacity);
  noteMesh.frustumCulled = false;
  noteMesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
  scene.add(noteMesh);

  const edgeMat = new T.MeshBasicMaterial({color: 0xdddddd, toneMapped: true});
  const edgeGeo = new RoundedBoxGeometry(1, 1, 1, 3, .12);
  const edgeMesh = new T.InstancedMesh(edgeGeo, edgeMat, capacity);
  edgeMesh.frustumCulled = false;
  edgeMesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
  scene.add(edgeMesh);

  const glowGeo = new T.PlaneGeometry(1, 1);
  glowGeo.rotateX(-Math.PI / 2);
  const aura = new T.InstancedMesh(glowGeo, new T.MeshBasicMaterial({
    map: glowTexture(), transparent: true, depthWrite: false,
    blending: T.AdditiveBlending, opacity: .095,
    toneMapped: false, side: T.DoubleSide
  }), capacity);
  aura.frustumCulled = false;
  aura.instanceMatrix.setUsage(T.DynamicDrawUsage);
  scene.add(aura);

  const blue = new T.Color('#7dbfff'), gold = new T.Color('#ffd095');
  const temp = new T.Object3D();
  const setInstance = (mesh, i, x, y, z, sx, sy, sz, color) => {
    temp.position.set(x,y,z);
    temp.scale.set(sx,sy,sz);
    temp.updateMatrix();
    mesh.setMatrixAt(i,temp.matrix);
    mesh.setColorAt(i,color);
  };

  const hitLine = new T.Mesh(
    new T.BoxGeometry(1.265,.002,.0025),
    new T.MeshBasicMaterial({color:'#ffdaaa',toneMapped:false})
  );
  hitLine.position.set(-.012,.039,-.061);
  scene.add(hitLine);

  const lights = Array.from({length:9}, () => {
    const light = new T.PointLight(0xffdcb1, 0, .11, 2);
    light.position.y = .08;
    scene.add(light);
    return light;
  });
  const keyGlow = {
    blue: new T.MeshStandardMaterial({color:'#d9e4f3',emissive:'#78baff',emissiveIntensity:.13,roughness:.21,metalness:.03}),
    gold: new T.MeshStandardMaterial({color:'#f4dfbd',emissive:'#ffbc69',emissiveIntensity:.15,roughness:.22,metalness:.04})
  };

  const particlesMax = 1800;
  const particleXYZ = new Float32Array(particlesMax*3);
  const particleColor = new Float32Array(particlesMax*3);
  const particleMeta = Array.from({length:particlesMax},()=>({life:0,speed:0,origin:0}));
  const pGeometry = new T.BufferGeometry();
  pGeometry.setAttribute('position',new T.BufferAttribute(particleXYZ,3).setUsage(T.DynamicDrawUsage));
  pGeometry.setAttribute('color',new T.BufferAttribute(particleColor,3).setUsage(T.DynamicDrawUsage));
  const particles = new T.Points(pGeometry,new T.PointsMaterial({
    size:2.7,sizeAttenuation:false,vertexColors:true,transparent:true,opacity:.78,
    blending:T.AdditiveBlending,depthWrite:false,toneMapped:false
  }));
  particles.frustumCulled = false;
  scene.add(particles);
  let cursor=0,prevTime=0;
  function burst(x,hand,time,color) {
    for(let j=0;j<22;j++){
      const i=cursor++%particlesMax;
      const a=(j*2.399963+hand*1.1),r=(.002+j%5*.0011);
      particleXYZ[i*3]=x+Math.cos(a)*r;
      particleXYZ[i*3+1]=.055+Math.sin(a)*r*.3;
      particleXYZ[i*3+2]=-.059+Math.sin(a)*r;
      particleColor[i*3]=color.r;
      particleColor[i*3+1]=color.g;
      particleColor[i*3+2]=color.b;
      particleMeta[i]={life:.46,speed:.012+(j%6)*.007,origin:time};
    }
    pGeometry.attributes.position.needsUpdate=true;
    pGeometry.attributes.color.needsUpdate=true;
  }
  const composer=new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene,camera));
  const bloom=new UnrealBloomPass(new T.Vector2(innerWidth,innerHeight),.24,.21,1.12);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());
  function resize(w,h){composer.setSize(w,h);bloom.resolution.set(Math.max(1,w),Math.max(1,h));}
  function update(notes,t,{look=3,blueHex='#7dbfff',goldHex='#ffd095',enabled=true,bloomAmount=.24,baseWhite,baseBlack}={}) {
    bloom.strength=Math.max(0,Math.min(.65,bloomAmount));
    blue.set(blueHex);gold.set(goldHex);
    const step=.31/Math.max(1,look),lineZ=-.061;
    let count=0;
    if(enabled)for(const n of notes){
      if(count===capacity)break;
      if(n.e<=t||n.t>t+look)continue;
      const k=keys.get(n.p);
      if(!k)continue;
      const from=Math.max(t,n.t),to=Math.min(t+look,n.e);
      const z0=lineZ-(to-t)*step,z1=lineZ-(from-t)*step;
      const len=Math.max(.005,z1-z0);
      const mid=(z0+z1)/2, width=(k.b?.0127:.0206);
      const color=n.h?gold:blue;
      setInstance(noteMesh,count,k.x,.075,mid,width,.012,len,color);
      setInstance(edgeMesh,count,k.x-width*.31,.082,mid,width*.09,.001,len*.9,new T.Color('#ffffff').lerp(color,.13));
      setInstance(aura,count,k.x,.055,mid,width*1.6,1,len+.016,color);
      count++;
    }
    noteMesh.count=edgeMesh.count=aura.count=count;
    for(const inst of [noteMesh,edgeMesh,aura]){
      inst.instanceMatrix.needsUpdate=true;
      if(inst.instanceColor)inst.instanceColor.needsUpdate=true;
    }
    lights.forEach(l=>l.intensity=0);
    let activeIndex=0;
    const activePitches=new Map();
    for(const n of notes){
      if(n.t>t)break;
      if(n.e<=t)continue;
      const k=keys.get(n.p);
      if(!k)continue;
      activePitches.set(n.p,n.h);
      if(activeIndex<lights.length){
        const l=lights[activeIndex++];
        l.color.copy(n.h?gold:blue);
        l.intensity=.2;
        l.position.set(k.x,.083,-.01);
      }
    }
    if(baseWhite&&baseBlack)for(const [pitch,k] of keys)
      k.o.material=activePitches.has(pitch)?(activePitches.get(pitch)?keyGlow.gold:keyGlow.blue):(k.b?baseBlack:baseWhite);
    if(t<prevTime||t-prevTime>.2) {
      for(const m of particleMeta)m.life=0;
    } else {
      for(const n of notes) {
        if(n.t>t)break;
        if(n.t>prevTime&&n.t<=t&&keys.has(n.p)){
          burst(keys.get(n.p).x,n.h,t,n.h?gold:blue);
        }
      }
    }
    const dt=Math.max(0,Math.min(.06,t-prevTime));
    for(let i=0;i<particlesMax;i++){
      const m=particleMeta[i];
      if(m.life<=0){particleXYZ[i*3+1]=-100;continue;}
      m.life-=dt;
      const a=i*2.399963;
      particleXYZ[i*3]+=Math.cos(a)*m.speed*dt;
      particleXYZ[i*3+1]+=m.speed*dt;
      particleXYZ[i*3+2]-=Math.abs(Math.sin(a))*m.speed*dt;
    }
    pGeometry.attributes.position.needsUpdate=true;
    prevTime=t;
  }
  return {update,resize,render:()=>composer.render(),noteMesh,lights,composer};
}
