// IVORY independently-authored anatomical hand renderer.
// No textures, meshes, shaders, or algorithms are copied from notefall / Lace Glove.
// Subdivision preserves the glTF skeleton and re-normalizes skinning weights.
import * as T from 'three';

function combine(a,b,weightA=.5) {
  const weights=new Map();
  for(let k=0;k<4;k++){
    const wa=a.w[k]*weightA,wb=b.w[k]*(1-weightA);
    weights.set(a.i[k],(weights.get(a.i[k])||0)+wa);
    weights.set(b.i[k],(weights.get(b.i[k])||0)+wb);
  }
  const pairs=[...weights].sort((a,b)=>b[1]-a[1]||a[0]-b[0]).slice(0,4);
  const sum=pairs.reduce((v,p)=>v+p[1],0)||1;
  return {i:[0,1,2,3].map(k=>pairs[k]?.[0]||0),w:[0,1,2,3].map(k=>(pairs[k]?.[1]||0)/sum)};
}
function averageSkin(entries,weights) {
  const counts=new Map();
  entries.forEach((v,i)=>{for(let j=0;j<4;j++)counts.set(v.i[j],(counts.get(v.i[j])||0)+v.w[j]*weights[i]);});
  const best=[...counts].sort((a,b)=>b[1]-a[1]||a[0]-b[0]).slice(0,4);
  const sum=best.reduce((v,p)=>v+p[1],0)||1;
  return {i:Array.from({length:4},(_,k)=>best[k]?.[0]||0),
    w:Array.from({length:4},(_,k)=>(best[k]?.[1]||0)/sum)};
}
function add3(a,b,wa=1,wb=1) {
  return [a[0]*wa+b[0]*wb,a[1]*wa+b[1]*wb,a[2]*wa+b[2]*wb];
}
export function subdivideSkinned(geometry,levels=2) {
  if(levels===0)return geometry;
  let pos=geometry.attributes.position,ji=geometry.attributes.skinIndex,sw=geometry.attributes.skinWeight;
  if(!pos||!ji||!sw||!geometry.index)throw Error('Expected indexed skinned GNM geometry');
  let vertices=Array.from({length:pos.count},(_,id)=>({
    p:[pos.getX(id),pos.getY(id),pos.getZ(id)],
    i:[ji.getX(id),ji.getY(id),ji.getZ(id),ji.getW(id)],
    w:[sw.getX(id),sw.getY(id),sw.getZ(id),sw.getW(id)]
  }));
  let indices=Array.from(geometry.index.array);
  for(let level=0;level<levels;level++){
    const edgeMap=new Map(),adj=Array.from({length:vertices.length},()=>new Set());
    const side=(a,b,opposite)=>{
      if(a>b)[a,b]=[b,a];
      const key=a+','+b;
      let e=edgeMap.get(key);
      if(!e){e={a,b,opp:[]};edgeMap.set(key,e)}
      e.opp.push(opposite);
      adj[a].add(b);adj[b].add(a);
    };
    for(let p=0;p<indices.length;p+=3){
      const [a,b,c]=indices.slice(p,p+3);
      side(a,b,c);side(b,c,a);side(c,a,b);
    }
    // Loop smoothing only influences the positions: weighted by 70% to limit shrinkage.
    const blend=.7,updated=vertices.map((v,i)=>{
      const neighbors=[...adj[i]],n=neighbors.length;
      if(n<3)return v;
      const beta=n===3?3/16:(.625-(.375+.25*Math.cos(2*Math.PI/n))**2)/n;
      const weights=[1-n*beta,...neighbors.map(()=>beta)];
      const items=[v,...neighbors.map(j=>vertices[j])];
      const avg=[0,0,0];
      items.forEach((it,k)=>{for(let a=0;a<3;a++)avg[a]+=weights[k]*it.p[a];});
      return {p:v.p.map((x,k)=>x*(1-blend)+avg[k]*blend),
        ...averageSkin([v,{...v,p:avg, ...averageSkin(items,weights)}],[1-blend,blend])};
    });
    const refined=updated.slice();
    const edgeIds=new Map();
    for(const [key,e] of edgeMap){
      const va=vertices[e.a],vb=vertices[e.b];
      const add=e.opp.length===2
        ?[...e.opp.map(x=>vertices[x])]
        :[];
      const point=add.length===2
        ?[0,1,2].map(k=>(va.p[k]+vb.p[k])*.375+(add[0].p[k]+add[1].p[k])*.125)
        :[0,1,2].map(k=>(va.p[k]+vb.p[k])*.5);
      const avg=add.length===2
        ?averageSkin([va,vb,...add],[.375,.375,.125,.125])
        :combine(va,vb);
      edgeIds.set(key,refined.length);
      refined.push({p:point,...avg});
    }
    const edge=(a,b)=>edgeIds.get(Math.min(a,b)+','+Math.max(a,b));
    const tris=[];
    for(let t=0;t<indices.length;t+=3){
      const a=indices[t],b=indices[t+1],c=indices[t+2],ab=edge(a,b),bc=edge(b,c),ca=edge(c,a);
      tris.push(a,ab,ca,b,bc,ab,c,ca,bc,ab,bc,ca);
    }
    vertices=refined;indices=tris;
  }
  const out=new T.BufferGeometry(),p=new Float32Array(vertices.length*3);
  const j=new Uint16Array(vertices.length*4),w=new Float32Array(vertices.length*4);
  for(let n=0;n<vertices.length;n++){
    p.set(vertices[n].p,n*3);j.set(vertices[n].i,n*4);w.set(vertices[n].w,n*4);
  }
  out.setAttribute('position',new T.BufferAttribute(p,3));
  out.setAttribute('skinIndex',new T.Uint16BufferAttribute(j,4));
  out.setAttribute('skinWeight',new T.Float32BufferAttribute(w,4));
  out.setIndex(indices);
  out.computeVertexNormals();
  out.computeBoundingSphere();
  return out;
}
function poreTexture(size=512){
  const canvas=document.createElement('canvas');canvas.width=canvas.height=size;
  const ctx=canvas.getContext('2d'),im=ctx.createImageData(size,size);
  let seed=8762134;const rnd=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
  const cells=64,grid=new Float32Array(cells*cells);
  for(let i=0;i<grid.length;i++)grid[i]=rnd();
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const u=x/size*cells,v=y/size*cells,ix=Math.floor(u),iy=Math.floor(v),fx=u-ix,fy=v-iy;
    const sx=fx*fx*(3-2*fx),sy=fy*fy*(3-2*fy);
    const at=(xx,yy)=>grid[((yy+cells)%cells)*cells+(xx+cells)%cells];
    const n=T.MathUtils.lerp(T.MathUtils.lerp(at(ix,iy),at(ix+1,iy),sx),T.MathUtils.lerp(at(ix,iy+1),at(ix+1,iy+1),sx),sy);
    const speck=rnd(),ridge=Math.abs(Math.sin(x*.27)+Math.cos(y*.31))*.16;
    const value=Math.max(0,Math.min(255,130+22*(n-.5)+14*(speck-.5)-7*ridge));
    const i=(y*size+x)*4;
    im.data[i]=im.data[i+1]=im.data[i+2]=value;im.data[i+3]=255;
  }
  ctx.putImageData(im,0,0);
  const tex=new T.CanvasTexture(canvas);
  tex.wrapS=tex.wrapT=T.RepeatWrapping;
  tex.minFilter=T.LinearMipmapLinearFilter;
  tex.magFilter=T.LinearFilter;
  tex.colorSpace=T.NoColorSpace;
  return tex;
}
const pores=poreTexture();
const folds=()=>Array.from({length:10},()=>new T.Vector4(0,0,0,0));
export function createAnatomicalMaterial(options={}){
  const uniformFolds=folds();
  const skin=new T.MeshPhysicalMaterial({
    color:0xffffff,vertexColors:true,metalness:0,roughness:.54,
    clearcoat:.14,clearcoatRoughness:.41,
    sheen:.12,sheenRoughness:.66,sheenColor:new T.Color('#ad7268')
  });
  const params={uIvoryPores:{value:pores},uIvoryFolds:{value:uniformFolds},uIvoryStrength:{value:1}};
  skin.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,params);
    shader.vertexShader=shader.vertexShader.replace('#include <common>',
      `#include <common>
      varying vec3 vIvoryRest;
      varying vec3 vIvoryRestNormal;
      uniform vec4 uIvoryFolds[10];`);
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',
      `vIvoryRest=position;
      vIvoryRestNormal=normal;
      #include <begin_vertex>
      float ivoryFoldDisp=0.0;
      for(int i=0;i<10;i++){
        float d=distance(position,uIvoryFolds[i].xyz);
        float s=exp(-d*d*85000.0);
        ivoryFoldDisp += uIvoryFolds[i].w*0.00024*s*cos(d*1500.0);
      }
      transformed+=normal*ivoryFoldDisp;`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <common>',
      `#include <common>
      varying vec3 vIvoryRest;
      varying vec3 vIvoryRestNormal;
      uniform sampler2D uIvoryPores;
      uniform float uIvoryStrength;
      uniform vec4 uIvoryFolds[10];
      float ivorySkinPores(vec3 p,vec3 normalIn){
        vec3 n=abs(normalIn);n=pow(n,vec3(3.0));n/=max(n.x+n.y+n.z,0.00001);
        vec3 s=p*145.0;
        return texture2D(uIvoryPores,s.yz).r*n.x+
               texture2D(uIvoryPores,s.xz).r*n.y+
               texture2D(uIvoryPores,s.xy).r*n.z;
      }
      float ivorySkinMottle(vec3 p){
        float v=sin(p.x*113.0+p.y*37.0)*sin(p.z*139.0-p.x*21.0);
        v+=.5*sin(p.x*247.0+p.y*61.0+p.z*157.0);
        return v;
      }`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',
      `#include <color_fragment>
      float ivoryAlbedoNoise=ivorySkinMottle(vIvoryRest);
      float ivoryPoreAlbedo=ivorySkinPores(vIvoryRest,normalize(vIvoryRestNormal));
      diffuseColor.rgb*=1.0+.032*ivoryAlbedoNoise+.04*(ivoryPoreAlbedo-.5);`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <normal_fragment_maps>',
      `#include <normal_fragment_maps>
      float ivoryBump=ivorySkinPores(vIvoryRest,normalize(vIvoryRestNormal));
      vec3 ivoryDx=dFdx(vViewPosition),ivoryDy=dFdy(vViewPosition);
      float ivoryBx=dFdx(ivoryBump),ivoryBy=dFdy(ivoryBump);
      vec3 ivoryR1=cross(ivoryDy,normal),ivoryR2=cross(normal,ivoryDx);
      float ivoryDet=dot(ivoryDx,ivoryR1);
      if(abs(ivoryDet)>1e-9){
        normal=normalize(normal-sign(ivoryDet)*(ivoryBx*ivoryR1+ivoryBy*ivoryR2)*
          0.000025*uIvoryStrength/max(abs(ivoryDet),1e-9));
      }`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <roughnessmap_fragment>',
      `#include <roughnessmap_fragment>
      roughnessFactor=clamp(roughnessFactor+.055*(ivorySkinPores(vIvoryRest,normalize(vIvoryRestNormal))-.5),.29,.85);`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',
      `// Approximate spectral skin diffusion at grazing angles. Not true subsurface scattering.
      float ivoryFresnel=pow(1.0-abs(dot(normalize(normal),normalize(vViewPosition))),3.0);
      outgoingLight+=diffuseColor.rgb*vec3(.13,.047,.031)*ivoryFresnel;
      #include <opaque_fragment>`);
  };
  skin.customProgramCacheKey=()=> 'IVORY_ANATOMICAL_SKIN_v4';
  skin.userData.ivoryFolds=uniformFolds;
  return skin;
}
export function bindFingerFolds(material,mesh,by,fingers) {
  const arr=material.userData.ivoryFolds;
  if(!arr)return;
  mesh.updateMatrixWorld(true);
  let i=0;
  for(const finger of fingers){
    for(let joint=2;joint<=3;joint++){
      if(i>=arr.length)break;
      const bone=by('_'+finger+'_'+joint);
      if(bone)arr[i].copy(new T.Vector4(...bone.getWorldPosition(new T.Vector3()).toArray(),0));
      i++;
    }
  }
  // Store fold centers in the skin mesh local coordinate frame.
  for(const v of arr){
    const p=new T.Vector3(v.x,v.y,v.z);
    mesh.worldToLocal(p);v.set(p.x,p.y,p.z,0);
  }
}
export function setFingerFolds(material,angles,pose=1) {
  const a=material.userData.ivoryFolds;
  if(!a||!angles)return;
  let i=0;
  for(let f=0;f<5;f++)for(let j=1;j<=2;j++){
    a[i++].w=T.MathUtils.clamp(angles[f]?.[j]?.[0]||0,0,1.4)*pose;
  }
}


// Parametric nail surface independent of skin texture and finger UVs.
// The nails are attached to GNM's distal phalanx to preserve animation.
export function createNailPlate({bone,center,axis,up,across,width,length}) {
  const shell=new T.BufferGeometry(),p=[],norm=[],idx=[];
  const nx=18,nz=16;
  for(let j=0;j<=nz;j++){
    const z=j/nz*2-1;
    const radius=Math.sqrt(Math.max(.02,1-.45*Math.pow(z,6)));
    for(let i=0;i<=nx;i++){
      const x=i/nx*2-1;
      const edge=x*x;
      p.push(x*width*radius,
        .00048+(.00042*(1-edge))+.00013*(1-z*z),
        z*length*.5);
    }
  }
  for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){
    const a=j*(nx+1)+i,b=a+nx+1;
    idx.push(a,b,a+1,b,b+1,a+1);
  }
  shell.setAttribute('position',new T.Float32BufferAttribute(p,3));
  shell.setIndex(idx);
  shell.computeVertexNormals();
  const plate=new T.Mesh(shell,new T.MeshPhysicalMaterial({
    color:'#b7847a',metalness:0,roughness:.3,clearcoat:.58,
    clearcoatRoughness:.24,side:T.DoubleSide,
    transmission:0,opacity:1
  }));
  const orientation=new T.Quaternion().setFromRotationMatrix(new T.Matrix4().makeBasis(across,up,axis));
  plate.position.copy(center);plate.quaternion.copy(orientation);plate.castShadow=true;plate.updateMatrixWorld(true);
  bone.attach(plate);
  const rimShape=new T.CatmullRomCurve3([
    new T.Vector3(-width*.96,.0006,-length*.45),
    new T.Vector3(-width*.5,.00092,-length*.52),
    new T.Vector3(0,.001,-length*.54),
    new T.Vector3(width*.5,.00092,-length*.52),
    new T.Vector3(width*.96,.0006,-length*.45)
  ]);
  const cuticle=new T.Mesh(new T.TubeGeometry(rimShape,24,.00018,6,false),
    new T.MeshStandardMaterial({color:'#a66d61',roughness:.84}));
  cuticle.position.copy(center);
  cuticle.quaternion.copy(orientation);
  cuticle.updateMatrixWorld(true);
  bone.attach(cuticle);
  return {plate,cuticle};
}

// Fully original procedural lace ornament; not a copy of Lace Glove's assets.
// Uses GNM skinning to follow the underlying hand.
export function createLaceOverlay(skinnedMesh) {
  const material=new T.MeshPhysicalMaterial({
    color:0xf1e8dc,roughness:.93,metalness:0,
    transparent:true,opacity:.72,
    alphaTest:.34,depthWrite:true,side:T.FrontSide
  });
  material.onBeforeCompile=shader=>{
    shader.vertexShader=shader.vertexShader.replace('#include <common>',
      '#include <common>\nvarying vec3 vLaceRest;');
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',
      'vLaceRest=position;\n#include <begin_vertex>\ntransformed+=normal*.0005;');
    shader.fragmentShader=shader.fragmentShader.replace('#include <common>',
      `#include <common>
      varying vec3 vLaceRest;
      float ivoryFlower(vec2 p){
        vec2 g=p*84.0,local=fract(g)-.5;
        float a=atan(local.y,local.x),r=length(local);
        float flower=1.0-smoothstep(.018,.047,abs(r-(.24+.105*cos(a*5.0))));
        float dotCenter=1.0-smoothstep(.045,.08,r);
        return max(flower,dotCenter);
      }
      float ivoryLaceNet(vec2 p){
        vec2 v=p*520.0;
        float a=abs(sin(3.14159*(v.x+v.y)));
        float b=abs(sin(3.14159*(v.x-v.y)));
        return max(1.0-smoothstep(.055,.16,a),1.0-smoothstep(.055,.16,b))*.63;
      }`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',
      `#include <color_fragment>
      vec3 o=normalize(vNormal);
      vec3 weights=pow(abs(o),vec3(4.0));weights/=max(weights.x+weights.y+weights.z,.00001);
      float pattern=(max(ivoryFlower(vLaceRest.yz),ivoryLaceNet(vLaceRest.yz))*weights.x
       +max(ivoryFlower(vLaceRest.xz),ivoryLaceNet(vLaceRest.xz))*weights.y
       +max(ivoryFlower(vLaceRest.xy),ivoryLaceNet(vLaceRest.xy))*weights.z);
      diffuseColor.a*=pattern;
      diffuseColor.rgb*=mix(vec3(.91,.89,.85),vec3(1.0),pattern);`);
  };
  material.customProgramCacheKey=()=> 'IVORY_LACE_ORIGINAL_v2';
  const mesh=new T.SkinnedMesh(skinnedMesh.geometry,material);
  mesh.position.copy(skinnedMesh.position);
  mesh.quaternion.copy(skinnedMesh.quaternion);
  mesh.scale.copy(skinnedMesh.scale);
  mesh.bindMode=skinnedMesh.bindMode;
  mesh.bind(skinnedMesh.skeleton,skinnedMesh.bindMatrix);
  skinnedMesh.parent.add(mesh);
  mesh.frustumCulled=false;
  mesh.visible=false;
  return mesh;
}


export function createLaceAccessories(group,by,side){
  const accessories=new T.Group();group.add(accessories);
  const weaveMat=new T.MeshPhysicalMaterial({
    color:'#e7ddd0',roughness:.91,metalness:0,
    transparent:true,opacity:.83,alphaTest:.12,side:T.DoubleSide,depthWrite:false
  });
  weaveMat.onBeforeCompile=shader=>{
    shader.vertexShader=shader.vertexShader.replace('#include <common>',
      '#include <common>\nvarying vec2 vIvoryCuffUv;');
    shader.vertexShader=shader.vertexShader.replace('#include <begin_vertex>',
      'vIvoryCuffUv=uv;\n#include <begin_vertex>');
    shader.fragmentShader=shader.fragmentShader.replace('#include <common>',
      `#include <common>
       varying vec2 vIvoryCuffUv;
       float ivoryCuffFlower(vec2 uv){
         vec2 q=fract(uv*vec2(12.0,2.0))-.5;
         float a=atan(q.y,q.x),r=length(q);
         return 1.0-smoothstep(.017,.046,abs(r-(.29+.105*cos(5.0*a))));
       }`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>',
      `#include <color_fragment>
       vec2 p=vIvoryCuffUv*vec2(132.0,19.0);
       float net=1.0-smoothstep(.046,.19,min(abs(sin(p.x*3.14159265)),abs(sin(p.y*3.14159265))));
       float design=max(net*.56,ivoryCuffFlower(vIvoryCuffUv));
       diffuseColor.a*=design;`);
  };
  weaveMat.customProgramCacheKey=()=> 'IVORY_LACE_CUFF_v1';
  const edgeMat=new T.MeshStandardMaterial({
    color:'#eee5d7',roughness:.83,metalness:0,transparent:true,opacity:.85
  });
  // Original gathered cuff: variable radial silhouette, 11 folds.
  const n=128,m=18,verts=[],uv=[],faces=[];
  for(let row=0;row<=m;row++){
    const v=row/m,z=.027+v*.052;
    for(let i=0;i<=n;i++){
      const a=i/n*Math.PI*2;
      const gathering=(.002+.004*v)*Math.sin(a*11+v*5.5);
      const radius=.043+.011*v*v+gathering;
      verts.push(radius*Math.cos(a),radius*Math.sin(a),z);
      uv.push(i/n,v);
    }
  }
  for(let j=0;j<m;j++)for(let i=0;i<n;i++){
    const a=j*(n+1)+i,b=a+n+1;
    faces.push(a,b,a+1,b,b+1,a+1);
  }
  const geo=new T.BufferGeometry();
  geo.setAttribute('position',new T.Float32BufferAttribute(verts,3));
  geo.setAttribute('uv',new T.Float32BufferAttribute(uv,2));
  geo.setIndex(faces);geo.computeVertexNormals();
  const ruffle=new T.Mesh(geo,weaveMat);accessories.add(ruffle);
  const hemPositions=[],rings=128;
  for(let i=0;i<=rings;i++){
    const a=i/rings*Math.PI*2;
    const radius=.054+.004*Math.sin(a*11+5.5);
    hemPositions.push(new T.Vector3(radius*Math.cos(a),radius*Math.sin(a),.079));
  }
  const hem=new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(hemPositions),256,.0011,5,false),edgeMat);
  accessories.add(hem);
  const band=new T.Mesh(new T.TorusGeometry(.039,.0019,8,96),
    new T.MeshPhysicalMaterial({color:'#ddcdb5',metalness:.12,roughness:.46}));
  band.position.z=.039;accessories.add(band);
  if(side==='right'){
    const a=by('_ring_1'),b=by('_ring_2');
    if(a&&b){
      const start=a.getWorldPosition(new T.Vector3()),end=b.getWorldPosition(new T.Vector3());
      const axial=end.clone().sub(start).normalize();
      const position=start.lerp(end,.45);
      const ring=new T.Mesh(new T.TorusGeometry(.007,.0007,12,50),
        new T.MeshPhysicalMaterial({color:'#caa25d',metalness:.83,roughness:.22,clearcoat:.42}));
      ring.position.copy(position);
      ring.quaternion.setFromUnitVectors(new T.Vector3(0,0,1),axial);
      ring.updateMatrixWorld(true);
      a.attach(ring);
      ring.userData.ivoryLaceRing=true;ring.visible=false;
      accessories.userData.ring=ring;
    }
  }
  accessories.visible=false;
  return accessories;
}
