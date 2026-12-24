use super::*;
use super::adapter::{Source,Attack,Canonical,Score,Assignment,Output,normalize};

fn pair(a:Attack,f:u8,b:Attack,g:u8,left:bool)->bool{
    if a.on>=b.off||b.on>=a.off{return true;}
    let d=(b.p-a.p)*if left{-1}else{1};
    if d*(i32::from(g)-i32::from(f))<=0{return false;}
    let p=(f.min(g),f.max(g));
    let max=match p{(0,1)=>10,(0,2)=>12,(0,3)=>14,(0,4)=>15,(1,2)=>5,(1,3)=>7,(1,4)=>10,(2,3)=>4,(2,4)=>7,(3,4)=>5,_=>0};
    d.abs()<=max&&(p!=(1,4)||d.abs()>=2)
}
fn valid_path(a:&[Attack],fs:&[u8],left:bool)->bool{
    a.len()==fs.len() && a.iter().zip(fs).enumerate().all(|(i,(&x,&f))|{
        f<5 && x.pin.is_none_or(|p|p==f)&&a[..i].iter().zip(&fs[..i]).all(|(&y,&g)|pair(y,g,x,f,left))
    })
}
fn exists(a:&[Attack],left:bool)->bool{
    fn dfs(a:&[Attack],left:bool,fs:&mut Vec<u8>)->bool{
        if fs.len()==a.len(){return true;}
        for f in 0..5 {
            fs.push(f);let ok=valid_path(&a[..fs.len()],fs,left)&&dfs(a,left,fs);fs.pop();
            if ok{return true;}
        }
        false
    }
    dfs(a,left,&mut Vec::new())
}
fn feasible(a:&[Attack],h:&[bool])->bool{
    if a.len()!=h.len()||a.iter().zip(h).any(|(x,&v)|x.lock.is_some_and(|l|l!=v)){return false;}
    [false,true].into_iter().all(|left| {
        let group=a.iter().zip(h).filter_map(|(&x,&v)|(v==left).then_some(x)).collect::<Vec<_>>();
        exists(&group,left)
    })
}
fn reference(a:&[Attack],s:&[Score])->(Status,Option<Vec<bool>>){
    let initial=s.iter().map(|s|s.baseline).collect::<Vec<_>>();
    if feasible(a,&initial){return (Status::Preserved,Some(initial));}
    let best=(0..(1usize<<a.len())).filter_map(|m|{
        let h=(0..a.len()).map(|i|m>>i&1!=0).collect::<Vec<_>>();
        if !feasible(a,&h){return None;}
        let score=s.iter().zip(&h).filter(|(s,h)|**h!=(s.logit>0.)).map(|(s,_)|s.logit.abs() as u64).sum::<u64>();
        Some((score,h))
    }).min();
    match best{None=>(Status::Infeasible,None),Some((_,h))=>(Status::Optimal,Some(h))}
}
fn panel_limits()->Limits{Limits{states:1000,transitions:20_000,candidates:256,queue:1000,indices:100_000}}
fn bound(c:&Canonical,s:&[Score],lim:Limits)->Report{
    c.bind(s).unwrap();
    let rows=s.iter().map(|x|Row{on:x.attack.on,off:x.attack.off,p:x.attack.p,logit:x.logit,baseline:x.baseline,pin:x.attack.pin,lock:x.attack.lock}).collect::<Vec<_>>();
    let r=repair(&rows,lim);
    assert!(r.used<=lim.transitions && r.attempts<=lim.candidates && r.state_peak<=lim.states && r.queue_peak<=lim.queue && r.index_peak<=lim.indices);
    if let Some((loss,h))=&r.best{
        assert!(feasible(c.attacks(),h));
        let cost=s.iter().zip(h).filter(|(s,h)|**h!=(s.logit>0.)).map(|(s,_)|s.logit.abs() as u64).sum::<u64>();
        assert_eq!(format!("{loss:?}"),format!("Loss([0, 0, {}, 0, 0])",cost<<21));
    }
    r
}
#[cfg(not(test))]
fn replay(c:&Canonical,h:&[bool])->Vec<Output>{
    let clock=bem::Clock{divisions:480,changes:std::collections::BTreeMap::new(),override_bpm:Some(120.)};
    let mut result=vec![None;c.attacks().len()];
    for left in [false,true]{
        let mut order=c.attacks().iter().enumerate().filter_map(|(i,a)|(h[i]==left).then_some((i,*a))).collect::<Vec<_>>();
        order.sort_by_key(|x|(x.1.on,if left{124-x.1.p}else{x.1.p}));
        let notes=order.iter().map(|(_,a)|Note{p:if left{124-a.p}else{a.p},on:a.on,off:a.off}).collect::<Vec<_>>();
        let pins=order.iter().map(|(_,a)|a.pin.map(usize::from)).collect::<Vec<_>>();
        let plan=bem::solve_detailed(&notes,&pins,&clock,None,bem::DEFAULT).expect("geometry-feasible candidate needs native strict replay");
        assert!(plan.relaxed.is_empty());
        let attack=order.iter().map(|x|x.1).collect::<Vec<_>>();
        let fs=plan.path.iter().map(|&x|u8::try_from(x).unwrap()).collect::<Vec<_>>();
        assert!(valid_path(&attack,&fs,left));
        for ((i,a),f) in order.into_iter().zip(fs){assert!(result[i].replace(Assignment{attack:a,hand:left,finger:f}).is_none());}
    }
    let assignments=result.into_iter().map(Option::unwrap).collect::<Vec<_>>();
    c.scatter(h,&assignments).unwrap()
}
struct Rng(u32);impl Rng{fn n(&mut self,k:u32)->u32{self.0=self.0.wrapping_mul(1664525).wrapping_add(1013904223);self.0%k}}
fn samples()->Vec<(Vec<Source>,Canonical,Vec<Score>)>{
    let mut rng=Rng(2519);let mut out=Vec::new();
    for case in 0..900u64{
        let mut src=Vec::new();
        for i in 0..(1+rng.n(5)){
            let a=rng.n(5) as i32;let b=a+1+rng.n(4) as i32;let p=46+rng.n(30) as i32;
            let pin=if rng.n(3)==0{Some(rng.n(5) as u8)}else{None};
            let lock=if rng.n(3)==0{Some(rng.n(2)==0)}else{None};
            for j in 0..(1+rng.n(3)){
                let off=if j==0{b}else{a+1+rng.n((b-a) as u32) as i32};
                src.push(Source{id:case*1000+i as u64*10+j as u64,on:a,off,p,pin:if j==0{pin}else{None},lock:if j==0{lock}else{None}});
            }
        }
        let Ok(c)=normalize(&src)else{continue;};
        for i in (1..src.len()).rev(){let j=rng.n((i+1) as u32) as usize;src.swap(i,j);}
        let c2=normalize(&src).unwrap();assert_eq!(c.attacks(),c2.attacks());
        let s=c2.attacks().iter().map(|&attack|Score{attack,logit:(rng.n(11) as i32-5) as f32,baseline:attack.lock.unwrap_or(rng.n(2)==0)}).collect();
        out.push((src,c2,s));
    }
    out
}
pub(super) fn run(){
    let mut counts=[0;3];let mut caps=[0;2];let mut cases=0;let mut ids=0;let mut pinned=0;let mut locked=0;
    for (source,c,s) in samples(){
        let want=reference(c.attacks(),&s);
        let got=bound(&c,&s,panel_limits());
        assert_eq!((got.status,got.best.as_ref().map(|x|x.1.clone())),want);
        match got.status{Status::Preserved=>counts[0]+=1,Status::Optimal=>counts[1]+=1,Status::Infeasible=>counts[2]+=1,_=>panic!()};
        if let Some((_,h))=&got.best{
            let y=replay(&c,h);assert_eq!(y.len(),source.len());
            for (x,z) in source.iter().zip(y){
                assert_eq!(x.id,z.id);assert!(x.pin.is_none_or(|p|p==z.finger));assert!(x.lock.is_none_or(|h|h==z.hand));
                ids+=1;pinned+=usize::from(x.pin.is_some());locked+=usize::from(x.lock.is_some());
            }
        }
        for l in [
            Limits{states:1,transitions:1,candidates:1,queue:1,indices:0},
            Limits{states:4,transitions:40,candidates:4,queue:2,indices:2},
            Limits{states:20,transitions:1000,candidates:8,queue:5,indices:4},
        ]{
            let x=bound(&c,&s,l);
            match x.status{
                Status::Preserved|Status::Optimal|Status::Infeasible=>assert_eq!((x.status,x.best.as_ref().map(|p|p.1.clone())),want),
                Status::Limit=>caps[0]+=1,
                Status::FeasibleUnproven=>{caps[1]+=1;let h=x.best.unwrap().1;assert_eq!(replay(&c,&h).len(),source.len());},
                _=>panic!("unexpected {:?}",x.status)
            }
        }
        cases+=1;
    }
    // Baseline right-hand held pin conflict; a locked attack goes against its
    // positive logit and must contribute a constant 7 to the reported total.
    let c=normalize(&[
        Source{id:7,on:0,off:3,p:60,pin:Some(0),lock:Some(false)},
        Source{id:8,on:1,off:3,p:64,pin:Some(0),lock:None},
        Source{id:9,on:3,off:4,p:65,pin:None,lock:None}
    ]).unwrap();
    let s=vec![Score{attack:c.attacks()[0],logit:7.,baseline:false},Score{attack:c.attacks()[1],logit:-1.,baseline:false},Score{attack:c.attacks()[2],logit:0.,baseline:false}];
    let r=bound(&c,&s,panel_limits());assert_eq!(r.status,Status::Optimal);
    let (loss,h)=r.best.unwrap();assert_eq!(h,vec![false,true,false]);assert_eq!(format!("{loss:?}"),"Loss([0, 0, 16777216, 0, 0])");
    assert_eq!(replay(&c,&h).len(),3);
    let all=normalize(&[Source{id:7,on:0,off:3,p:60,pin:Some(0),lock:Some(false)},Source{id:8,on:1,off:3,p:64,pin:Some(0),lock:Some(false)}]).unwrap();
    let all_s=all.attacks().iter().map(|&attack|Score{attack,logit:2.,baseline:false}).collect::<Vec<_>>();
    assert_eq!(bound(&all,&all_s,panel_limits()).status,Status::Infeasible);
    assert_eq!(bound(&all,&all_s,Limits{transitions:1,..panel_limits()}).status,Status::Limit);
    // A forced maximum finite loss must not hide one subnormal unit of
    // free-candidate loss. The lexicographically smaller hand vector loses.
    let c=normalize(&[
        Source{id:31,on:0,off:1,p:60,pin:None,lock:Some(false)},
        Source{id:32,on:1,off:3,p:48,pin:None,lock:None},
        Source{id:33,on:1,off:3,p:64,pin:None,lock:None},
    ]).unwrap();
    let s=vec![
        Score{attack:c.attacks()[0],logit:f32::MAX,baseline:false},
        Score{attack:c.attacks()[1],logit:f32::from_bits(2),baseline:true},
        Score{attack:c.attacks()[2],logit:f32::from_bits(1),baseline:true},
    ];
    c.bind(&s).unwrap();
    let rows=s.iter().map(|x|Row{on:x.attack.on,off:x.attack.off,p:x.attack.p,logit:x.logit,baseline:x.baseline,pin:x.attack.pin,lock:x.attack.lock}).collect::<Vec<_>>();
    let r=repair(&rows,panel_limits());assert_eq!(r.status,Status::Optimal);
    let (loss,h)=r.best.unwrap();assert_eq!(h,vec![false,true,false]);
    assert_eq!(format!("{loss:?}"),format!("Loss([1, 0, 0, {}, {}])",0xe000000000000000u64,0x1fffffu64));
    assert_eq!(replay(&c,&h).len(),3);
    println!("lock/pin native parity {cases}: preserved/optimal/infeasible={counts:?}; cap limit/unproven={caps:?}; IDs {ids}, source pins {pinned}, explicit locks {locked}");
}
