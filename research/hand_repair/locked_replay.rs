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
    preserve_and_proof_panel();
    cheap_panel();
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

fn as_rows(s:&[Score])->Vec<Row>{s.iter().map(|x|Row{on:x.attack.on,off:x.attack.off,p:x.attack.p,logit:x.logit,baseline:x.baseline,pin:x.attack.pin,lock:x.attack.lock}).collect()}
fn validate_certificate(rows:&[Row],o:preflight::Obstruction){
    let ids=&o.ids[..o.len];let unique:std::collections::BTreeSet<_>=ids.iter().copied().collect();assert_eq!(unique.len(),ids.len());
    assert!(ids.iter().all(|&i|rows[i].on<=o.tick&&o.tick<rows[i].off));
    match o.kind{
        preflight::Kind::Capacity=>assert_eq!(ids.len(),11),
        preflight::Kind::LockedCapacity=>{assert_eq!(ids.len(),6);let lock=rows[ids[0]].lock;assert!(lock.is_some()&&ids.iter().all(|&i|rows[i].lock==lock));},
        preflight::Kind::LocalNoAssignment=>{
            let a=ids.iter().map(|&i|Attack{on:rows[i].on,p:rows[i].p,off:rows[i].off,pin:rows[i].pin,lock:rows[i].lock}).collect::<Vec<_>>();
            assert!(!(0..(1usize<<a.len())).any(|m|{let h=(0..a.len()).map(|i|m>>i&1!=0).collect::<Vec<_>>();feasible(&a,&h)}));
        }
    }
}
fn preserve_and_proof_panel(){
    let mut count=[0;3];let mut results=[0;3];let mut cohort=Vec::new();
    for (_,c,s) in samples(){
        let rows=as_rows(&s);let w=reference(c.attacks(),&s);
        let old=repair(&rows,panel_limits());
        assert_eq!((old.status,old.best.as_ref().map(|x|x.1.clone())),w);
        let proof=preflight::screen(&rows,1_000_000);
        match proof.status{
            preflight::Status::Obstruction(o)=>{validate_certificate(&rows,o);assert_eq!(w.0,Status::Infeasible);count[0]+=1;},
            preflight::Status::NoObstruction=>count[1]+=1,preflight::Status::Unknown=>count[2]+=1,
        }
        for full in [false,true]{
            let x=repair_screened(&rows,panel_limits(),full);
            assert!(x.used<=panel_limits().transitions && x.attempts<=panel_limits().candidates && x.state_peak<=panel_limits().states && x.queue_peak<=panel_limits().queue && x.index_peak<=panel_limits().indices);
            if let Some(o)=x.obstruction{validate_certificate(&rows,o);assert_eq!(w.0,Status::Infeasible);}
            match x.status {
                Status::Preserved|Status::Optimal|Status::Infeasible=>assert_eq!((x.status,x.best.as_ref().map(|x|x.1.clone())),w),
                Status::Limit|Status::FeasibleUnproven=>{results[full as usize]+=1;},
                _=>panic!("unexpected screen result")
            }
        }
        if let Some((_,h))=&old.best{assert!(feasible(c.attacks(),h));}
        cohort.push(rows);
    }
    assert_eq!(count,[86,754,0]);assert_eq!(results,[0,0,0]);
    println!("full independent preflight panel {count:?}, screening-limit counts cheap/local {results:?}");
    // Every onset can be fingered in isolation, but the middle held pinned
    // constraints require the same held attack to use incompatible digits.
    let r=vec![Row{on:0,off:4,p:60,logit:-1.,baseline:false,pin:None,lock:Some(false)},Row{on:0,off:1,p:64,logit:-1.,baseline:false,pin:Some(1),lock:Some(false)},Row{on:2,off:3,p:56,logit:-1.,baseline:false,pin:Some(3),lock:Some(false)}];
    assert_eq!(preflight::screen(&r,1000).status,preflight::Status::NoObstruction);
    assert_eq!(repair(&r,panel_limits()).status,Status::Infeasible);
    assert_eq!(repair_screened(&r,panel_limits(),true).status,Status::Infeasible);
    assert_eq!(preflight::screen(&r,0).status,preflight::Status::Unknown);
    fn clock_bench(rows:&[Vec<Row>],lim:Limits,label:&str){
        let mut med=[Vec::new(),Vec::new(),Vec::new()];
        let mut stats=[(0u64,0usize,0u64,0u64,0usize,0usize,0usize);3];
        for rep in 0..9 {
            for offset in 0..3{
                let mode=(rep+offset)%3;
                let start=std::time::Instant::now();
                let mut s=(0,0,0,0,0,0,0);
                for r in rows{
                    let x=match mode{0=>repair(std::hint::black_box(r),lim),1=>repair_screened(std::hint::black_box(r),lim,false),_=>repair_screened(std::hint::black_box(r),lim,true)};
                    s.0+=x.used;s.1+=x.attempts;s.2+=x.screen_trials;s.3+=x.screen_snapshots;s.4+=usize::from(x.obstruction.is_some());s.5+=usize::from(x.status==Status::Infeasible);s.6+=usize::from(matches!(x.status,Status::Limit|Status::FeasibleUnproven));
                    std::hint::black_box(x);
                }
                med[mode].push(start.elapsed().as_nanos());if rep==0{stats[mode]=s;}else{assert_eq!(stats[mode],s);}
            }
        }
        for m in 0..3{med[m].sort_unstable();println!("{label} mode{m} median_us {:.3} stats trials/attempts/local_trials/snapshots/obstruction/inf/unknown {:?}",med[m][4] as f64/1000.,stats[m]);}
    }
    let mut low_compare=[[0usize;3];2];let mut budget_cases=0;let mut direct_unknown=0;let mut direct_cert=0;
    for r in &cohort {
        for allowance in [0,1,5,15,80]{
            let p=preflight::screen(r,allowance);
            assert!(p.tried<=allowance);
            match p.status{preflight::Status::Obstruction(o)=>{validate_certificate(r,o);direct_cert+=1;},preflight::Status::Unknown=>direct_unknown+=1,_=>{}}
        }
        let want=repair(r,panel_limits());
        for l in [Limits{states:1,transitions:1,candidates:1,queue:1,indices:0},Limits{states:4,transitions:40,candidates:4,queue:2,indices:2},Limits{states:20,transitions:1000,candidates:8,queue:5,indices:4}]{
            let baseline=repair(r,l);
            let finished=|s:Status|matches!(s,Status::Preserved|Status::Optimal|Status::Infeasible);
            for full in [false,true]{
                let got=repair_screened(r,l,full);assert!(got.used<=l.transitions);
                if let Some(o)=got.obstruction{validate_certificate(r,o);}
                if finished(got.status){assert_eq!((got.status,got.best.as_ref().map(|x|x.1.clone())),(want.status,want.best.as_ref().map(|x|x.1.clone())));}
                let k=match (finished(baseline.status),finished(got.status)){
                    (false,true)=>0,(true,false)=>1,_=>2
                };low_compare[full as usize][k]+=1;
            }
            budget_cases+=1;
        }
    }
    assert_eq!((direct_cert,direct_unknown,budget_cases),(129,2038,2520));assert_eq!(low_compare,[[0,0,2520],[33,0,2487]]);
    println!("direct allowance panels certificates {direct_cert}, unknown {direct_unknown}; {budget_cases} low-limit cases gain/loss/same cheap/local {low_compare:?}");
    // Exact-budget boundary: the local screen spends an honest candidate
    // trial, so even a sound optional screen can displace a decisive trial.
    let boundary=[
        Row{on:0,off:3,p:21,logit:0.,baseline:false,pin:None,lock:None},
        Row{on:2,off:3,p:60,logit:2.,baseline:false,pin:Some(1),lock:Some(false)},
        Row{on:2,off:4,p:75,logit:2.,baseline:true,pin:Some(1),lock:Some(true)},
    ];
    let exact=Limits{transitions:31,..panel_limits()};
    let b=repair(&boundary,exact);assert_eq!(b.status,Status::Infeasible);
    let cheap=repair_screened(&boundary,exact,false);assert_eq!(cheap.status,Status::Infeasible);assert_eq!(cheap.screen_trials,0);
    let local=repair_screened(&boundary,exact,true);assert_eq!(local.status,Status::Limit);assert_eq!(local.screen_trials,1);assert!(local.best.is_none());
    let mut exact_compare=[[0usize;3];2];
    for r in &cohort{
        let high=repair(r,panel_limits());
        let cap=Limits{transitions:high.used.max(1),..panel_limits()};
        let b=repair(r,cap);assert_eq!((b.status,b.best.as_ref().map(|x|x.1.clone())),(high.status,high.best.as_ref().map(|x|x.1.clone())));
        for full in [false,true]{
            let x=repair_screened(r,cap,full);
            assert!(x.used<=cap.transitions);
            if let Some(o)=x.obstruction{validate_certificate(r,o);}
            match x.status{
                Status::Preserved|Status::Optimal|Status::Infeasible=>{
                    assert_eq!((x.status,x.best.as_ref().map(|x|x.1.clone())),(b.status,b.best.as_ref().map(|x|x.1.clone())));
                    exact_compare[full as usize][2]+=1;
                }
                Status::Limit|Status::FeasibleUnproven=>{exact_compare[full as usize][1]+=1;},
                _=>panic!()
            }
        }
    }
    assert_eq!(exact_compare,[[0,0,840],[0,204,636]]);
    println!("exact old cap840 loss/same cheap/local {exact_compare:?}, fixed cap31 old/cheap infeasible vs local limit");
    if std::env::var_os("BCNO_PREFLIGHT_BENCH").is_some(){clock_bench(&cohort,panel_limits(),"normal840");}
    // Deliberately stress genuine capacity contradictions; not real distribution.
    let mut dense=Vec::new();
    for i in 0..12{
        let n=11+i%3;let rows=(0..n).map(|j|Row{on:0,off:4,p:40+j as i32,logit:-1.,baseline:false,pin:None,lock:None}).collect::<Vec<_>>();
        let p=preflight::screen(&rows,0);let preflight::Status::Obstruction(o)=p.status else{panic!()};validate_certificate(&rows,o);assert_eq!(p.tried,0);
        let v=repair_screened(&rows,panel_limits(),false);assert_eq!(v.status,Status::Infeasible);assert!(v.obstruction.is_some());
        dense.push(rows);
    }
    for i in 0..12{
        let rows=(0..6).map(|j|Row{on:0,off:4,p:48+j as i32,logit:if i%2==0{-1.}else{1.},baseline:false,pin:None,lock:Some(false)}).collect::<Vec<_>>();
        let p=preflight::screen(&rows,0);let preflight::Status::Obstruction(o)=p.status else{panic!()};validate_certificate(&rows,o);assert_eq!(p.tried,0);dense.push(rows);
    }
    let mut old_inf=0;let mut old_unknown=0;let mut old_trials=0;let mut screen_trials=0;
    for r in &dense{
        let old=repair(r,panel_limits());let cheap=repair_screened(r,panel_limits(),false);let local=repair_screened(r,panel_limits(),true);
        old_trials+=old.used;screen_trials+=cheap.used;
        match old.status {Status::Infeasible=>old_inf+=1,Status::Limit|Status::FeasibleUnproven=>old_unknown+=1,_=>panic!()}
        assert_eq!(cheap.status,Status::Infeasible);assert_eq!(local.status,Status::Infeasible);
        assert_eq!(cheap.screen_trials,0);assert_eq!(local.screen_trials,0);
        validate_certificate(r,cheap.obstruction.unwrap());validate_certificate(r,local.obstruction.unwrap());
    }
    assert_eq!((old_inf,old_unknown,old_trials,screen_trials),(12,12,243600,3600));
    println!("capacity24: old 12 infeasible/12 unknown vs both 24 proof, 243600→3600 trials");
    if std::env::var_os("BCNO_PREFLIGHT_BENCH").is_some(){clock_bench(&dense,panel_limits(),"capacity24");}
}

fn fixed_pair_boundaries(){
    let r=|on:i32,off:i32,p:i32,pin:Option<u8>,lock:Option<bool>|Row{on,off,p,logit:-1.,baseline:lock.unwrap_or(false),pin,lock};
    let fixtures=[
        (vec![r(0,3,60,None,None),r(1,4,75,None,None)],vec![false,false],true),
        (vec![r(0,3,60,None,None),r(1,4,76,None,None)],vec![false,false],false),
        (vec![r(0,3,60,Some(0),None),r(1,4,64,Some(0),None)],vec![false,false],false),
        (vec![r(0,3,60,Some(0),None),r(3,4,60,Some(0),None)],vec![false,false],true),
        (vec![r(0,3,60,Some(1),None),r(1,4,61,Some(4),None)],vec![false,false],false),
        (vec![r(0,3,60,Some(0),None),r(1,4,64,None,None)],vec![true,true],false),
        (vec![r(0,3,60,Some(4),None),r(1,4,64,None,None)],vec![true,true],true),
    ];
    for (r,h,expect) in fixtures{
        for screen in [false,true]{
            let (d,_,_)=candidate_status(&r,&h,screen);
            assert_eq!(d=="Feasible",expect);
        }
    }
}
fn cheap_panel(){
    fixed_pair_boundaries();
    let mut count=0;let mut false_proofs=0;let mut rejected=0;let mut full=0;let mut exact_lost=0;let mut low=[0;3];let mut rows=Vec::new();let mut old_trials=0u64;let mut new_trials=0u64;
    for (source,c,s) in samples(){
        let rs=as_rows(&s);let w=reference(c.attacks(),&s);
        for mask in 0..1usize<<rs.len(){
            let h=(0..rs.len()).map(|i|mask>>i&1!=0).collect::<Vec<_>>();
            if rs.iter().zip(&h).any(|(r,&h)|r.lock.is_some_and(|v|v!=h)){continue;}
            let f=feasible(c.attacks(),&h);
            let (a,_,_)=candidate_status(&rs,&h,false);
            let (b,_,reject)=candidate_status(&rs,&h,true);
            assert_eq!(a,b);assert_eq!(a=="Feasible",f);
            count+=1;rejected+=usize::from(reject);
            false_proofs+=usize::from(reject&&f);
        }
        let old=repair(&rs,panel_limits());let new=repair_cheap(&rs,panel_limits());
        assert_eq!((old.status,old.best.as_ref().map(|x|x.1.clone())),w);
        assert_eq!((new.status,new.best.as_ref().map(|x|x.1.clone())),w);
        assert!(new.used<=old.used);old_trials+=old.used;new_trials+=new.used;
        if let Some((_,h))=new.best.as_ref(){assert_eq!(replay(&c,h).len(),source.len());}
        let cap=Limits{transitions:old.used.max(1),..panel_limits()};
        let exact=repair_cheap(&rs,cap);
        if exact.status!=old.status{exact_lost+=1;}else{assert_eq!(exact.best.as_ref().map(|x|x.1.clone()),old.best.as_ref().map(|x|x.1.clone()));}
        for cap in [Limits{states:1,transitions:1,candidates:1,queue:1,indices:0},Limits{states:4,transitions:40,candidates:4,queue:2,indices:2},Limits{states:20,transitions:1000,candidates:8,queue:5,indices:4}]{
            let a=repair(&rs,cap);let b=repair_cheap(&rs,cap);let complete=|x:Status|matches!(x,Status::Preserved|Status::Optimal|Status::Infeasible);
            assert!(b.used<=cap.transitions && b.attempts<=cap.candidates && b.state_peak<=cap.states&&b.queue_peak<=cap.queue&&b.index_peak<=cap.indices);
            if complete(b.status){assert_eq!((b.status,b.best.as_ref().map(|x|x.1.clone())),w);}
            let j=match(complete(a.status),complete(b.status)){(false,true)=>0,(true,false)=>1,_=>2};low[j]+=1;
        }
        rows.push(rs);full+=1;
    }
    assert_eq!((count,rejected,false_proofs,full,exact_lost,low),(4426,2157,0,840,0,[5,0,2515]));
    println!("direct candidates {count} cheap proofs {rejected} false {false_proofs}; full {full}, exact cap loss {exact_lost}, low gain/loss/same {low:?}, charged trials {old_trials}→{new_trials}");
    fn perf(rows:&[Vec<Row>],lim:Limits,name:&str){
        let mut times=[Vec::new(),Vec::new()];
        let mut stats=[(0u64,0usize,0u64,0u64,0u64,0u64,0usize);2];
        for k in 0..9 {for mode in [k%2,1-k%2]{
            let start=std::time::Instant::now();let mut st=(0u64,0usize,0u64,0u64,0u64,0u64,0usize);
            for x in rows{
                let x=if mode==0{repair(std::hint::black_box(x),lim)}else{repair_cheap(std::hint::black_box(x),lim)};
                st.0+=x.used;st.1+=x.attempts;st.2+=x.candidate_work.rows;st.3+=x.candidate_work.pairs;st.4+=x.candidate_work.finger_pairs;st.5+=x.candidate_work.rejected;st.6+=usize::from(matches!(x.status,Status::Limit|Status::FeasibleUnproven));std::hint::black_box(x);
            }
            times[mode].push(start.elapsed().as_nanos());if k==0{stats[mode]=st;}else{assert_eq!(stats[mode],st);}
        }}
        for m in 0..2{times[m].sort_unstable();println!("{name} mode{m} median_us {:.3} trials/attempts/scan/pairs/predicates/rejected/unknown {:?}",times[m][4] as f64/1000.,stats[m]);}
    }
    if std::env::var_os("BCNO_CANDIDATE_BENCH").is_some(){perf(&rows,panel_limits(),"normal840");}
    let dense=fixtures::stress();
    for r in &dense{let a=repair(r,panel_limits());let b=repair_cheap(r,panel_limits());assert_eq!((a.status,a.best.as_ref().map(|x|x.1.clone())),(b.status,b.best.as_ref().map(|x|x.1.clone())));}
    if std::env::var_os("BCNO_CANDIDATE_BENCH").is_some(){perf(&dense,panel_limits(),"dense200");}
    let mut long=Vec::new();
    for n in [128,256,512,1024]{
        for _ in 0..5{
            let mut r=vec![Row{on:0,off:4,p:60,logit:-1.,baseline:false,pin:Some(0),lock:None},Row{on:1,off:4,p:64,logit:-2.,baseline:false,pin:Some(0),lock:None}];
            for i in 0..n{let on=4+i*2;r.push(Row{on,off:on+1,p:60,logit:-1.,baseline:false,pin:None,lock:Some(false)});}
            long.push(r);
        }
    }
    let lim=Limits{transitions:100_000,..panel_limits()};
    for r in &long{let a=repair(r,lim);let b=repair_cheap(r,lim);assert_eq!((a.status,a.best.as_ref().map(|x|x.1.clone())),(b.status,b.best.as_ref().map(|x|x.1.clone())));}
    if std::env::var_os("BCNO_CANDIDATE_BENCH").is_some(){perf(&long,lim,"long20");}
}

