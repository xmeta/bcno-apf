use super::*;

fn pair_ok(r:&Row,f:u8,s:&Row,g:u8,left:bool)->bool {
    if r.on>=s.off || s.on>=r.off {return true;}
    let delta=(s.p-r.p)*if left {-1}else{1};
    if delta*(i32::from(g)-i32::from(f))<=0 {return false;}
    let pair=(f.min(g),f.max(g));
    let max=match pair {(0,1)=>10,(0,2)=>12,(0,3)=>14,(0,4)=>15,(1,2)=>5,(1,3)=>7,(1,4)=>10,(2,3)=>4,(2,4)=>7,(3,4)=>5,_=>0};
    delta.abs()<=max && (pair!=(1,4)||delta.abs()>=2)
}
fn one_hand(rows:&[&Row],left:bool)->bool {
    fn search(rows:&[&Row],left:bool,path:&mut Vec<u8>)->bool {
        if path.len()==rows.len() {return true;}
        let i=path.len();
        for f in 0..5 {
            if path.iter().enumerate().all(|(j,&g)|pair_ok(rows[j],g,rows[i],f,left)) {
                path.push(f);
                let ok=search(rows,left,path);
                path.pop();
                if ok {return true;}
            }
        }
        false
    }
    search(rows,left,&mut Vec::new())
}
fn feasible(rows:&[Row],h:&[bool])->bool {
    [false,true].into_iter().all(|left| {
        let selected:Vec<_>=rows.iter().zip(h).filter_map(|(r,&v)|(v==left).then_some(r)).collect();
        one_hand(&selected,left)
    })
}
fn brute_integer(rows:&[Row])->(Status,Option<Vec<bool>>) {
    let base=rows.iter().map(|r|r.baseline).collect::<Vec<_>>();
    if feasible(rows,&base) {return (Status::Preserved,Some(base));}
    let best=(0..1usize<<rows.len()).filter_map(|m|{
        let h=(0..rows.len()).map(|i|m>>i&1!=0).collect::<Vec<_>>();
        if !feasible(rows,&h){return None;}
        let cost=rows.iter().zip(&h).filter(|(r,b)|**b!=(r.logit>0.0)).map(|(r,_)|r.logit.abs() as u32).sum::<u32>();
        Some((cost,h))
    }).min();
    match best {Some((_,h))=>(Status::Optimal,Some(h)),None=>(Status::Infeasible,None)}
}
fn limits()->Limits {Limits{states:1000, transitions:20_000, candidates:256, queue:1000, indices:100_000}}
fn caps(r:&Report,l:Limits) {
    assert!(r.used<=l.transitions && r.attempts<=l.candidates && r.state_peak<=l.states && r.queue_peak<=l.queue && r.index_peak<=l.indices);
}
fn row(on:i32,off:i32,p:i32,v:f32,baseline:bool)->Row {Row{on,off,p,logit:v,baseline}}
struct Lcg(u32);
impl Lcg {fn pick(&mut self,n:u32)->u32{self.0=self.0.wrapping_mul(1664525).wrapping_add(1013904223);self.0%n}}
fn baseline(rows:&mut [Row]) {
    for r in rows.iter_mut(){r.baseline=r.logit>0.0;}
    let mut i=0;
    while i<rows.len() {
        let mut j=i+1;while j<rows.len() && rows[j].on==rows[i].on{j+=1;}
        let n=j-i;
        if n<=10 {
            let fits=|m:usize|[0,1].into_iter().all(|side|{
                let p:Vec<_>=(0..n).filter(|k|m>>k&1==side).map(|k|rows[i+k].p).collect();
                p.len()<=5 && (p.is_empty()||p[p.len()-1]-p[0]<=15)
            });
            let mask=(0..n).filter(|k|rows[i+*k].baseline).fold(0usize,|m,k|m|1<<k);
            if !fits(mask) {
                let best=(0..1usize<<n).filter(|m|fits(*m)).map(|m|{
                    let gain=(0..n).map(|k|if m>>k&1!=0{rows[i+k].logit as i32}else{-(rows[i+k].logit as i32)}).sum::<i32>();
                    (gain,m)
                }).max();
                if let Some((_,m))=best{for k in 0..n{rows[i+k].baseline=m>>k&1!=0;}}
            }
        }
        i=j;
    }
}
#[test]
fn small_full_hand_and_finger_enumeration() {
    let mut rng=Lcg(215);let mut checked=0;
    for _ in 0..240 {
        let mut rows=Vec::new();
        for _ in 0..(1+rng.pick(4)){
            let on=rng.pick(4) as i32;let off=on+1+rng.pick(3) as i32;let p=40+rng.pick(28) as i32;let v=rng.pick(11) as i32-5;
            rows.push(row(on,off,p,v as f32,false));
        }
        rows.sort_by_key(|r|(r.on,r.p));
        if !validate(&rows,limits()){continue;}
        baseline(&mut rows);
        let (want,h)=brute_integer(&rows);
        let r=repair(&rows,limits());
        assert_eq!((r.status,r.best.as_ref().map(|x|x.1.clone())),(want,h.clone()));
        caps(&r,limits());
        for l in [
            Limits{states:1,transitions:1,candidates:1,queue:1,indices:0},
            Limits{states:4,transitions:200,candidates:8,queue:2,indices:3},
            Limits{states:20,transitions:50,candidates:100,queue:10,indices:8},
            Limits{indices:0,..limits()},Limits{queue:1,..limits()},Limits{candidates:1,..limits()},
        ]{
            let v=repair(&rows,l);caps(&v,l);
            if let Some((_,p))=v.best.as_ref(){assert!(feasible(&rows,p));}
            match v.status{
                Status::Preserved|Status::Optimal|Status::Infeasible=>assert_eq!((v.status,v.best.map(|x|x.1)),(want,h.clone())),
                Status::Limit|Status::FeasibleUnproven=>{},
                _=>panic!("unexpected result {:?}",v),
            }
        }
        checked+=1;
    }
    assert_eq!(checked,164);
}
#[test]
fn two_hundred_stress_cases_with_existing_attack_baseline(){
    let mut rng=Lcg(214);let mut count=[0;3];
    for _ in 0..200{
        let n=(5+rng.pick(3)) as usize;let mut rows=Vec::<Row>::new();
        while rows.len()<n {
            let p=48+rng.pick(30) as i32;
            if rows.iter().any(|r|r.p==p){continue;}
            let on=rng.pick(2) as i32;let off=on+2+rng.pick(3) as i32;
            let positive=rng.pick(4)==0;let v=(1+rng.pick(5)) as f32*if positive{1.0}else{-1.0};
            rows.push(row(on,off,p,v,false));
        }
        rows.sort_by_key(|r|(r.on,r.p));baseline(&mut rows);
        let r=repair(&rows,limits());caps(&r,limits());
        let (s,h)=brute_integer(&rows);
        assert_eq!((r.status,r.best.map(|x|x.1)),(s,h));
        match s {Status::Preserved=>count[0]+=1,Status::Optimal=>count[1]+=1,Status::Infeasible=>count[2]+=1,_=>unreachable!()}
    }
    assert_eq!(count,[73,125,2]);
}
#[test]
fn equal_cost_subnormal_and_resource_limits(){
    let tied=[row(0,2,48,0.0,false),row(0,2,64,-0.0,false)];
    let high=repair(&tied,limits());assert_eq!(high.status,Status::Optimal);assert_eq!(high.best.unwrap().1,vec![false,true]);
    let mut seen=0;
    for c in 1..8{for q in 1..5{for i in 0..7 {
        let l=Limits{candidates:c,queue:q,indices:i,..limits()};
        let x=repair(&tied,l);caps(&x,l);
        match x.status{
            Status::Optimal=>assert_eq!(x.best.unwrap().1,vec![false,true]),
            Status::FeasibleUnproven=>{seen+=1;assert!(feasible(&tied,&x.best.unwrap().1));},
            Status::Limit=>assert!(x.best.is_none()),_=>panic!("{x:?}"),
        }
    }}}
    assert!(seen>0);
    // Largest finite magnitude dominates a distinct minimum subnormal.
    // One simultaneous pair must separate; unrelated last row should retain its preferred hand.
    let tiny=f32::from_bits(1);
    let r=[row(0,2,48,f32::MAX,true),row(0,2,64,f32::MAX,true),row(2,3,60,tiny,true)];
    let x=repair(&r,limits());assert_eq!(x.status,Status::Optimal);assert_eq!(x.best.unwrap().1,vec![false,true,true]);
}
#[test]
fn true_infeasible_vs_budget_and_invalid(){
    let r:Vec<_>=(0..11).map(|i|row(0,2,48+i,0.0,false)).collect();
    let large=Limits{states:1000,transitions:1_000_000,candidates:4096,queue:5000,indices:100_000};
    assert_eq!(repair(&r,large).status,Status::Infeasible);
    let small=Limits{transitions:900,candidates:6,..large};assert_eq!(repair(&r,small).status,Status::Limit);
    let empty=repair(&[],limits());assert_eq!(empty.status,Status::Preserved);assert_eq!(empty.best.unwrap().1,Vec::<bool>::new());
    for bad in[
        vec![row(0,1,20,0.0,false)],vec![row(0,1,109,0.0,false)],vec![row(1,1,60,0.0,false)],
        vec![row(0,2,60,0.0,false),row(1,3,60,0.0,true)],
        vec![row(1,2,60,0.0,false),row(0,1,62,0.0,true)],
        vec![row(0,1,60,f32::NAN,false)],vec![row(0,1,60,f32::INFINITY,false)],
    ]{let x=repair(&bad,limits());assert_eq!(x.status,Status::Invalid);assert_eq!(x.attempts,0);assert_eq!(x.used,0);assert!(x.best.is_none());}
    for l in[Limits{states:0,..limits()},Limits{states:100001,..limits()},Limits{transitions:0,..limits()},Limits{transitions:100000001,..limits()},Limits{candidates:0,..limits()},Limits{candidates:100001,..limits()},Limits{queue:0,..limits()},Limits{queue:100001,..limits()},Limits{indices:5000001,..limits()}]{assert_eq!(repair(&[],l).status,Status::Invalid);}
}
