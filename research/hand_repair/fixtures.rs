use super::*;

pub(super) fn pair_ok(r:&Row,f:u8,s:&Row,g:u8,left:bool)->bool {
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
pub(super) fn feasible(rows:&[Row],h:&[bool])->bool {
    [false,true].into_iter().all(|left| {
        let selected:Vec<_>=rows.iter().zip(h).filter_map(|(r,&v)|(v==left).then_some(r)).collect();
        one_hand(&selected,left)
    })
}
pub(super) fn brute_integer(rows:&[Row])->(Status,Option<Vec<bool>>) {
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
pub(super) fn limits()->Limits {Limits{states:1000, transitions:20_000, candidates:256, queue:1000, indices:100_000}}
pub(super) fn caps(r:&Report,l:Limits) {
    assert!(r.used<=l.transitions && r.attempts<=l.candidates && r.state_peak<=l.states && r.queue_peak<=l.queue && r.index_peak<=l.indices);
}
pub(super) fn row(on:i32,off:i32,p:i32,v:f32,baseline:bool)->Row {Row{on,off,p,logit:v,baseline,pin:None,lock:None}}
pub(super) struct Lcg(pub(super) u32);
impl Lcg {pub(super) fn pick(&mut self,n:u32)->u32{self.0=self.0.wrapping_mul(1664525).wrapping_add(1013904223);self.0%n}}
pub(super) fn baseline(rows:&mut [Row]) {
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

pub(super) fn stress()->Vec<Vec<Row>> {
    let mut rng=Lcg(214);let mut all=Vec::new();
    for _ in 0..200{
        let n=(5+rng.pick(3)) as usize;let mut rows=Vec::<Row>::new();
        while rows.len()<n {
            let p=48+rng.pick(30) as i32;
            if rows.iter().any(|r|r.p==p){continue;}
            let on=rng.pick(2) as i32;let off=on+2+rng.pick(3) as i32;
            let positive=rng.pick(4)==0;let v=(1+rng.pick(5)) as f32*if positive{1.0}else{-1.0};
            rows.push(row(on,off,p,v,false));
        }
        rows.sort_by_key(|r|(r.on,r.p));baseline(&mut rows);all.push(rows);
    }
    all
}
