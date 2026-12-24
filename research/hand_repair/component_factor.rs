//! Optional research-test comparison: interval-component factorization of geometry-only repair.
use super::{core::{self, Limits, Row, Status}, geometry::{Decision, ProofNote, TransitionBudget}, hand_loss::Loss};
use std::{time::Instant, hint::black_box};
#[derive(Debug)]
struct R { status:Status, best:Option<(Loss,Vec<bool>)>, used:u64, attempts:usize, peak:usize, queue:usize, indices:usize, direct:usize }
fn old(rows:&[Row],lim:Limits)->R {
 let r=core::repair(rows,lim);R{status:r.status,best:r.best,used:r.used,attempts:r.attempts,peak:r.state_peak,queue:r.queue_peak,indices:r.index_peak,direct:0}
}
fn total(rows:&[Row],hands:&[bool])->Loss {
 rows.iter().zip(hands).filter(|(r,h)|(r.logit>0.)!=**h).fold(Loss::ZERO,|a,(r,_)|a.checked_add(Loss::from_f32(r.logit).unwrap()).unwrap())
}
fn groups(rows:&[Row])->Vec<std::ops::Range<usize>> {
 let mut ranges=vec![];let mut start=0;let mut end=-1;
 for (i,r) in rows.iter().enumerate() {
  if i>0 && r.on>=end {ranges.push(start..i); start=i;end=-1;}
  end=end.max(r.off);
 }
 if !rows.is_empty(){ranges.push(start..rows.len());}
 ranges
}
fn factor(rows:&[Row],lim:Limits)->R {
 if !core::validate(rows,lim) {return old(rows,lim);}
 let ranges=groups(rows);
 if ranges.len()<2{return old(rows,lim);}
 let mut o=R{status:Status::Invalid,best:None,used:0,attempts:1,peak:0,queue:0,indices:0,direct:0};
 let mut budget=TransitionBudget{remaining:lim.transitions};
 let mut buf:[Vec<ProofNote>;2]=[vec![],vec![]];
 let baseline=rows.iter().map(|r|r.baseline).collect::<Vec<_>>();
 let d=core::check(rows,&baseline,&mut buf,lim,&mut budget,&mut o.peak,None);
 o.used=lim.transitions-budget.remaining;
 match d {
  Decision::Feasible=>{o.status=Status::Preserved;o.best=Some((total(rows,&baseline),baseline));return o},
  Decision::Infeasible=>{},
  Decision::Allocation=>{o.status=Status::Allocation;return o},
  Decision::InvalidInput=>return o,
  _=>{o.status=Status::Limit;return o}
 }
 let mut all=Vec::with_capacity(rows.len());let mut loss=Loss::ZERO;
 for range in ranges {
  if o.used==lim.transitions||o.attempts>=lim.candidates{o.status=Status::Limit;return o;}
  let mut component=rows[range].to_vec();
  // For geometry-only optimum, prefer raw exactly; ties at zero prefer false.
  // Raw+locks is the lex-smallest minimum loss vector before geometry.
  for r in &mut component {r.baseline=r.lock.unwrap_or(r.logit>0.);}
  // Direct certificate only when no raw-assigned hand has concurrent holds.
  // Count the raw assignment as one candidate, but not nonexistent DP trials.
  let mut end=[-1;2];
  let independent=component.iter().all(|r|{
    let h=usize::from(r.baseline); if end[h]>r.on {return false} end[h]=r.off;true
  });
  if independent{
   o.attempts+=1;o.direct+=1;
   let h=component.iter().map(|r|r.baseline).collect::<Vec<_>>();
   loss=loss.checked_add(total(&component,&h)).unwrap();all.extend(h);
   continue
  }
  let local=old(&component,Limits{transitions:lim.transitions-o.used,candidates:lim.candidates-o.attempts,..lim});
  o.used+=local.used;o.attempts+=local.attempts;
  o.peak=o.peak.max(local.peak);o.queue=o.queue.max(local.queue);o.indices=o.indices.max(local.indices);
  match local.status {
   Status::Preserved|Status::Optimal=>{let (cost,hands)=local.best.unwrap();loss=loss.checked_add(cost).unwrap();all.extend(hands);},
   Status::Infeasible=>{o.status=Status::Infeasible;return o},
   Status::Allocation=>{o.status=Status::Allocation;return o},
   Status::Invalid=>return o,
   _=>{o.status=Status::Limit;return o}
  }
 }
 assert_eq!(all.len(),rows.len());
 o.status=Status::Optimal;o.best=Some((loss,all));o
}
fn hand_possible(rows:&[Row],hands:&[bool])->bool {
 fn rec(v:&[ProofNote],i:usize,prev:&mut Vec<usize>)->bool {
  if i==v.len(){return true;}
  for f in 0..5 {
   if v[i].pin.is_some_and(|p|p as usize!=f){continue;}
   let ok=(0..i).all(|j|{
    if v[j].off<=v[i].on{return true}
    let g=prev[j]; if g==f{return false}
    if g<f {core::span(g,f,v[i].p-v[j].p)}else{ core::span(f,g,v[j].p-v[i].p)}
   });
   if ok{prev.push(f);if rec(v,i+1,prev){return true};prev.pop();}
  }
  false
 }
 for left in [false,true]{
  let mut v=rows.iter().zip(hands).filter(|(_,h)|**h==left).map(|(r,_)|ProofNote{on:r.on,off:r.off,p:if left{124-r.p}else{r.p},pin:r.pin}).collect::<Vec<_>>();
  v.sort_by_key(|n|(n.on,n.p)); if !rec(&v,0,&mut vec![]){return false}
 }
 true
}
fn oracle(rows:&[Row])->(Status,Option<(Loss,Vec<bool>)>) {
 let baseline=rows.iter().map(|r|r.baseline).collect::<Vec<_>>();
 if hand_possible(rows,&baseline){return (Status::Preserved,Some((total(rows,&baseline),baseline)))}
 let mut best=None;
 for m in 0..1usize<<rows.len() {
  let h=(0..rows.len()).map(|i|m>>i&1!=0).collect::<Vec<_>>();
  if rows.iter().zip(&h).any(|(r,s)|r.lock.is_some_and(|l|l!=*s))||!hand_possible(rows,&h){continue;}
  let item=(total(rows,&h),h);if best.as_ref().is_none_or(|x|&item<x){best=Some(item)}
 }
 (if best.is_some(){Status::Optimal}else{Status::Infeasible},best)
}
fn lim()->Limits {Limits{states:1000,transitions:1_000_000,candidates:4096,queue:8192,indices:500_000}}
fn make_panel()->Vec<Vec<Row>> {
 let mut state=0x73118ab2u32;
 let mut rand=|n:u32|{state=state.wrapping_mul(1664525).wrapping_add(1013904223);(state>>11)%n};
 let mut out=vec![];
 for k in 0..360{
  let mut rows=vec![];
  for i in 0..(2+rand(7)){
   let on=(if k%3==0 {i/2*6+rand(2)}else{rand(12)}) as i32;
   let p=48+rand(37) as i32;
   let off=on+1+rand(3) as i32;
   let logit=[-2.,-1.,-0.,0.,f32::from_bits(1),1.,2.][rand(7) as usize];
   let baseline=rand(2)==0;let lock=(rand(5)==0).then_some(baseline);let pin=(rand(2)==0).then(||rand(5) as u8);
   rows.push(Row{on,off,p,logit,baseline,pin,lock});
  }
  rows.sort_by_key(|r|(r.on,r.p));
  if core::validate(&rows,lim()){out.push(rows)}
 }
 out
}
fn conflict_blocks(n:usize)->Vec<Row> {
 // Structural repeated constraint components from the existing hand-repair
 // test shape (two overlapping intervals pinned to distinct-hand use).
 let mut rows=vec![];
 for i in 0..n as i32{
  let on=i*4;
  rows.push(Row{on,off:on+3,p:60,logit:-1.,baseline:false,pin:Some(0),lock:None});
  rows.push(Row{on:on+1,off:on+3,p:65,logit:-1.,baseline:false,pin:Some(0),lock:None});
 }
 rows
}
fn exact(r:&R)->bool {matches!(r.status,Status::Preserved|Status::Optimal|Status::Infeasible)}
fn check_budget(r:&R,l:Limits){
 assert!(r.used<=l.transitions);assert!(r.attempts<=l.candidates);
 assert!(r.peak<=l.states);assert!(r.queue<=l.queue);assert!(r.indices<=l.indices);
}
#[test]
fn differential() {
 let panel=make_panel();
 let mut high=[0;3];let mut outcome=[0;4];let mut total_old=0;let mut total_new=0;
 for rows in &panel{
  let want=oracle(rows);let a=old(rows,lim());let b=factor(rows,lim());
  assert_eq!((a.status,a.best.as_ref()),(want.0,want.1.as_ref()),"old");assert_eq!((b.status,b.best.as_ref()),(want.0,want.1.as_ref()),"factor");
  high[match want.0{Status::Preserved=>0,Status::Optimal=>1,_=>2}]+=1;
  for cand in [2,8,64,4096]{for cap in [5,31,100,500,2000]{
   let l=Limits{transitions:cap,candidates:cand,..lim()};
   let a=old(rows,l);let b=factor(rows,l);check_budget(&a,l);check_budget(&b,l);
   if exact(&a){assert_eq!((a.status,a.best.as_ref()),(want.0,want.1.as_ref()))}
   if exact(&b){assert_eq!((b.status,b.best.as_ref()),(want.0,want.1.as_ref()))}
   assert!(b.best.is_none() || exact(&b) || groups(rows).len()<2);
   let idx=match (exact(&a),exact(&b)){(false,false)=>0,(true,false)=>1,(false,true)=>2,(true,true)=>3};outcome[idx]+=1;
   total_old+=a.used;total_new+=b.used;
  }}
 }
 assert_eq!(panel.len(),340);assert_eq!(high,[175,146,19]);
 assert_eq!(outcome,[2343,24,329,4104]);assert_eq!((total_old,total_new),(266341,152487));
 println!("panel={} high(preserved,opt,inf)={high:?} paired=[both_unknown,old_only,new_only,both_exact]={outcome:?} total_checked_old_new={total_old},{total_new}",panel.len());
}
#[test]
fn stress() {
 for n in [1,2,4,8,16,32,64] {
  let rows=conflict_blocks(n);let l=lim();let a=old(&rows,l);let b=factor(&rows,l);
  check_budget(&a,l);check_budget(&b,l);
  assert_eq!(b.status,Status::Optimal);
  let (loss,h)=b.best.as_ref().unwrap();assert!(hand_possible(&rows,h));
  assert_eq!(*loss,total(&rows,h));assert_eq!(h.iter().filter(|x|**x).count(),n);
  if n<=4{assert_eq!((&a.status,&a.best),(&b.status,&b.best));}else{assert_eq!(a.status,Status::Limit);assert_eq!(a.attempts,4096);}
  assert_eq!(b.attempts,if n==1{4}else{4*n+1});
  let mut ts=[vec![],vec![]];
  for i in 0..7 {for j in [i%2,1-i%2]{let t=Instant::now(); if j==0{black_box(old(black_box(&rows),l));}else{black_box(factor(black_box(&rows),l));}ts[j].push(t.elapsed().as_micros());}}
  for v in &mut ts{v.sort_unstable();}
  println!("blocks={n} old={:?}/{} /{} new={:?}/{} /{} time_us={}/{} peak={}/{} queue={}/{} direct={}",a.status,a.attempts,a.used,b.status,b.attempts,b.used,ts[0][3],ts[1][3],a.peak,b.peak,a.queue,b.queue,b.direct);
 }
}

#[test]
#[ignore = "optional timing and process RSS benchmark"]
fn separated_rss_benchmark(){
 let mode=std::env::var("BCNO_ABSTRACT_FACTOR_RSS").unwrap();
 let f=if mode=="old"{old}else if mode=="factor"{factor}else{panic!("mode")};
 for n in [64,128,512]{
  let rows=conflict_blocks(n);let l=lim();let mut elapsed=vec![];let mut last=None;
  for _ in 0..9{
   let t=Instant::now();let r=f(black_box(&rows),l);elapsed.push(t.elapsed().as_micros());check_budget(&r,l);last=Some(r);
  }
  elapsed.sort_unstable();let r=last.unwrap();
  println!("mode={mode} blocks={n} status={:?} attempts={} transitions={} median_us={} queue={} index={} state={}",r.status,r.attempts,r.used,elapsed[4],r.queue,r.indices,r.peak);
 }
}

#[test]
fn same_cap_regression_is_preserved(){
 let panel=make_panel();let rows=&panel[42];
 assert_eq!(rows.len(),5);assert_eq!(groups(rows).len(),3);
 let l=Limits{transitions:31,candidates:2,..lim()};
 let a=old(rows,l);let b=factor(rows,l);check_budget(&a,l);check_budget(&b,l);
 assert_eq!((a.status,a.used,a.attempts),(Status::Optimal,19,2));
 assert_eq!((b.status,b.used,b.attempts),(Status::Limit,6,2));
 assert!(b.best.is_none());
}
