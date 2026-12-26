//! Standalone cross-check: current repository BEM core, abstract constraints only.
//! Compiles directly with rustc (no Cargo dependencies or production output).
use super::*;
use super::fixtures::*;
use crate::bem;
use std::collections::BTreeMap;

fn clock()->bem::Clock{bem::Clock{divisions:480,changes:BTreeMap::new(),override_bpm:Some(120.)}}
fn path_valid(rows:&[ProofNote],fs:&[usize])->bool{
    if rows.len()!=fs.len(){return false;}
    for (i,(r,&f)) in rows.iter().zip(fs).enumerate(){
        if f>=5 || r.pin.is_some_and(|p|p as usize!=f){return false;}
        let v=row(r.on,r.off,r.p,0.,false);
        for (s,&g) in rows[..i].iter().zip(&fs[..i]){
            if !pair_ok(&row(s.on,s.off,s.p,0.,false),g as u8,&v,f as u8,false){return false;}
        }
    }
    true
}
fn brute_pins(rows:&[ProofNote])->bool{
    fn visit(rows:&[ProofNote],fs:&mut Vec<usize>)->bool {
        if fs.len()==rows.len(){return true;}
        for f in 0..5 {
            fs.push(f);
            let ok=path_valid(&rows[..fs.len()],fs)&&visit(rows,fs);
            fs.pop();
            if ok{return true;}
        }
        false
    }
    visit(rows,&mut Vec::new())
}
fn strict(rows:&[ProofNote])->Option<Vec<usize>> {
    let notes=rows.iter().map(|r|Note{p:r.p,on:r.on,off:r.off}).collect::<Vec<_>>();
    let pins=rows.iter().map(|r|r.pin.map(usize::from)).collect::<Vec<_>>();
    let mut budget=TransitionBudget{remaining:1_000_000};
    let proof=geometry(rows,100_000,&mut budget,span);
    match bem::solve_detailed(&notes,&pins,&clock(),None,bem::DEFAULT){
        Ok(p)=> {
            assert_eq!(proof.decision,Decision::Feasible);
            assert!(p.relaxed.is_empty() && path_valid(rows,&p.path));
            Some(p.path)
        }
        Err(bem::SearchFailure::NoFeasibleState{truncated:false,..})=>{
            assert_eq!(proof.decision,Decision::Infeasible);None
        }
        Err(e)=>panic!("unknown native result, not an infeasibility proof: {e:?}"),
    }
}
fn n(on:i32,off:i32,p:i32,pin:Option<u8>)->ProofNote{ProofNote{on,off,p,pin}}
fn fixed_hand_panel(){
    let mut rng=Lcg(21625);
    let mut checked=0;
    let mut feasible_count=0;
    let mut check=|rows:&[ProofNote]|{
        let native=strict(rows);
        assert_eq!(native.is_some(),brute_pins(rows));
        checked+=1;feasible_count+=usize::from(native.is_some());
    };
    check(&[]);
    for left in [false,true]{
        for _ in 0..1000{
            let mut rows=Vec::new();
            for _ in 0..(1+rng.pick(6)){
                let on=rng.pick(8) as i32;
                let off=on+1+rng.pick(4) as i32;
                let raw=match rng.pick(5){0=>21,1=>108,_=>43+rng.pick(37) as i32};
                let p=if left{124-raw}else{raw};
                let v=rng.pick(8);
                rows.push(n(on,off,p,if v<5{Some(v as u8)}else{None}));
            }
            rows.sort_by_key(|r|(r.on,r.p));
            // This adapter rejects overlapping duplicate physical keys before
            // either solver; the core's caller normalizes such cases separately.
            if rows.iter().enumerate().any(|(i,r)|rows[..i].iter().any(|s|s.p==r.p&&s.off>r.on)){continue;}
            check(&rows);
        }
    }
    for p in [16,21,60,103,108]{
        for f in 0..5 {
            check(&[n(0,1,p,Some(f)),n(1,2,p,Some(f))]);
            check(&[n(0,2,p,Some(f))]);
        }
    }
    for i in 0..5{
        for j in 0..5{
            for d in 1..=20{check(&[n(0,2,60,Some(i)),n(1,3,60+d,Some(j))]);}
        }
    }
    assert_eq!((checked,feasible_count),(2292,779));
    println!("native fixed-hand parity: {checked} constraints, {feasible_count} feasible, {} infeasible, 0 unknown",checked-feasible_count);
}
fn replay_stress(){
    let mut count=[0;3];
    let mut slices=0;let mut bindings=0;
    for (case,rows) in stress().into_iter().enumerate(){
        let result=repair(&rows,limits());caps(&result,limits());
        let (want,h)=brute_integer(&rows);
        assert_eq!((result.status,result.best.as_ref().map(|x|x.1.clone())),(want,h));
        let Some((_,hands))=result.best else {assert_eq!(result.status,Status::Infeasible);count[2]+=1;continue;};
        if result.status==Status::Preserved{
            assert!(hands.iter().zip(&rows).all(|(&h,r)|h==r.baseline));count[0]+=1;
        }else{assert_eq!(result.status,Status::Optimal);count[1]+=1;}
        let ids:Vec<_>=(0..rows.len()).map(|i|100000+(i*7919+case*101)%100000).collect();
        let mut returned=BTreeMap::new();
        for left in [false,true]{
            let mut selected=rows.iter().zip(&hands).zip(&ids).enumerate().filter_map(|(i,((r,&h),&id))|{
                (h==left).then_some((n(r.on,r.off,if left{124-r.p}else{r.p},None),id,i))
            }).collect::<Vec<_>>();
            selected.sort_by_key(|x|(x.0.on,x.0.p));
            let proof=selected.iter().map(|x|x.0).collect::<Vec<_>>();
            let fingers=strict(&proof).expect("geometry witness needs strict native replay");
            assert_eq!(fingers.len(),selected.len());
            for ((q,id,i),f) in selected.into_iter().zip(fingers){
                let r=rows[i];
                assert_eq!((q.on,q.off,if left{124-q.p}else{q.p}),(r.on,r.off,r.p));
                assert_eq!(hands[i],left);
                assert!(returned.insert(id,(left,f)).is_none());
            }
            slices+=1;
        }
        assert_eq!(returned.len(),ids.len());
        for (i,id) in ids.iter().enumerate(){assert_eq!(returned[id].0,hands[i]);}
        bindings+=returned.len();
    }
    assert_eq!(count,[73,125,2]);assert_eq!(slices,396);assert_eq!(bindings,1198);
    println!("native replay: preserved {}, repaired {}, geometry infeasible {}, strict slices {slices}, unique synthetic ID bindings {bindings}",count[0],count[1],count[2]);
}
pub(super) fn run(){
    fixed_hand_panel();replay_stress();
}
