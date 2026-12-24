use super::*;
use super::fixtures::*;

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
    let mut count=[0;3];
    for rows in stress(){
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
