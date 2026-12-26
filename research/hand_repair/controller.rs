//! Private geometry-only joint hand repair research. Not native strict replay.
#[path = "../../src/bem/hand_repair/hand_loss.rs"]
mod hand_loss;
#[path = "../../src/bem/hand_repair/geometry.rs"]
mod geometry;
mod fixtures;
#[path = "../../src/bem/hand_repair/adapter.rs"]
mod adapter;
#[path = "../../src/bem/hand_repair/preflight.rs"]
mod preflight;
#[path = "../../src/bem/hand_repair/candidate_cheap.rs"]
mod candidate_cheap;
#[cfg(not(test))]
mod locked_replay;
#[cfg(not(test))]
#[allow(dead_code)]
#[path = "../../src/bem/mod.rs"]
mod bem;
#[cfg(not(test))]
mod native_replay;
#[cfg(not(test))]
include!("source_shim.rs");
#[path = "../../src/bem/hand_repair/core.rs"]
mod core;
use self::core::*;
use geometry::ProofNote;
#[cfg(not(test))]
use geometry::{geometry, Decision, TransitionBudget};

#[cfg(test)]
mod tests;

#[cfg(not(test))]
fn main(){native_replay::run();locked_replay::run();}

#[cfg(not(test))]
fn candidate_status(rows:&[Row],hands:&[bool],screen:bool)->(String,u64,bool){
    let mut buf=[Vec::with_capacity(rows.len()),Vec::with_capacity(rows.len())];
    let lim=Limits{states:100_000,transitions:1_000_000,candidates:1,queue:1,indices:1};
    let mut budget=TransitionBudget{remaining:lim.transitions};let mut peak=0;
    let mut work=candidate_cheap::Work::default();
    let d=check(rows,hands,&mut buf,lim,&mut budget,&mut peak,if screen{Some(&mut work)}else{None});
    (format!("{d:?}"),lim.transitions-budget.remaining,work.rejected>0)
}

#[cfg(test)]
mod component_factor;
