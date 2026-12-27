// SPDX-License-Identifier: Apache-2.0
// Portable replay of classical control probabilities. It has no quantum
// data path and cannot judge correctness. Reuses the engine's own RNG code.
// This adaptation also emits per-gate charges in original order.
#[path="../../../00-alphaevolve-arena/research/sota_repos/manwithacat-kickmix-engine/src/rng.rs"]
mod sampler;
use std::io::{BufRead,BufReader};
use std::fs::File;
type Lanes = [u64;4];
#[derive(Clone,Copy)]
struct Op { kind:u8, out:usize, cond:usize }
fn bit(s:&str)->usize{1+s.strip_prefix("b").unwrap().parse::<usize>().unwrap()}
fn read(path:&str) -> Vec<Op> {
    let mut ops=vec![];
    for line in BufReader::new(File::open(path).unwrap()).lines(){
        let line=line.unwrap();
        let x:Vec<_>=line.split_ascii_whitespace().collect();
        if x.is_empty(){continue}
        let mut op=Op{kind:0,out:0,cond:0};
        match x[0] {
            "R"=>op.kind=1,
            "HMR"=>{op.kind=2;op.out=bit(x[2]);},
            "PUSH_CONDITION"=>{op.kind=3;op.cond=bit(x.last().unwrap());},
            "POP_CONDITION"=>op.kind=4,
            "BIT_STORE0"|"BIT_STORE1"|"BIT_INVERT"=>{op.kind=match x[0]{"BIT_STORE0"=>5,"BIT_STORE1"=>6,_=>7};op.out=bit(x[1]);},
            "CCX"=>op.kind=8,"CCZ"=>op.kind=9,"CSWAP"=>op.kind=10,
            _=>panic!("unsupported {}",line)
        }
        if x.len()>=3 && x[x.len()-2]=="if" {op.cond=bit(x.last().unwrap());}
        ops.push(op);
    }
    ops
}
fn main(){
    let args:Vec<_>=std::env::args().skip(1).collect();
    let seeds=std::fs::read(&args[0]).unwrap();
    let stages:Vec<_>=args[1..].iter().map(|p|read(p)).collect();
    let mut cost=vec![[0u64;3];stages.len()];
    let mut detail:Vec<Vec<u64>>=stages.iter().map(|p|vec![0;p.iter().filter(|v|v.kind>=8).count()]).collect();
    assert_eq!(seeds.len()%32,0);
    let mut b=vec![[0u64;4];125000];
    for key in seeds.chunks_exact(32) {
        let mut seq=[0u32;8];
        for (i,d) in key.chunks_exact(4).enumerate(){seq[i]=u32::from_le_bytes(d.try_into().unwrap());}
        let mut rng=sampler::ChaCha8::new(sampler::derive_keys(&seq,1)[0]);
        b.fill([0;4]);
        b[0]=[u64::MAX;4];
        let mut stack:Vec<Lanes>=vec![];
        let mut mask=b[0];
        for (stage,program) in stages.iter().enumerate(){
            let mut gate=0;
            for &op in program {
                match op.kind {
                    1=>{let _=rng.next();continue},
                    4=>{mask=stack.pop().unwrap();continue},
                    _=>{}
                }
                let cond=b[op.cond];
                let lane:Lanes=std::array::from_fn(|j|mask[j]&cond[j]);
                match op.kind {
                    2=>{let r=rng.next();for j in 0..4{let t=&mut b[op.out][j];*t=(*t&!lane[j])^(r[j]&lane[j]);}},
                    3=>{stack.push(mask);mask=lane;},
                    5=>for j in 0..4{b[op.out][j]&=!lane[j]},
                    6=>for j in 0..4{b[op.out][j]|=lane[j]},
                    7=>for j in 0..4{b[op.out][j]^=lane[j]},
                    8..=10=>{
                        let hit=lane.iter().map(|w|w.count_ones() as u64).sum::<u64>();
                        cost[stage][(op.kind-8) as usize]+=hit;
                        detail[stage][gate]+=hit;
                        gate+=1;
                    },
                    _=>unreachable!()
                }
            }
            assert!(stack.is_empty());
            assert_eq!(gate,detail[stage].len());
        }
    }
    for [x,y,z] in cost{println!("{} {} {}",x,y,z);}
    if let Some(path)=std::env::var_os("DQI_STAGE_EVENTS"){
        // A vector of vectors of unsigned integers is already valid JSON.
        std::fs::write(path,format!("{:?}",detail)).unwrap();
    }
}

