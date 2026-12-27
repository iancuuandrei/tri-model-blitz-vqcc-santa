use referee::{Coverage, Inst, MAX_OPS, Op, Program, Puzzle, REGISTERS, evaluate};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Expr(pub Op, pub u64, pub u64);
impl Expr {
    pub fn value(self, limit: u64) -> Option<u64> {
        evaluate(self.0, self.1, self.2, limit)
    }
}
#[derive(Clone, Copy)]
struct Node {
    val: u64,
    deps: Option<(Op, usize, usize)>,
}
/// SSA node ids are stable. Value numbering also collapses distinct expressions
/// yielding the same integer. Keep the first physical definition for each input.
#[derive(Clone)]
pub(crate) struct Dag<'a> {
    pub p: &'a Puzzle,
    pub mode: Coverage,
    nodes: Vec<Node>,
    ids: HashMap<u64, usize>,
    writes: HashMap<u64, usize>,
}

impl<'a> Dag<'a> {
    pub fn new(p: &'a Puzzle, mode: Coverage) -> Self {
        let mut dag = Self {
            p,
            mode,
            nodes: vec![],
            ids: HashMap::new(),
            writes: HashMap::new(),
        };
        for &val in &p.starting_values {
            dag.ids.entry(val).or_insert(dag.nodes.len());
            dag.nodes.push(Node { val, deps: None });
        }
        dag
    }
    pub fn has(&self, val: u64) -> bool {
        self.ids.contains_key(&val)
    }
    pub fn values(&self) -> impl DoubleEndedIterator<Item = u64> + '_ {
        self.nodes.iter().map(|n| n.val)
    }
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn expressions(&self) -> Vec<(u64, Expr)> {
        self.nodes
            .iter()
            .filter_map(|n| {
                let (op, a, b) = n.deps?;
                Some((n.val, Expr(op, self.nodes[a].val, self.nodes[b].val)))
            })
            .collect()
    }
    pub fn push(&mut self, e: Expr) -> Option<u64> {
        let v = e.value(self.p.value_limit)?;
        let a = *self.ids.get(&e.1)?;
        let b = *self.ids.get(&e.2)?;
        let need_write = self.mode == Coverage::WritesOnly
            && self.p.targets.binary_search(&v).is_ok()
            && !self.writes.contains_key(&v);
        if !self.has(v) || need_write {
            let i = self.nodes.len();
            self.nodes.push(Node {
                val: v,
                deps: Some((e.0, a, b)),
            });
            self.ids.entry(v).or_insert(i);
            self.writes.insert(v, i);
        }
        Some(v)
    }
    pub fn one(&mut self) -> Option<u64> {
        if self.has(1) {
            Some(1)
        } else {
            let x = self.p.starting_values[0];
            self.push(Expr(Op::Div, x, x))
        }
    }
    pub fn complete_writes(&mut self) -> Option<()> {
        if self.mode == Coverage::WritesOnly {
            for &t in &self.p.targets {
                if !self.writes.contains_key(&t) {
                    self.one()?;
                    self.push(Expr(Op::Mul, t, 1))?;
                }
            }
        }
        Some(())
    }
    pub fn lift(p: &'a Puzzle, mode: Coverage, prog: &[Inst]) -> Option<Self> {
        let mut dag = Self::new(p, mode);
        let mut regs = [0; REGISTERS];
        regs[..p.starting_values.len()].copy_from_slice(&p.starting_values);
        for &Inst(op, a, b, c) in prog {
            let expr = Expr(op, *regs.get(a as usize)?, *regs.get(b as usize)?);
            *regs.get_mut(c as usize)? = dag.push(expr)?;
        }
        Some(dag)
    }

    /// Build a root-first postorder without recursion, dropping every node not
    /// supporting a target. Try insertion order too, since DFS can extend lifetimes.
    fn order(&self, reverse: bool) -> Option<Vec<usize>> {
        let mut visited = vec![false; self.len()];
        let mut order = Vec::new();
        let mut stack = Vec::new();
        for j in 0..self.p.targets.len() {
            let v = self.p.targets[if reverse {
                self.p.targets.len() - 1 - j
            } else {
                j
            }];
            let root = match self.mode {
                Coverage::InitialAndWrites => *self.ids.get(&v)?,
                Coverage::WritesOnly => *self.writes.get(&v)?,
            };
            stack.push((root, false));
            while let Some((i, done)) = stack.pop() {
                if done {
                    order.push(i);
                    continue;
                }
                if visited[i] {
                    continue;
                }
                visited[i] = true;
                if let Some((_, a, b)) = self.nodes[i].deps {
                    stack.push((i, true));
                    stack.push((b, false));
                    stack.push((a, false));
                }
            }
        }
        Some(order)
    }
    /// Linear scan over a topological ordering. Inputs die after both operands
    /// have been read, before the result needs a register.
    fn allocate(&self, order: &[usize]) -> Option<Program> {
        if order.len() > MAX_OPS {
            return None;
        }
        let mut uses = vec![0usize; self.len()];
        for &i in order {
            let (_, a, b) = self.nodes[i].deps?;
            uses[a] += 1;
            uses[b] += 1;
        }
        let mut loc = vec![u8::MAX; self.len()];
        let mut free = (1u64 << REGISTERS) - 1;
        for i in 0..self.p.starting_values.len() {
            loc[i] = i as u8;
            if uses[i] > 0 {
                free &= !(1 << i)
            }
        }
        let mut prog = Vec::with_capacity(order.len());
        for &i in order {
            let (op, a, b) = self.nodes[i].deps?;
            for j in [a, b] {
                uses[j] -= 1;
                if uses[j] == 0 {
                    free |= 1 << loc[j]
                }
            }
            if free == 0 {
                return None;
            }
            let dst = free.trailing_zeros() as u8;
            loc[i] = dst;
            if uses[i] != 0 {
                free &= !(1 << dst)
            }
            prog.push(Inst(op, loc[a], loc[b], dst));
        }
        Some(prog)
    }
    pub fn schedule(&self) -> Option<Program> {
        let mut order = self.order(false)?;
        if let Some(p) = self.allocate(&order) {
            return Some(p);
        }
        order.sort_unstable();
        self.allocate(&order)
            .or_else(|| self.allocate(&self.order(true)?))
    }
}
