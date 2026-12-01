//! Fixtures shared by the tape tests: a small theory, opaque to tapes,
//! helpers to write tape arrays by hand, and the corpus of example tapes.
//! Each submodule says what else it shares.
#![allow(dead_code, unused_imports)]

use base::mono::{Boundary, Mono};
use base::poly::Poly;
use dataflow::tape::{
    Block, BlockId, Node, NodeId, Operation, OutputId, Route, RouteId, RouteKind, Tape, TapeParts,
    Target, Value,
};
use dataflow::tape::{Builder, Draft};
use dataflow::tape::{Rule, Rules};
use std::fmt;

mod eval;
pub use eval::*;
pub mod props;
pub mod random;

/// The sorts of the tests: numbers, booleans, and distributions over
/// booleans.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sort {
    R,
    B,
    D,
}

impl fmt::Display for Sort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

pub use Sort::{B, D, R};

/// The opaque operations of the tests. Numbers are integers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// `I → R`: a literal.
    Lit(i64),
    /// `R ⊗ R → R`: `x + y`.
    Add,
    /// `R → B`: `x > 0`.
    Gt0,
    /// `R ⊗ R → B`: `x < y`.
    Lt,
    /// `R ⊗ R → B`: `x == y`.
    Eq,
    /// `B → B`: negation.
    Not,
    /// `B ⊗ B → B`: conjunction.
    And,
    /// `B ⊗ B → B`: disjunction, as opaque to the tape as any other operation.
    Or,
    /// `I → B`: the constant `false`, also opaque.
    False,
    /// `I → D`: a coin that shows `true` with probability `k / 4`.
    Coin(u8),
    /// `D → B`: draws a boolean from a distribution. Non-deterministic.
    Sample,
    /// `I → B`: flips a fair coin. Non-deterministic.
    Flip,
    /// `D → B ⊗ B`: two independent draws from a distribution.
    /// Non-deterministic.
    Pair,
    /// `R → R`: `x` or `x + 1`, with equal probability. Non-deterministic.
    Noise,
    /// `R → R ⊗ R`: `(x, x + 1)`.
    Fork,
    /// `D → I`: a draw with no outputs. Non-deterministic.
    Tick,
}

impl Op {
    /// The domain and codomain of the operation.
    pub fn sig(&self) -> (Vec<Sort>, Vec<Sort>) {
        match self {
            Op::Lit(_) => (vec![], vec![R]),
            Op::Add => (vec![R, R], vec![R]),
            Op::Gt0 => (vec![R], vec![B]),
            Op::Lt | Op::Eq => (vec![R, R], vec![B]),
            Op::Not => (vec![B], vec![B]),
            Op::And | Op::Or => (vec![B, B], vec![B]),
            Op::False => (vec![], vec![B]),
            Op::Coin(_) => (vec![], vec![D]),
            Op::Sample => (vec![D], vec![B]),
            Op::Flip => (vec![], vec![B]),
            Op::Pair => (vec![D], vec![B, B]),
            Op::Noise => (vec![R], vec![R]),
            Op::Fork => (vec![R], vec![R, R]),
            Op::Tick => (vec![D], vec![]),
        }
    }
}

impl Boundary for Op {
    type Gen = Sort;

    fn dom(&self) -> Mono<Sort> {
        Mono::from_iter(self.sig().0)
    }

    fn cod(&self) -> Mono<Sort> {
        Mono::from_iter(self.sig().1)
    }
}

impl Operation for Op {
    fn is_deterministic(&self) -> bool {
        !matches!(
            self,
            Op::Sample | Op::Flip | Op::Pair | Op::Noise | Op::Tick
        )
    }

    fn boolean() -> Sort {
        B
    }
}

impl fmt::Display for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Op::Lit(n) => write!(f, "{n}"),
            Op::Coin(k) => write!(f, "coin{k}"),
            _ => f.write_str(&format!("{self:?}").to_lowercase()),
        }
    }
}

/// The product of `sorts`.
pub fn mono(sorts: &[Sort]) -> Mono<Sort> {
    Mono::from_iter(sorts.iter().copied())
}

/// The sum of the products `summands`.
pub fn poly(summands: &[&[Sort]]) -> Poly<Sort> {
    summands.iter().map(|m| mono(m)).collect()
}

/// A node of operation `op`, whose arguments end at `args_end` in `args`.
/// Its number of outputs is the length of the codomain of `op`.
pub fn node(op: Op, args_end: u32) -> Node<Op> {
    let n_outs = op.sig().1.len() as u32;
    Node {
        op,
        args_end,
        n_outs,
    }
}

/// A split on `cond` with children `hi` and `lo`, whose binders end at
/// `binds_end` in `bound`. A split has no values, so `outs_end` is that of
/// the route before it (`0` for the first route).
pub fn split(binds_end: u32, outs_end: u32, cond: u32, hi: u32, lo: u32) -> Route {
    Route {
        binds_end,
        outs_end,
        kind: RouteKind::Split {
            cond: Value(cond),
            hi: RouteId(hi),
            lo: RouteId(lo),
        },
    }
}

/// An end node to output `i`, whose binders end at `binds_end` in `bound`
/// and whose values end at `outs_end` in `outs`.
pub fn end(binds_end: u32, i: u32, outs_end: u32) -> Route {
    Route {
        binds_end,
        outs_end,
        kind: RouteKind::End {
            target: Target::Output(OutputId(i)),
        },
    }
}

/// An end node that jumps to block `b`, whose binders end at `binds_end` in
/// `bound` and whose values end at `outs_end` in `outs`.
pub fn jump(binds_end: u32, b: u32, outs_end: u32) -> Route {
    Route {
        binds_end,
        outs_end,
        kind: RouteKind::End {
            target: Target::Block(BlockId(b)),
        },
    }
}

/// The values `vs`, by number.
pub fn values(vs: &[u32]) -> Vec<Value> {
    vs.iter().copied().map(Value).collect()
}

/// Asserts that `actual` is the tape whose parts are `expected`, which must
/// be well formed. On failure, shows both listings.
pub fn assert_tape(actual: &Tape<Op>, expected: &TapeParts<Op>) {
    let expected = Tape::new(expected.clone())
        .unwrap_or_else(|e| panic!("the expected parts are ill formed: {e}"));
    assert!(
        *actual == expected,
        "the tape\n{actual}\nis not the expected\n{expected}"
    );
}

/// `(R ⊗ D) ⊕ I → R ⊕ I`, with the literal `0`:
///
/// ```text
/// match input {
///     inl (x, d) => if gt0(x) then (let b = sample(d);
///                                   if b then inl x else inr ())
///                   else inr ()
///     inr ()     => inl 0
/// }
/// ```
///
/// The sample is drawn by the split that tests it, `r2`, so only when
/// `x > 0`.
pub fn sampled_guard() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R], &[]]),
        entries: vec![BlockId(0), BlockId(1)],
        blocks: vec![
            Block {
                params_end: 2,
                nodes_end: 2,
                routes_end: 4,
            },
            Block {
                params_end: 2,
                nodes_end: 3,
                routes_end: 5,
            },
        ],
        params: vec![R, D],
        nodes: vec![
            node(Op::Gt0, 1),    // n0: v2 = gt0(x)
            node(Op::Sample, 2), // n1: v3 = sample(d)
            node(Op::Lit(0), 2), // n2: v0 = 0, in b1
        ],
        args: values(&[0, 1]),
        routes: vec![
            end(0, 0, 1),         // r0: inl x
            end(0, 1, 1),         // r1: inr ()
            split(1, 1, 3, 0, 1), // r2: draw b, then test it
            split(1, 1, 2, 2, 1), // r3: gt0(x), the root of b0
            end(1, 0, 2),         // r4: inl 0, the root of b1
        ],
        bound: vec![NodeId(1)],
        outs: values(&[0, 0]),
    }
}

/// The translation of
///
/// ```text
/// if x < y or x < z:
///     new_x = x + 1
/// else:
///     new_x = 0
/// at_target = new_x == y or new_x == z
/// return new_x, (1 if at_target else 0), at_target, False
/// ```
///
/// as a tape `R ⊗ R ⊗ R → R ⊗ R ⊗ B ⊗ B`, in one block.
///
/// Booleans are opaque, so each `or` is a single split on the value the
/// theory's `or` computes, and `at_target` is output as computed, not as a
/// constant, although each end's path has already tested it. The code after
/// the `if` is copied into both branches, so `at_target` is computed twice,
/// from `x + 1` (`v10`) and from `0` (`v15`).
pub fn program() -> TapeParts<Op> {
    let (x, y, z) = (0, 1, 2);
    TapeParts {
        cod: poly(&[&[R, R, B, B]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 3,
            nodes_end: 13,
            routes_end: 7,
        }],
        params: vec![R, R, R],
        nodes: vec![
            node(Op::Lt, 2),      // v3 = x < y
            node(Op::Lt, 4),      // v4 = x < z
            node(Op::Or, 6),      // v5 = v3 or v4
            node(Op::Lit(1), 6),  // v6 = 1
            node(Op::Add, 8),     // v7 = x + 1
            node(Op::Eq, 10),     // v8 = v7 == y
            node(Op::Eq, 12),     // v9 = v7 == z
            node(Op::Or, 14),     // v10 = at_target
            node(Op::False, 14),  // v11 = false
            node(Op::Lit(0), 14), // v12 = 0
            node(Op::Eq, 16),     // v13 = 0 == y
            node(Op::Eq, 18),     // v14 = 0 == z
            node(Op::Or, 20),     // v15 = at_target
        ],
        args: values(&[
            x, y, x, z, 3, 4, x, 6, 7, y, 7, z, 8, 9, 12, y, 12, z, 13, 14,
        ]),
        routes: vec![
            end(0, 0, 4),           // r0: (x+1, 1, at_target, false)
            end(0, 0, 8),           // r1: (x+1, 0, at_target, false)
            split(0, 8, 10, 0, 1),  // r2: at_target, then-branch
            end(0, 0, 12),          // r3: (0, 1, at_target, false)
            end(0, 0, 16),          // r4: (0, 0, at_target, false)
            split(0, 16, 15, 3, 4), // r5: at_target, else-branch
            split(0, 16, 5, 2, 5),  // r6: x < y or x < z, the root
        ],
        bound: vec![],
        outs: values(&[7, 6, 10, 11, 7, 12, 10, 11, 12, 6, 15, 11, 12, 12, 15, 11]),
    }
}

/// `R ⊕ R → R ⊕ I`, with a join that carries different values:
///
/// ```text
/// let y = match input { inl x => add(x, x), inr x => x };
/// if gt0(y) then inl y else inr ()
/// ```
///
/// Both entries jump to `b0`, which tests `y` once.
pub fn joined() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R], &[]]),
        entries: vec![BlockId(1), BlockId(2)],
        blocks: vec![
            Block {
                params_end: 1,
                nodes_end: 1,
                routes_end: 3,
            },
            Block {
                params_end: 2,
                nodes_end: 2,
                routes_end: 4,
            },
            Block {
                params_end: 3,
                nodes_end: 2,
                routes_end: 5,
            },
        ],
        params: vec![R, R, R],
        nodes: vec![
            node(Op::Gt0, 1), // b0: v1 = gt0(y)
            node(Op::Add, 3), // b1: v1 = add(x, x)
        ],
        args: values(&[0, 0, 0]),
        routes: vec![
            end(0, 0, 1),         // r0: inl y
            end(0, 1, 1),         // r1: inr ()
            split(0, 1, 1, 0, 1), // r2: gt0(y), the root of b0
            jump(0, 0, 2),        // r3: b1 jumps with x + x
            jump(0, 0, 3),        // r4: b2 jumps with x
        ],
        bound: vec![],
        outs: values(&[0, 1, 0]),
    }
}

/// `D ⊗ B → B ⊕ I`: if `c` then the second sample of `d`, else the first.
///
/// ```text
/// (d, c) => let s = sample(d);
///           if c then (let t = sample(d); if s then inr () else inl t)
///           else inl s
/// ```
///
/// The two samples of `d` are independent draws of one operation on the
/// same argument. The first is made at the root, the second only on the
/// branch that reads it.
pub fn two_samples() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[B], &[]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 2,
            routes_end: 5,
        }],
        params: vec![D, B],
        nodes: vec![
            node(Op::Sample, 1), // n0: v2 = s
            node(Op::Sample, 2), // n1: v3 = t
        ],
        args: values(&[0, 0]),
        routes: vec![
            end(0, 1, 0),         // r0: inr ()
            end(0, 0, 1),         // r1: inl t
            split(1, 1, 2, 0, 1), // r2: draw t, then test s
            end(1, 0, 2),         // r3: inl s
            split(2, 2, 1, 2, 3), // r4: draw s, then test c, the root
        ],
        bound: vec![NodeId(1), NodeId(0)],
        outs: values(&[3, 2]),
    }
}

/// `B ⊗ B → I ⊕ I`, branching on `a ∨ b`, either with one split on the value
/// of the theory's `or`, or with nested splits on `a` and on `b`.
pub fn disjunction(nested: bool) -> TapeParts<Op> {
    let (nodes, args, routes) = if nested {
        let routes = vec![
            end(0, 0, 0),
            end(0, 1, 0),
            split(0, 0, 1, 0, 1), // b
            split(0, 0, 0, 0, 2), // a
        ];
        (vec![], vec![], routes)
    } else {
        let routes = vec![end(0, 0, 0), end(0, 1, 0), split(0, 0, 2, 0, 1)];
        (vec![node(Op::Or, 2)], values(&[0, 1]), routes)
    };
    TapeParts {
        cod: poly(&[&[], &[]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: nodes.len() as u32,
            routes_end: routes.len() as u32,
        }],
        params: vec![B, B],
        nodes,
        args,
        routes,
        bound: vec![],
        outs: vec![],
    }
}

/// `0 → 0`: the tape with no entry and no block.
pub fn empty() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[]),
        entries: vec![],
        blocks: vec![],
        params: vec![],
        nodes: vec![],
        args: vec![],
        routes: vec![],
        bound: vec![],
        outs: vec![],
    }
}

/// `I → R`, the literal `0`: a block with no parameters, whose node has no
/// arguments and whose route binds nothing.
///
/// ```text
/// block b0, entry 0: I
///   n0  v0 = 0()
///   r0  end 0 (v0)
/// ```
pub fn constant() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 0,
            nodes_end: 1,
            routes_end: 1,
        }],
        params: vec![],
        nodes: vec![node(Op::Lit(0), 0)],
        args: vec![],
        routes: vec![end(0, 0, 1)],
        bound: vec![],
        outs: values(&[0]),
    }
}

/// `R → R`: a block that drops its parameter and jumps to [`constant`],
/// whose block has no parameters.
///
/// ```text
/// block b0: I
///   n0  v0 = 0()
///   r0  end 0 (v0)
/// block b1, entry 0: R
///   r1  jump b0 ()
/// ```
pub fn jump_to_constant() -> TapeParts<Op> {
    let mut parts = constant();
    parts.entries = vec![BlockId(1)];
    parts.blocks.push(Block {
        params_end: 1,
        nodes_end: 1,
        routes_end: 2,
    });
    parts.params.push(R);
    parts.routes.push(jump(0, 0, 1));
    parts
}

/// `R ⊕ R → R ⊕ I`: both entries share the block that tests `gt0(x)`.
///
/// ```text
/// block b0, entries 0, 1: R
///   n0  v1 = gt0(v0)
///   r0  end 0 (v0)
///   r1  end 1 ()
///   r2  split v1 ? r0 : r1
/// ```
pub fn shared_entry() -> TapeParts<Op> {
    let mut parts = joined();
    parts.entries = vec![BlockId(0), BlockId(0)];
    parts.blocks.truncate(1);
    parts.params.truncate(1);
    parts.nodes.truncate(1);
    parts.args.truncate(1);
    parts.routes.truncate(3);
    parts.outs.truncate(1);
    parts
}

/// `D → R`: nodes with no outputs, two ticks of `d` that no route binds,
/// and a node with two.
///
/// ```text
/// block b0, entry 0: D
///   n0  () = tick(v0)
///   n1  v1 = 1()
///   n2  () = tick(v0)
///   n3  v2, v3 = fork(v1)
///   r0  end 0 (v3)
/// ```
pub fn ticked_fork() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 1,
            nodes_end: 4,
            routes_end: 1,
        }],
        params: vec![D],
        nodes: vec![
            node(Op::Tick, 1),
            node(Op::Lit(1), 1),
            node(Op::Tick, 2),
            node(Op::Fork, 3),
        ],
        args: values(&[0, 0, 1]),
        routes: vec![end(0, 0, 1)],
        bound: vec![],
        outs: values(&[3]),
    }
}

/// `R → R`: `noise(noise(x))`, with both draws at the root, the inner one
/// first.
///
/// ```text
/// block b0, entry 0: R
///   n0  v1 = noise(v0)
///   n1  v2 = noise(v1)
///   r0  bind n0, n1; end 0 (v2)
/// ```
pub fn double_noise() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 1,
            nodes_end: 2,
            routes_end: 1,
        }],
        params: vec![R],
        nodes: vec![node(Op::Noise, 1), node(Op::Noise, 2)],
        args: values(&[0, 1]),
        routes: vec![end(2, 0, 1)],
        bound: vec![NodeId(0), NodeId(1)],
        outs: values(&[2]),
    }
}

/// `D → I ⊕ I`: a split that draws a sample of `d` and tests it.
///
/// ```text
/// block b0, entry 0: D
///   n0  v1 = sample(v0)
///   r0  end 0 ()
///   r1  end 1 ()
///   r2  bind n0; split v1 ? r0 : r1
/// ```
pub fn sampled_split() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[], &[]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 1,
            nodes_end: 1,
            routes_end: 3,
        }],
        params: vec![D],
        nodes: vec![node(Op::Sample, 1)],
        args: values(&[0]),
        routes: vec![end(0, 0, 0), end(0, 1, 0), split(1, 0, 1, 0, 1)],
        bound: vec![NodeId(0)],
        outs: vec![],
    }
}

/// `D ⊗ B → B`: one sample of `d`, drawn by both branches of a split on
/// `c`, which are exclusive paths.
///
/// ```text
/// block b0, entry 0: D ⊗ B
///   n0  v2 = sample(v0)
///   r0  bind n0; end 0 (v2)
///   r1  bind n0; end 0 (v2)
///   r2  split v1 ? r0 : r1
/// ```
pub fn bound_on_both_branches() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[B]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 1,
            routes_end: 3,
        }],
        params: vec![D, B],
        nodes: vec![node(Op::Sample, 1)],
        args: values(&[0]),
        routes: vec![end(1, 0, 1), end(2, 0, 2), split(2, 2, 1, 0, 1)],
        bound: vec![NodeId(0), NodeId(0)],
        outs: values(&[2, 2]),
    }
}

/// `D ⊗ B → B ⊕ I`: the end `r0` draws a second sample, and is reached both
/// after the first draw (from `r2`) and before any draw (from `r3`).
///
/// ```text
/// block b0, entry 0: D ⊗ B
///   n0  v2 = sample(v0)
///   n1  v3 = sample(v0)
///   r0  bind n1; end 0 (v3)
///   r1  end 1 ()
///   r2  bind n0; split v2 ? r0 : r1
///   r3  split v1 ? r2 : r0
/// ```
pub fn reached_at_two_depths() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[B], &[]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 2,
            routes_end: 4,
        }],
        params: vec![D, B],
        nodes: vec![node(Op::Sample, 1), node(Op::Sample, 2)],
        args: values(&[0, 0]),
        routes: vec![
            end(1, 0, 1),
            end(1, 1, 1),
            split(2, 1, 2, 0, 1),
            split(2, 1, 1, 2, 0),
        ],
        bound: vec![NodeId(1), NodeId(0)],
        outs: values(&[3]),
    }
}

/// `R ⊗ D → I ⊕ I`, testing `gt0(x)`, with nodes that no route reads:
///
/// ```text
/// n0  v2 = 1()           read by n3 only
/// n1  v3 = gt0(v0)
/// n2  v4 = sample(v1)    bound at the root, never read
/// n3  v5 = add(v2, v0)   read by nothing
/// n4  () = tick(v1)      bound at the root
/// r0  end 0 ()
/// r1  end 1 ()
/// r2  bind n2, n4; split v3 ? r0 : r1
/// ```
pub fn pruned() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[], &[]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 5,
            routes_end: 3,
        }],
        params: vec![R, D],
        nodes: vec![
            node(Op::Lit(1), 0),
            node(Op::Gt0, 1),
            node(Op::Sample, 2),
            node(Op::Add, 4),
            node(Op::Tick, 5),
        ],
        args: values(&[0, 1, 2, 0, 1]),
        routes: vec![end(0, 0, 0), end(0, 1, 0), split(2, 0, 3, 0, 1)],
        bound: vec![NodeId(2), NodeId(4)],
        outs: vec![],
    }
}

/// `D ⊗ D → B ⊗ B`: one sample of each distribution, both bound at the
/// root, which outputs them crossed.
pub fn crossed_draws() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[B, B]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 2,
            routes_end: 1,
        }],
        params: vec![D, D],
        nodes: vec![node(Op::Sample, 1), node(Op::Sample, 2)],
        args: values(&[0, 1]),
        routes: vec![end(2, 0, 2)],
        bound: vec![NodeId(0), NodeId(1)],
        outs: values(&[3, 2]),
    }
}

/// `B ⊗ D → B`, which binds one draw on two paths: on one it returns the
/// draw, on the other a split binds it and goes to one of two equal routes
/// that do not read it:
///
/// ```text
/// n0  v2 = sample(v1)
/// r0  bind n0; end 0 (v2)
/// r1  end 0 (v0)
/// r2  end 0 (v0)
/// r3  bind n0; split v0 ? r1 : r2
/// r4  split v0 ? r0 : r3
/// ```
pub fn bound_on_two_paths() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[B]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 1,
            routes_end: 5,
        }],
        params: vec![B, D],
        nodes: vec![node(Op::Sample, 1)],
        args: values(&[1]),
        routes: vec![
            end(1, 0, 1),
            end(1, 0, 2),
            end(1, 0, 3),
            split(2, 3, 0, 1, 2),
            split(2, 3, 0, 0, 3),
        ],
        bound: vec![NodeId(0), NodeId(0)],
        outs: values(&[2, 0, 0]),
    }
}

/// `R ⊗ D → R ⊗ B ⊗ R ⊗ B ⊗ B ⊗ B`, computing `gt0(x)` and `add(x, x)`
/// twice each, and drawing two samples of `d`:
///
/// ```text
/// n0  v2 = gt0(v0)
/// n1  v3 = add(v0, v0)
/// n2  v4 = gt0(v0)
/// n3  v5 = add(v0, v0)
/// n4  v6 = sample(v1)
/// n5  v7 = sample(v1)
/// r0  bind n4, n5; end 0 (v3, v2, v5, v4, v6, v7)
/// ```
pub fn repeated() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R, B, R, B, B, B]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 6,
            routes_end: 1,
        }],
        params: vec![R, D],
        nodes: vec![
            node(Op::Gt0, 1),
            node(Op::Add, 3),
            node(Op::Gt0, 4),
            node(Op::Add, 6),
            node(Op::Sample, 7),
            node(Op::Sample, 8),
        ],
        args: values(&[0, 0, 0, 0, 0, 0, 1, 1]),
        routes: vec![end(2, 0, 6)],
        bound: vec![NodeId(4), NodeId(5)],
        outs: values(&[3, 2, 5, 4, 6, 7]),
    }
}

/// `R ⊗ D ⊗ B → R`, testing the boolean, then, on one branch, a sample
/// drawn at the root, and ending the same way on every branch:
///
/// ```text
/// n0  v3 = sample(v1)
/// r0  end 0 (v0)
/// r1  end 0 (v0)
/// r2  split v3 ? r0 : r1
/// r3  end 0 (v0)
/// r4  bind n0; split v2 ? r2 : r3
/// ```
///
/// Once the routes are shared, the inner split goes, and nothing reads the
/// sample any more.
pub fn guarded_by_unused_sample() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 3,
            nodes_end: 1,
            routes_end: 5,
        }],
        params: vec![R, D, B],
        nodes: vec![node(Op::Sample, 1)],
        args: values(&[1]),
        routes: vec![
            end(0, 0, 1),
            end(0, 0, 2),
            split(0, 2, 3, 0, 1),
            end(0, 0, 3),
            split(1, 3, 2, 2, 3),
        ],
        bound: vec![NodeId(0)],
        outs: values(&[0, 0, 0]),
    }
}

/// `R ⊗ B → R`, or `R ⊗ D → R` if `drawn`, testing the boolean, or a sample
/// of the distribution drawn at the split, and ending the same way on both
/// branches, with two equal routes:
///
/// ```text
/// r0  end 0 (v0)
/// r1  end 0 (v0)
/// r2  split v1 ? r0 : r1
/// ```
pub fn same_branches(drawn: bool) -> TapeParts<Op> {
    let (params, nodes, args, bound, cond) = if drawn {
        (
            vec![R, D],
            vec![node(Op::Sample, 1)],
            values(&[1]),
            vec![NodeId(0)],
            2,
        )
    } else {
        (vec![R, B], vec![], vec![], vec![], 1)
    };
    TapeParts {
        cod: poly(&[&[R]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: nodes.len() as u32,
            routes_end: 3,
        }],
        params,
        nodes,
        args,
        routes: vec![
            end(0, 0, 1),
            end(0, 0, 2),
            split(bound.len() as u32, 2, cond, 0, 1),
        ],
        bound,
        outs: values(&[0, 0]),
    }
}

/// `R ⊗ B → R`: a split whose children are one route.
///
/// ```text
/// block b0, entry 0: R ⊗ B
///   r0  end 0 (v0)
///   r1  split v1 ? r0 : r0
/// ```
pub fn split_into_one_route() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 2,
            nodes_end: 0,
            routes_end: 2,
        }],
        params: vec![R, B],
        nodes: vec![],
        args: vec![],
        routes: vec![end(0, 0, 1), split(0, 1, 1, 0, 0)],
        bound: vec![],
        outs: values(&[0]),
    }
}

/// `R → R`, which computes `gt0(x)` in one block and discards it in the
/// next, as `copy ; (id ⊗ gt0) ; (id ⊗ discard)` would:
///
/// ```text
/// b0: R ⊗ B   end 0 (v0)
/// b1: R ⊗ R   v2 = gt0(v1); jump b0 (v0, v2)
/// b2: R       jump b1 (v0, v0), the entry
/// ```
pub fn discarded() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[R]]),
        entries: vec![BlockId(2)],
        blocks: vec![
            Block {
                params_end: 2,
                nodes_end: 0,
                routes_end: 1,
            },
            Block {
                params_end: 4,
                nodes_end: 1,
                routes_end: 2,
            },
            Block {
                params_end: 5,
                nodes_end: 1,
                routes_end: 3,
            },
        ],
        params: vec![R, B, R, R, R],
        nodes: vec![node(Op::Gt0, 1)],
        args: values(&[1]),
        routes: vec![end(0, 0, 1), jump(0, 0, 3), jump(0, 1, 5)],
        bound: vec![],
        outs: values(&[0, 0, 2, 0, 0]),
    }
}

/// `B ⊕ B → B`: entry 0 negates its boolean and jumps to entry 1, which
/// only passes its boolean on.
///
/// ```text
/// block b0, entry 1: B
///   r0  end 0 (v0)
/// block b1, entry 0: B
///   n0  v1 = not(v0)
///   r1  jump b0 (v1)
/// ```
pub fn jump_to_entry() -> TapeParts<Op> {
    TapeParts {
        cod: poly(&[&[B]]),
        entries: vec![BlockId(1), BlockId(0)],
        blocks: vec![
            Block {
                params_end: 1,
                nodes_end: 0,
                routes_end: 1,
            },
            Block {
                params_end: 2,
                nodes_end: 1,
                routes_end: 2,
            },
        ],
        params: vec![B, B],
        nodes: vec![node(Op::Not, 1)],
        args: values(&[0]),
        routes: vec![end(0, 0, 1), jump(0, 0, 2)],
        bound: vec![],
        outs: values(&[0, 1]),
    }
}

/// The tapes written by hand, by name.
pub fn fixtures() -> Vec<(&'static str, TapeParts<Op>)> {
    vec![
        ("sampled_guard", sampled_guard()),
        ("program", program()),
        ("joined", joined()),
        ("two_samples", two_samples()),
        ("disjunction", disjunction(false)),
        ("nested_disjunction", disjunction(true)),
        ("empty", empty()),
        ("constant", constant()),
        ("jump_to_constant", jump_to_constant()),
        ("shared_entry", shared_entry()),
        ("ticked_fork", ticked_fork()),
        ("double_noise", double_noise()),
        ("sampled_split", sampled_split()),
        ("bound_on_both_branches", bound_on_both_branches()),
        ("reached_at_two_depths", reached_at_two_depths()),
        ("late_draw", late_draw(2)),
        ("pruned", pruned()),
        ("crossed_draws", crossed_draws()),
        ("bound_on_two_paths", bound_on_two_paths()),
        ("repeated", repeated()),
        ("guarded_by_unused_sample", guarded_by_unused_sample()),
        ("same_branches", same_branches(false)),
        ("same_drawn_branches", same_branches(true)),
        ("split_into_one_route", split_into_one_route()),
        ("discarded", discarded()),
        ("jump_to_entry", jump_to_entry()),
    ]
}

/// `B → B`, a compact block of `2m + 3` nodes with a single draw in the
/// middle, on which the second half depends:
///
/// ```text
/// block b0: B
///   n0 .. n(m-1)        v1 = not(v0), …, vm = not(v(m-1))
///   n(m)                v(m+1) = coin(2)
///   n(m+1)              v(m+2) = sample(v(m+1))
///   n(m+2) .. n(2m+1)   v(m+3) = not(v(m+2)), …, v(2m+2) = not(v(2m+1))
///   n(2m+2)             v(2m+3) = and(vm, v(2m+2))
///   r0  bind n(m+1)  out0 (v(2m+3))
/// ```
pub fn late_draw(m: u32) -> TapeParts<Op> {
    let chain = |from: u32| (from..from + m).map(|k| (Op::Not, vec![k]));
    let ops = chain(0)
        .chain([(Op::Coin(2), vec![]), (Op::Sample, vec![m + 1])])
        .chain(chain(m + 2))
        .chain([(Op::And, vec![m, 2 * m + 2])]);
    let mut args = Vec::new();
    let mut nodes = Vec::new();
    for (op, of) in ops {
        args.extend(of.into_iter().map(Value));
        nodes.push(node(op, args.len() as u32));
    }
    TapeParts {
        cod: poly(&[&[B]]),
        entries: vec![BlockId(0)],
        blocks: vec![Block {
            params_end: 1,
            nodes_end: nodes.len() as u32,
            routes_end: 1,
        }],
        params: vec![B],
        nodes,
        args,
        routes: vec![end(1, 0, 1)],
        bound: vec![NodeId(m + 1)],
        outs: vec![Value(2 * m + 3)],
    }
}

/// Tapes built from drafts, one per combinator and per pair of combinators
/// that interact, by name.
pub fn built() -> Vec<(&'static str, Tape<Op>)> {
    let mut b: Builder<Op> = Builder::new();
    let mut drafts: Vec<(&'static str, Draft)> = Vec::new();
    let gt0 = b.lift(Op::Gt0);
    let not = b.lift(Op::Not);
    let fork = b.lift(Op::Fork);
    let add = b.lift(Op::Add);
    let sample = b.lift(Op::Sample);
    let flip = b.lift(Op::Flip);
    drafts.push(("lift", fork));
    drafts.push(("lift_draw", sample));
    let case = b.case(mono(&[R]));
    drafts.push(("case", case));
    drafts.push(("wiring", b.wiring(mono(&[R, D]), &[1, 0, 0]).unwrap()));
    drafts.push(("swap", b.swap(poly(&[&[R]]), poly(&[&[B]]))));
    drafts.push(("merge", b.merge(poly(&[&[R], &[B]]))));
    drafts.push(("initial", b.initial(poly(&[&[R], &[B]]))));
    drafts.push(("sum", b.sum(gt0, not)));
    drafts.push(("compose", b.compose(fork, add).unwrap()));
    let test = b.case(mono(&[]));
    let join = b.merge(poly(&[&[]]));
    let branches = b.seq([gt0, test, join, flip]).unwrap();
    drafts.push(("case_then_merge", branches));
    let id = b.id(poly(&[&[R]]));
    let none = b.initial(poly(&[&[R]]));
    let inl = b.sum(id, none);
    let right = b.sum(id, gt0);
    drafts.push(("unreached_entry", b.compose(inl, right).unwrap()));
    let both = b.sum(gt0, gt0);
    let merge_b = b.merge(poly(&[&[B]]));
    let same = b.seq([case, both, merge_b]).unwrap();
    drafts.push(("same_after_case", same));
    let (p, q) = (poly(&[&[R]]), poly(&[&[B], &[]]));
    let there = b.swap(p.clone(), q.clone());
    let back = b.swap(q, p.clone());
    drafts.push(("swap_twice", b.compose(there, back).unwrap()));
    let ids = b.seq([id, id, id, id]).unwrap();
    drafts.push(("ids", ids));
    let both = b.sum(gt0, not);
    drafts.push(("merge_after_sum", b.compose(both, merge_b).unwrap()));
    let copy = b.copy(mono(&[R]));
    drafts.push(("copy_then_add", b.compose(copy, add).unwrap()));
    let merge_r = b.merge(poly(&[&[R]]));
    drafts.push(("inl_then_merge", b.compose(inl, merge_r).unwrap()));
    drafts.push(("sequence", b.compose(gt0, not).unwrap()));
    drafts.push(("tensor", b.tensor(gt0, not)));
    let swap = b.swap(poly(&[&[R]]), poly(&[&[B]]));
    let id_d = b.id(poly(&[&[D], &[]]));
    drafts.push(("tensor_of_sums", b.tensor(swap, id_d)));
    drafts.push(("whisker", b.whisker(mono(&[D]), gt0, mono(&[B, R]))));
    let guard = {
        let dup = b.copy(mono(&[R]));
        let with_gt0 = b.whisker(mono(&[R]), gt0, mono(&[]));
        let case = b.case(mono(&[R]));
        b.seq([dup, with_gt0, case]).unwrap()
    };
    let flip_case = b.compose(flip, test).unwrap();
    drafts.push(("tensor_of_branches", b.tensor(guard, flip_case)));
    let test_r = b.whisker(mono(&[R]), gt0, mono(&[]));
    let discard = b.discard(mono(&[B]));
    let drop = b.whisker(mono(&[R]), discard, mono(&[]));
    let copy = b.copy(mono(&[R]));
    drafts.push(("copy_test_discard", b.seq([copy, test_r, drop]).unwrap()));
    let joined = b.import(Tape::new(joined()).unwrap());
    let alongside = b.whisker(mono(&[D]), joined, mono(&[B]));
    drafts.push(("import_alongside", alongside));
    let mut unreached = self::joined();
    unreached.entries = vec![BlockId(1), BlockId(1)];
    let unreached = b.import(Tape::new(unreached).unwrap());
    drafts.push(("import_unreached", unreached));
    let guard = b.import(Tape::new(sampled_guard()).unwrap());
    let unit = b.id(poly(&[&[]]));
    let rest = b.sum(gt0, unit);
    drafts.push(("import_then", b.compose(guard, rest).unwrap()));
    drafts.into_iter().map(|(n, d)| (n, b.build(d))).collect()
}

/// The built tape of the corpus named `name`.
pub fn built_one(name: &str) -> Tape<Op> {
    let (_, t) = built().into_iter().find(|(n, _)| *n == name).unwrap();
    t
}

/// The corpus: the hand-written fixtures and the built tapes, by name.
pub fn corpus() -> Vec<(&'static str, Tape<Op>)> {
    let mut tapes: Vec<_> = fixtures()
        .into_iter()
        .map(|(n, parts)| (n, Tape::new(parts).unwrap()))
        .collect();
    tapes.extend(built());
    tapes
}

/// The rules of [`Rule::ALL`] whose positions are the bits set in `mask`.
pub fn rules_of_mask(mask: usize) -> Rules {
    Rule::ALL
        .iter()
        .enumerate()
        .filter(|(k, _)| mask & (1 << k) != 0)
        .map(|(_, &rule)| rule)
        .collect()
}

/// The sizes of the arrays of `t` that no rule of compaction grows: all but
/// `outs`, which forwarding through a block that copies values may
/// lengthen.
pub fn sizes(t: &Tape<Op>) -> [usize; 6] {
    let p = t.as_parts();
    [
        p.blocks.len(),
        p.params.len(),
        p.nodes.len(),
        p.args.len(),
        p.routes.len(),
        p.bound.len(),
    ]
}

/// An order of `0..n` where `k` comes after every item of `deps(k)`: at each
/// step, of the `m` items whose dependencies are placed, the one at position
/// `pick(m)`.
fn topological(
    n: usize,
    deps: impl Fn(usize) -> Vec<usize>,
    pick: &mut impl FnMut(usize) -> usize,
) -> Vec<usize> {
    let deps: Vec<Vec<usize>> = (0..n).map(deps).collect();
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let ready: Vec<usize> = (0..n)
            .filter(|&k| !placed[k] && deps[k].iter().all(|&d| placed[d]))
            .collect();
        let k = ready[pick(ready.len())];
        placed[k] = true;
        order.push(k);
    }
    order
}

/// `p` stored in another order: blocks, nodes and routes in the orders that
/// `pick` chooses among those that keep every reference pointing backwards,
/// as [`topological`] does. Binders stay sorted by node.
pub fn reorder(p: &TapeParts<Op>, mut pick: impl FnMut(usize) -> usize) -> TapeParts<Op> {
    let n_blocks = p.blocks.len();
    let blocks = topological(
        n_blocks,
        |b| {
            p.routes_of(BlockId(b as u32))
                .filter_map(|r| match p.routes[r].target() {
                    Some(Target::Block(c)) => Some(c.index()),
                    _ => None,
                })
                .collect()
        },
        &mut pick,
    );
    let mut block_of = vec![BlockId(0); n_blocks];
    for (new, &old) in blocks.iter().enumerate() {
        block_of[old] = BlockId(new as u32);
    }
    let mut out = TapeParts {
        cod: p.cod.clone(),
        entries: p.entries.iter().map(|b| block_of[b.index()]).collect(),
        blocks: vec![],
        params: vec![],
        nodes: vec![],
        args: vec![],
        routes: vec![],
        bound: vec![],
        outs: vec![],
    };
    for &b in &blocks {
        let b = BlockId(b as u32);
        let params = p.params_of(b);
        let nodes = p.nodes_of(b);
        let routes = p.routes_of(b);
        let n_params = params.len() as u32;
        // The local node of each value past the parameters.
        let mut producer = vec![];
        for (k, n) in p.nodes[nodes.clone()].iter().enumerate() {
            producer.extend(std::iter::repeat_n(k, n.n_outs as usize));
        }
        let first = |k: usize| n_params as usize + producer.iter().take_while(|&&j| j < k).count();
        let reads = |k: usize| -> Vec<usize> {
            p.args[p.args_of(NodeId((nodes.start + k) as u32))]
                .iter()
                .filter_map(|v| v.0.checked_sub(n_params).map(|j| producer[j as usize]))
                .collect()
        };
        let node_order = topological(nodes.len(), reads, &mut pick);
        let route_order = topological(
            routes.len(),
            |r| match p.routes[routes.start + r].children() {
                Some((hi, lo)) => vec![hi.index() - routes.start, lo.index() - routes.start],
                None => vec![],
            },
            &mut pick,
        );
        let mut node_of = vec![NodeId(0); nodes.len()];
        let mut value_of: Vec<Value> = (0..n_params).map(Value).collect();
        value_of.resize(n_params as usize + producer.len(), Value(0));
        let mut next = n_params;
        for &k in &node_order {
            let n_outs = p.nodes[nodes.start + k].n_outs;
            for o in 0..n_outs {
                value_of[first(k) + o as usize] = Value(next + o);
            }
            next += n_outs;
        }
        let base = out.nodes.len();
        for (pos, &k) in node_order.iter().enumerate() {
            node_of[k] = NodeId((base + pos) as u32);
        }
        out.params.extend_from_slice(&p.params[params]);
        for &k in &node_order {
            let old = NodeId((nodes.start + k) as u32);
            out.args
                .extend(p.args[p.args_of(old)].iter().map(|v| value_of[v.index()]));
            let mut n = p.nodes[old.index()].clone();
            n.args_end = out.args.len() as u32;
            out.nodes.push(n);
        }
        let route_base = out.routes.len();
        let mut route_of = vec![RouteId(0); routes.len()];
        for (pos, &r) in route_order.iter().enumerate() {
            route_of[r] = RouteId((route_base + pos) as u32);
        }
        for &r in &route_order {
            let old = RouteId((routes.start + r) as u32);
            let route = p.routes[old.index()];
            let mut binds: Vec<NodeId> = p.bound[p.binds_of(old)]
                .iter()
                .map(|n| node_of[n.index() - nodes.start])
                .collect();
            binds.sort();
            out.bound.extend(binds);
            let kind = match route.kind {
                RouteKind::Split { cond, hi, lo } => RouteKind::Split {
                    cond: value_of[cond.index()],
                    hi: route_of[hi.index() - routes.start],
                    lo: route_of[lo.index() - routes.start],
                },
                RouteKind::End { target } => {
                    out.outs
                        .extend(p.outs[p.outs_of(old)].iter().map(|v| value_of[v.index()]));
                    RouteKind::End {
                        target: match target {
                            Target::Block(c) => Target::Block(block_of[c.index()]),
                            output => output,
                        },
                    }
                }
            };
            out.routes.push(Route {
                binds_end: out.bound.len() as u32,
                outs_end: out.outs.len() as u32,
                kind,
            });
        }
        out.blocks.push(Block {
            params_end: out.params.len() as u32,
            nodes_end: out.nodes.len() as u32,
            routes_end: out.routes.len() as u32,
        });
    }
    out
}
