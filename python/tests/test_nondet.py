"""Tests for the nondeterministic reading of terms (`reactor.smt.nondet`)."""

import numpy as np
import z3

from reactor import Havoc
from reactor import event as _ev
from reactor import real
from reactor.event import Event
from reactor.enum import Enum
from reactor.random import Categorical, Exponential, Poisson
from reactor.real import Real
from reactor.smt import nondet
from reactor.smt import z3 as smt


def test_a_choice_is_a_fresh_variable_of_its_sort():
    [x] = nondet.eval(Havoc(Real([1, 2])), [])
    assert x.shape == (1, 2)
    assert all(isinstance(e, z3.ArithRef) and e.is_real() for e in x.flat)
    [y] = nondet.eval(Havoc(Real([1, 2])), [])
    assert not any(e.eq(f) for e, f in zip(x.flat, y.flat))


def test_a_sample_is_a_fresh_variable_of_the_sort_it_writes():
    rate = np.array([[z3.RealVal(1.5)]], dtype=object)
    [x] = nondet.eval(Exponential(Real([1, 1])), [rate])
    assert x.shape == (1, 1) and x.item().is_real()
    [n] = nondet.eval(Poisson(Real([1, 1])), [rate])
    assert n.item().is_int()
    e = Enum("idle", "busy")
    [m] = nondet.eval(Categorical(e), [rate, rate])
    assert m.item().sort().eq(smt.sort(e))


def test_an_event_is_a_fresh_boolean():
    [e] = nondet.fresh(Event(), "e").flat
    assert isinstance(e, z3.BoolRef)


def test_the_exclusive_or_of_events_is_z3s():
    ev = Event()
    e, f = nondet.fresh(ev, "e"), nondet.fresh(ev, "f")
    [x] = nondet.eval(_ev.Xor([ev, ev]), [e, f])
    solver = z3.Solver()
    solver.add(x.item() != z3.Or(z3.And(e.item(), z3.Not(f.item())), z3.And(z3.Not(e.item()), f.item())))
    assert solver.check() == z3.unsat


def test_every_other_op_is_the_encoders():
    a = np.array([[z3.RealVal(1.5)]], dtype=object)
    b = np.array([[z3.RealVal(2.0)]], dtype=object)
    itype = real.Add([Real([1, 1]), Real([1, 1])])
    assert z3.simplify(nondet.eval(itype, [a, b])[0].item()).eq(z3.simplify(smt.eval(itype, [a, b])[0].item()))
    assert z3.simplify(nondet.eval(itype, [a, b])[0].item()).eq(z3.RealVal(3.5))
