"""Encode LIA-coloured Petri nets in stratified many-sorted EPR with LIA leaves.

Encoding: Tokens are elements of an uninterpreted sort ``token``, places are an
enumerated sort ``place`` with an extra ``absent`` element, and each place's
colour fields are functions from tokens to Int (or Bool).

A state is described by over an ``EPRVocabulary``. The encoding uses two of them
to describe the pre-state and the primed post-state, so user formulas are
callables over a vocabulary instance.

The user methods ``guard``, ``produce`` and ``update`` are evaluated
symbolically: we call them on placeholder expressions, and translate the
collected terms to Z3 with ``reactor.smt.z3.eval``, substituting applications of
colour functions for the placeholders.
"""

from collections import Counter
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
import z3

from ..expr import collecting, expr
from ..reactor import LIA, Combinatorial, Var
from ..smt import z3 as smt_z3
from ..sort import Bool, Int
from .lowering import BOOL, _update, _value

if TYPE_CHECKING:
    from .specs import Place


ABSENT = "absent"


def _shape(dtype):
    """Return the ``(rows, cols)`` shape of an LIA colour or external-input sort."""
    match dtype:
        case Int(shape) | Bool(shape):
            return tuple(shape)
    raise TypeError(f"LIA colors and external inputs must be Int or Bool, got {dtype}")


def _z3_sort(dtype, ctx):
    match dtype:
        case Int(_):
            return z3.IntSort(ctx)
        case Bool(_):
            return z3.BoolSort(ctx)
    raise TypeError(f"LIA colors and external inputs must be Int or Bool, got {dtype}")


def _object_array(shape, element):
    """Return an object array of ``shape`` with entries ``element(i, j)``.

    Filled element-wise, so that numpy does not inspect the Z3 objects.
    """
    result = np.empty(shape, dtype=object)
    for i, j in np.ndindex(*shape):
        result[i, j] = element(i, j)
    return result


def _element_name(name, shape, i, j):
    return name if shape == (1, 1) else f"{name}[{i},{j}]"


def _place_names(places):
    """Return a unique enum-constant name for each place, in order.

    A place is named after its class. Names shared by several places, or equal
    to the reserved ``absent``, are suffixed with ``#k`` for the place's
    occurrence ``k = 1, 2, ...`` of that name.
    """
    names = [type(place).__name__ for place in places]
    counts = Counter(names)
    seen = Counter()
    result = []
    for name in names:
        seen[name] += 1
        if counts[name] > 1 or name == ABSENT:
            result.append(f"{name}#{seen[name]}")
        else:
            result.append(name)
    return result


# A 2-D numpy object array shaped like a colour's or external input's
# ``[rows, cols]`` sort, holding one Z3 object per tensor element: a
# ``z3.FuncDeclRef`` (``token -> Int`` or ``token -> Bool``) for a colour
# field, a ``z3.ExprRef`` constant (Int or Bool) for an external input.
type FuncArray = np.ndarray
type ConstArray = np.ndarray

# A place's generated ``Color`` record whose fields hold the colour functions: a
# ``z3.FuncDeclRef`` for a ``[1, 1]`` field, and a ``FuncArray`` for a larger one.
type ColorFunctionRecord = object


@dataclass(frozen=True)
class EPRVocabulary:
    """The state symbols of one state (pre or post) of the encoding.

    Attributes:
        at: Function ``token -> place``; ``absent`` marks an absent token.
        color: Maps each place to its ``Color`` record whose fields hold the
            colour functions: ``token -> Int`` for an Int field, and
            ``token -> Bool`` for a Bool field. A field of shape ``[1, 1]``
            holds a single function, a larger field an object array with
            one function per tensor element. This is the user-facing view.
        extl: Maps each external-input ``Var`` to an object array of Z3
            constants, one per tensor element.
        functions: Maps each place to a tuple with one ``FuncArray`` per
            colour field, in declaration order. Unlike ``color``, a
            ``[1, 1]`` field is a ``(1, 1)`` array too, so the encoder can
            treat all shapes alike.

    Example: for the places::

        class Work(Place):
            progress = Var(Int([1, 1]))

        class Moving(Place):
            speed = Var(Int([1, 1]))
            position = Var(Int([2, 1]))

        class Finished(Place):  # uncoloured
            pass

    the vocabulary holds::

        color[Work]              == Work.Color(progress=Work.progress)
        color[Moving].speed      == Moving.speed
        color[Moving].position   -> (2, 1) array [[Moving.position[0,0]],
                                                  [Moving.position[1,0]]]
        color[Finished]          == Finished.Color()

        functions[Work]          == ((1, 1) array [[Work.progress]],)
        functions[Moving]        == ((1, 1) array [[Moving.speed]],
                                     (2, 1) array [[Moving.position[0,0]],
                                                   [Moving.position[1,0]]])
        functions[Finished]      == ()

    where ``Work.progress`` etc. name ``z3.FuncDeclRef``s from ``token``.
    """

    at: z3.FuncDeclRef
    # quoted: `Place` is imported for type checking only, to avoid an import cycle
    color: "dict[Place, ColorFunctionRecord]"
    extl: dict[Var, ConstArray]
    functions: "dict[Place, tuple[FuncArray, ...]]"

    @property
    def ctx(self):
        return self.at.ctx

    def color_tuple(self, place, token):
        """Return the colour tuple of ``token`` in ``place``.

        One object array of Z3 terms per colour field of ``place``, in
        declaration order; empty for an uncoloured place.
        """
        return tuple(
            _object_array(funcs.shape, lambda i, j, funcs=funcs: funcs[i, j](token))
            for funcs in self.functions[place]
        )

    def extl_tuple(self, place):
        """Return the Z3 constants of ``place``'s external inputs, in constructor order."""
        return tuple(self.extl[var] for var in place.extl)


def _vocabulary(net, token_sort, place_sort, place_names, prime):
    ctx = token_sort.ctx
    at = z3.Function(f"at{prime}", token_sort, place_sort)

    functions = {}
    color = {}
    for place, place_name in zip(net.places, place_names):
        per_field = []
        for field, var in zip(fields(place.Color), place.ctrl):
            shape = _shape(var.dtype)
            field_sort = _z3_sort(var.dtype, ctx)
            name = f"{place_name}.{field.name}"
            per_field.append(_object_array(shape, lambda i, j: z3.Function(
                _element_name(name, shape, i, j) + prime, token_sort, field_sort,
            )))
        functions[place] = tuple(per_field)
        color[place] = place.Color(*(
            funcs[0, 0] if funcs.shape == (1, 1) else funcs for funcs in per_field
        ))

    extl = {}
    for place in net.places:
        for var in place.extl:
            if var in extl:
                continue
            shape = _shape(var.dtype)
            field_sort = _z3_sort(var.dtype, ctx)
            extl[var] = _object_array(shape, lambda i, j: z3.Const(
                _element_name(f"extl{var.id}", shape, i, j) + prime, field_sort,
            ))

    return EPRVocabulary(at=at, color=color, extl=extl, functions=functions)


@dataclass(frozen=True)
class _Signature:
    ctx: z3.Context
    token_sort: z3.SortRef
    place_sort: z3.SortRef
    place_const: "dict[Place | None, z3.ExprRef]"  # enum constants; None is the absent place
    pre: EPRVocabulary
    post: EPRVocabulary


def _signature(net):
    """Declare the sorts and the pre- and post-state vocabularies of ``net``.

    The symbols are declared in a fresh Z3 context.
    """
    ctx = z3.Context()
    token_sort = z3.DeclareSort("token", ctx)
    place_names = _place_names(net.places)
    place_sort, constants = z3.EnumSort("place", [ABSENT, *place_names], ctx=ctx)
    place_const = {None: constants[0], **dict(zip(net.places, constants[1:]))}
    pre = _vocabulary(net, token_sort, place_sort, place_names, prime="")
    post = _vocabulary(net, token_sort, place_sort, place_names, prime="'")
    return _Signature(ctx=ctx, token_sort=token_sort, place_sort=place_sort, place_const=place_const, pre=pre, post=post)


# ---------------------------------------------------------------------------
# Translating user methods
# ---------------------------------------------------------------------------


def _translate(terms, env, ctx):
    """Translate ``terms``, in dependency order, to Z3 terms in ``ctx``.

    ``env`` maps the wires (or ``Var``s) read by ``terms`` but not written by
    them to 2-D object arrays of Z3 terms. Return a new environment that also
    maps each written wire to its translation.
    """
    env = dict(env)
    for term in terms:
        if isinstance(term.itype, Combinatorial.HAVOC):
            # A HAVOC inside a resident update must become a fresh function
            # applied to the token, not a single constant (see the note).
            raise NotImplementedError("HAVOC is not supported in the EPR encoding")
        if len(term.write) != 1:
            raise NotImplementedError(f"terms must write exactly one wire, got {term}")
        result, = smt_z3.eval(term.itype, [env[wire] for wire in term.read])
        if not term.read:
            # `smt.z3` builds literals in Z3's main context
            result = _object_array(result.shape, lambda i, j: result[i, j].translate(ctx))
        env[term.write[0]] = result
    return env


def _placeholders(place, values):
    """Return placeholder expressions for ``place``'s colours, and their bindings.

    The bindings map each placeholder ``Var`` to the corresponding entry of
    ``values``, an object array of Z3 terms per colour field.
    """
    variables = tuple(Var(var.dtype) for var in place.ctrl)
    return tuple(expr(var, theory=LIA) for var in variables), dict(zip(variables, values))


def _input_records(vocab, places, tokens):
    """Return placeholder ``Color`` records for a binding, and their bindings.

    ``tokens`` has one Z3 token term per place in ``places``; each record's
    placeholders are bound to that token's colour tuple in its place.
    """
    if len(tokens) != len(places):
        raise ValueError(f"expected {len(places)} tokens, got {len(tokens)}")
    records, env = [], {}
    for place, token in zip(places, tokens):
        placeholders, bindings = _placeholders(place, vocab.color_tuple(place, token))
        records.append(place.Color(*placeholders))
        env.update(bindings)
    return tuple(records), env


def guard_term(vocab, transition, tokens):
    """Return ``guard_T`` of a binding as a Z3 Boolean over ``vocab``.

    ``tokens`` has one Z3 token term per input place of ``transition``, in
    order. Transitions without a guard (immediate transitions) have the guard
    ``True``.
    """
    guard = getattr(transition, "guard", None)
    if guard is None:
        return z3.BoolVal(True, vocab.ctx)
    records, env = _input_records(vocab, transition.inputs, tokens)
    with collecting() as terms:
        result = _value(guard(*records), BOOL)
    return _translate(terms, env, vocab.ctx)[result.wire][0, 0]


def produce_terms(vocab, transition, tokens):
    """Return ``produce_T`` of a binding over ``vocab``.

    ``tokens`` has one Z3 token term per input place of ``transition``, in
    order. The result has one colour tuple per output place, in order, each
    with one object array of Z3 terms per colour field of the output place.
    It is empty for a transition without outputs.
    """
    produce = getattr(transition, "produce", None)
    if produce is None:
        return ()
    records, env = _input_records(vocab, transition.inputs, tokens)
    with collecting() as terms:
        outputs = produce(*records)
        if not isinstance(outputs, tuple) or len(outputs) != len(transition.outputs):
            raise ValueError("produce must return a tuple aligned with outputs")
        results = []
        for place, color in zip(transition.outputs, outputs):
            if not isinstance(color, place.Color):
                raise TypeError(f"produce must return {place.Color.__name__}")
            results.append(tuple(
                _value(getattr(color, field.name), var.dtype)
                for field, var in zip(fields(color), place.ctrl)
            ))
    env = _translate(terms, env, vocab.ctx)
    return tuple(tuple(env[value.wire] for value in output) for output in results)


def update_terms(vocab, place, token):
    """Return ``update_P`` of ``token``'s colours in ``place`` over ``vocab``.

    The update reads ``vocab``'s external-input constants. Without an
    ``update``, return the token's colour tuple unchanged.
    """
    colour_tuple = vocab.color_tuple(place, token)
    if getattr(place, "update", None) is None:
        return colour_tuple
    colours, env = _placeholders(place, colour_tuple)
    external = tuple(expr(var, theory=LIA) for var in place.extl)
    env.update(zip(place.extl, vocab.extl_tuple(place)))
    with collecting() as terms:
        results = _update(place, colours, external)
    env = _translate(terms, env, vocab.ctx)
    return tuple(env[value.wire] for value in results)
