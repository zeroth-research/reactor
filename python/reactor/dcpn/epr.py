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

``transition_relation`` builds the transition relation from these terms: one
firing per transition and a tick (resident update), each relating the pre- and
post-state vocabularies.

``EPRSystem`` combines the vocabularies, an initial condition and the transition
relation, and checks candidate inductive invariants with
``EPRSystem.check_inductive``, reporting counterexamples to induction. Before
solving, ``_check_fragment`` rejects queries outside the decidable fragment.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

import numpy as np
import torch
import z3

# `ReactorExpr` and `ReactorTerm`: reactor's expressions and terms, as opposed to Z3
# expressions (`z3.ExprRef`)
from ..expr import Expr as ReactorExpr, collecting, expr
from ..reactor import LIA, Combinatorial, Term as ReactorTerm, Var, Wire
from ..smt import z3 as smt_z3
from ..sort import Bool, Int
from .lowering import (
    BOOL, _color_record_to_tuple, _update, _validate_initial_marking, _value,
)

if TYPE_CHECKING:
    from .specs import ColorRecord, Place, Transition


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


def _unique_names(objects, reserved=()):
    """Name each object after its class, suffixing shared or reserved names with ``#k``."""
    names = [type(obj).__name__ for obj in objects]
    counts = Counter(names)
    seen = Counter()
    result = []
    for name in names:
        seen[name] += 1
        if counts[name] > 1 or name in reserved:
            result.append(f"{name}#{seen[name]}")
        else:
            result.append(name)
    return result


# DCPN colours are matrix-valued: their ``Var``s have sorts such as ``Int([2, 1])``.
# Z3 has no matrix sorts, so each matrix element gets its own Z3 function or
# constant, and we keep them in a 2-D numpy object array shaped like the ``Var``'.
#
# 2-D numpy object arrays, holding one Z3 object per matrix element:
# - ``Z3FuncArray``:  a colour function ``z3.FuncDeclRef``
#                     (``token -> Int`` or ``token -> Bool``),
#                     e.g. ``[[Work.progress]]``
# - ``Z3ConstArray``: an external input's ``z3.ExprRef`` constant (Int or Bool)
# - ``Z3TermArray``:  a Z3 term ``z3.ExprRef``, e.g. ``[[Work.progress(t)]]``
type Z3FuncArray = np.ndarray
type Z3ConstArray = np.ndarray
type Z3TermArray = np.ndarray

# The colours of one token in a place, as Z3 terms: the place's colour functions
# applied to the token. One ``Z3TermArray`` per colour field, in declaration
# order, even for a ``[1, 1]`` field; empty for an uncoloured place.
#  E.g. ``([[Work.progress(t)]],)``.
type Z3TokenColors = tuple[Z3TermArray, ...]

# Wires (or ``Var``s, which stand for their latched wire) mapped to their
# translation to Z3.
type Env = dict[Wire | Var, Z3TermArray]


@dataclass(frozen=True)
class EPRVocabulary:
    """The symbols of one state (pre or post) of the encoding.

    Attributes:
        ctx: The Z3 context of all symbols.
        token_sort: The uninterpreted sort of tokens (shared by pre- and post-state).
        place_sort: The enumerated sort of places (shared by pre- and post-state).
        place_const: Maps each place to its constant of ``place_sort``, and
            ``None`` to the constant ``absent`` (shared by pre- and post-state).
        at: Function ``token -> place``; ``absent`` marks an absent token.
        color_functions: Maps each place to its ``Color`` record whose
            fields hold the colour functions, describing the colours of all
            the place's tokens: ``token -> Int`` for an Int field, and
            ``token -> Bool`` for a Bool field. A field of shape ``[1, 1]``
            holds a single function, a larger field a ``Z3FuncArray`` with
            one function per matrix element.
            Use ``token_colors`` for the colours of one token.
        extl: Maps each external-input ``Var`` to an object array of Z3
            constants, one per matrix element.

    Example: for the places::

        class Work(Place):
            progress = Var(Int([1, 1]))

        class Moving(Place):
            speed = Var(Int([1, 1]))
            position = Var(Int([2, 1]))

        class Finished(Place):  # uncoloured
            pass

    the vocabulary holds::

        color_functions[Work]             == Work.Color(progress=Work.progress)
        color_functions[Moving].speed     == Moving.speed
        color_functions[Moving].position  -> (2, 1) array [[Moving.position[0,0]],
                                                           [Moving.position[1,0]]]
        color_functions[Finished]         == Finished.Color()

    where ``Work.progress`` etc. name ``z3.FuncDeclRef``s from ``token``.

    An invariant bounding the progress of every ``Work`` token reads::

        def inv(v):
            t = z3.Const("t", v.token_sort)
            p = v.color_functions[Work].progress
            return z3.ForAll(t, z3.Implies(v.at(t) == v.place_const[Work], p(t) >= 0))
    """

    ctx: z3.Context
    token_sort: z3.SortRef
    place_sort: z3.SortRef
    place_const: "dict[Place | None, z3.ExprRef]"
    at: z3.FuncDeclRef
    extl: dict[Var, Z3ConstArray]
    # user-facing: colour functions per place; `[1, 1]` fields contain their function directly
    color_functions: "dict[Place, ColorRecord]"
    # internal: the same colour functions, but uniform for the encoder:
    # one `Z3FuncArray` per colour field, also for a `[1, 1]` field
    _color_functions_array: "dict[Place, tuple[Z3FuncArray, ...]]" = field(repr=False)

    @classmethod
    def from_net(cls, net, token_sort, place_sort, place_const, prime) -> "EPRVocabulary":
        """Declare the state symbols of ``net`` for one state.

        ``token_sort``, ``place_sort`` and ``place_const`` are the shared
        rigid symbols (see the attributes). The colour functions are named
        after the place constants. Every state symbol's name ends in
        ``prime``: ``""`` for the pre-state and ``"'"`` for the post-state.
        """
        ctx = token_sort.ctx
        at = z3.Function(f"at{prime}", token_sort, place_sort)

        color_functions = {}
        color_functions_array = {}
        for place in net.places:
            place_name = str(place_const[place])
            per_field = []
            for color_field, var in zip(fields(place.Color), place.ctrl):
                shape = _shape(var.dtype)
                field_sort = _z3_sort(var.dtype, ctx)
                name = f"{place_name}.{color_field.name}"
                per_field.append(_object_array(shape, lambda i, j: z3.Function(
                    _element_name(name, shape, i, j) + prime, token_sort, field_sort,
                )))
            color_functions_array[place] = tuple(per_field)
            color_functions[place] = place.Color(*(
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

        return cls(
            ctx=ctx, token_sort=token_sort, place_sort=place_sort, place_const=place_const,
            at=at, color_functions=color_functions, extl=extl,
            _color_functions_array=color_functions_array,
        )

    def token_colors(self, place: "Place", token: z3.ExprRef) -> Z3TokenColors:
        """Return the colours of ``token`` in ``place``, as Z3 terms.

        These are ``place``'s colour functions applied to ``token``: one
        object array of Z3 terms per colour field of ``place``, in declaration
        order; empty for an uncoloured place.
        """
        return tuple(
            _object_array(funcs.shape, lambda i, j, funcs=funcs: funcs[i, j](token))
            for funcs in self._color_functions_array[place]
        )


def _vocabularies(net) -> tuple[EPRVocabulary, EPRVocabulary]:
    """Declare the sorts and the pre- and post-state vocabularies of ``net``.

    The symbols are declared in a fresh Z3 context. Both vocabularies share the
    sorts and the place constants. Return the pair ``(pre, post)``.
    """
    ctx = z3.Context()
    token_sort = z3.DeclareSort("token", ctx)
    place_names = [ABSENT, *_unique_names(net.places, reserved=(ABSENT,))]
    place_sort, constants = z3.EnumSort("place", place_names, ctx=ctx)
    place_const = {None: constants[0], **dict(zip(net.places, constants[1:]))}
    pre = EPRVocabulary.from_net(net, token_sort, place_sort, place_const, prime="")
    post = EPRVocabulary.from_net(net, token_sort, place_sort, place_const, prime="'")
    return pre, post


# ---------------------------------------------------------------------------
# Translating user methods
# ---------------------------------------------------------------------------
#
# The user methods ``guard``, ``produce`` and ``update`` are ordinary Python
# code, but they receive symbolic colours, reactor ``Expr``s instead of values,
# and build a reactor ``Term`` and record it in the active ``collecting()``
# collector.
#
# To obtain the methods' results as Z3 terms over the EPR vocabulary, we
#
# 1. call the method on fresh ``Var``s (placeholders) for each argument;
# 2. collect the reactor ``Term``s that the call builds, in dependency order;
# 3. translate them to Z3 terms with ``_translate``, starting from an
#    environment that maps each placeholder to its corresponding Z3 expression.
#
# The translation of the method's result wire is then a Z3 term over the
# colour functions and external-input constants of the vocabulary. For
# example, a guard ``token.progress >= 3`` on a binding ``(a,)`` from
# ``Work`` becomes the Z3 term ``Work.progress(a) >= 3``.


def _translate(
    terms: Iterable[ReactorTerm], env: Mapping[Wire | Var, Z3TermArray], ctx: z3.Context,
) -> Env:
    """Translate ``terms``, in dependency order, to Z3 terms in ``ctx``.

    ``env`` maps the wires (or ``Var``s) read by ``terms`` to 2-D object arrays
    of Z3 terms. Return a new environment that also maps each written wire to
    its translation.
    """
    env = dict(env)
    for term in terms:
        if isinstance(term.itype, Combinatorial.HAVOC):
            # TODO: HAVOC must be modeled with a fresh function or constant
            raise NotImplementedError("HAVOC is not supported in the EPR encoding")
        if len(term.write) != 1:
            raise NotImplementedError(f"terms must write exactly one wire, got {term}")
        result, = smt_z3.eval(term.itype, [env[wire] for wire in term.read])
        if not term.read:
            # Translate literals (= terms without reads)
            # created by `smt.z3` in Z3's main context.
            result = _object_array(result.shape, lambda i, j: result[i, j].translate(ctx))
        env[term.write[0]] = result
    return env


def _placeholders(
    place: "Place", z3_colors: Z3TokenColors,
) -> tuple[tuple[ReactorExpr, ...], dict[Var, Z3TermArray]]:
    """Return placeholder ``Expr``s for one token's colours in ``place``.

    For example, for ``place = Work`` and ``z3_colors = ([[Work.progress(a)]],)``,
    the placeholders are ``(p,)`` for a fresh ``Var`` ``p``, and the
    environment maps ``p`` to ``[[Work.progress(a)]]``.

    Args:
        place: The place whose colour fields the placeholders stand for.
        z3_colors: The token's colours in ``place``, as Z3 terms: one object
            array per colour field, in declaration order.

    Returns:
        A pair of the placeholders and the environment for ``_translate``.
        The placeholders are reactor ``Expr``s backed by a fresh ``Var`` per
        colour field of ``place``, in declaration order. The environment maps
        each fresh ``Var`` to the corresponding entry of ``z3_colors``.
    """
    variables = tuple(Var(var.dtype) for var in place.ctrl)
    return tuple(expr(var, theory=LIA) for var in variables), dict(zip(variables, z3_colors))


def _input_colors(
    vocab: EPRVocabulary, input_places: "Sequence[Place]", z3_tokens: Sequence[z3.ExprRef],
) -> "tuple[tuple[ColorRecord, ...], Env]":
    """Prepare the arguments for calling ``guard`` or ``produce`` on a binding.

    For example, for ``input_places = (Work, Work)`` and ``z3_tokens = (a, b)``,
    produce fresh placeholder ``Var``s ``p_a`` and ``p_b``, and return the
    input colours ``Work.Color(progress=p_a)`` and ``Work.Color(progress=p_b)``
    and the environment mapping reactor ``Var`` ``p_a`` to the Z3 term
    ``[[Work.progress(a)]]`` and ``p_b`` to ``[[Work.progress(b)]]``.

    Args:
        vocab: The vocabulary over which the state is described.
        input_places: The input places of a transition, in order.
        z3_tokens: The symbolic binding: one Z3 term of sort ``token`` per
            place in ``input_places``, in the same order.

    Returns:
        A pair of the input colours and the environment for ``_translate``.
        The input colours contain one ``Color`` record of placeholder ``Expr``s
        per place in ``input_places``, to pass to the user method. The environment
        maps each placeholder ``Var`` to its token's colour as an object array
        of Z3 terms.
    """
    if len(z3_tokens) != len(input_places):
        raise ValueError(f"expected {len(input_places)} tokens, got {len(z3_tokens)}")
    input_placeholders, env = [], {}
    for place, token in zip(input_places, z3_tokens):
        z3_colors = vocab.token_colors(place, token)
        placeholders, token_env = _placeholders(place, z3_colors)
        input_placeholders.append(place.Color(*placeholders))
        env.update(token_env)
    return tuple(input_placeholders), env


def guard_term(
    vocab: EPRVocabulary, transition: "Transition", z3_binding: Sequence[z3.ExprRef],
) -> z3.BoolRef:
    """Return the transition's ``guard`` for the binding ``z3_binding``, containing
    one token per input place of ``transition``.

    Args:
        vocab: The state whose colour functions the guard reads.
        transition: The transition whose ``guard`` is evaluated.
        z3_binding: The symbolic binding: one Z3 term of sort ``token`` per
            input place, in the order of ``transition.inputs``. The terms are
            constants or bound variables that stand for tokens, not concrete
            tokens.

    Returns:
        ``transition.guard`` evaluated on the tokens' colours, where each
        token's colours are read from the colour functions of its input place
        in ``vocab``.
        ``True`` for a transition without ``guard`` (= an immediate transition).
    """
    guard = getattr(transition, "guard", None)
    if guard is None:
        return z3.BoolVal(True, vocab.ctx)
    # evaluate `guard` over placeholder reactor `Expr`s
    expr_colors, env = _input_colors(vocab, transition.inputs, z3_binding)
    with collecting() as terms:
        result = _value(guard(*expr_colors), BOOL)
    # then translate it into Z3 terms
    return _translate(terms, env, vocab.ctx)[result.wire][0, 0]


def produce_terms(
    vocab: EPRVocabulary, transition: "Transition", z3_binding: Sequence[z3.ExprRef],
) -> tuple[Z3TokenColors, ...]:
    """Return the colours of the new tokens that the transition's ``produce``
    creates for the binding ``z3_binding``.

    Args:
        vocab: The state whose colour functions ``produce`` reads.
        transition: The transition whose ``produce`` is evaluated.
        z3_binding: The symbolic binding: one Z3 term of sort ``token`` per
            input place, in the order of ``transition.inputs``. The terms are
            constants or bound variables that stand for tokens, not concrete
            tokens.

    Returns:
        Returns the output colours, one per output place, in the order of
        ``transition.outputs``; ``()`` for a transition without ``produce`` (=
        without outputs). That is, ``transition.produce`` evaluated on the
        tokens' colours, where each token's colours are read from the colour
        functions of its input place in ``vocab``.
    """
    produce = getattr(transition, "produce", None)
    if produce is None:
        return ()
    # evaluate `produce` over placeholder reactor `Expr`s
    expr_colors, env = _input_colors(vocab, transition.inputs, z3_binding)
    with collecting() as terms:
        outputs: tuple[ColorRecord, ...] = produce(*expr_colors)
        # turn the tuple of color records into a list of tuples of reactor `Expr`s
        results: list[tuple[ReactorExpr, ...]] = [
            tuple(
                _value(value, var.dtype)
                for value, var in zip(_color_record_to_tuple(color), place.ctrl)
            )
            for place, color in zip(transition.outputs, outputs)
        ]
    # then translate the produced colours into Z3 terms
    translation = _translate(terms, env, vocab.ctx)
    return tuple(tuple(translation[value.wire] for value in output) for output in results)


def update_terms(vocab: EPRVocabulary, place: "Place", z3_token: z3.ExprRef) -> Z3TokenColors:
    """Return the colours of ``z3_token`` after the resident ``update`` of ``place``.

    Args:
        vocab: The state whose colour functions and external-input constants
            ``update`` reads.
        place: The place whose ``update`` is evaluated.
        z3_token: The token whose colours in ``place`` are updated: a Z3 term
            of sort ``token``. It is a constant or bound variable that stands
            for a token, not a concrete token.

    Returns:
        Returns the token's evolved colours; unchanged for a place without
        ``update``. That is, ``place.update`` evaluated on the token's colours,
        read from ``place``'s colour functions in ``vocab``, and on ``vocab``'s
        constants for ``place``'s external inputs.
    """
    z3_colors = vocab.token_colors(place, z3_token)
    if getattr(place, "update", None) is None:
        return z3_colors
    # evaluate `update` over placeholder reactor `Expr`s
    placeholders, env = _placeholders(place, z3_colors)
    external = tuple(expr(var, theory=LIA) for var in place.extl)
    env.update((var, vocab.extl[var]) for var in place.extl)
    with collecting() as terms:
        results = _update(place, placeholders, external)
    # then translate the updated colours into Z3 terms
    translation = _translate(terms, env, vocab.ctx)
    return tuple(translation[value.wire] for value in results)


# ---------------------------------------------------------------------------
# Transition relation
# ---------------------------------------------------------------------------
#
# The transition relation is a disjunction of one firing per transition and one
# tick (resident update):
#
#     TR = Fire_T1 or ... or Fire_Tn or Tick
#
# Each firing chooses a binding of input tokens and fresh output tokens using
# existential quantification. The relation occurs only as the hypothesis of a
# verification condition, so we Skolemize up front: each firing gets its own
# constants for its binding and its outputs. This gives us model names for the
# tokens that fire in a firing.
#
# The post-state is defined by one universal ``forall t`` per firing or tick:
# the post-state place and colours of every token ``t``, as an ``If`` chain over
# the Skolem constants. Since the bound and produced tokens are pairwise
# distinct, the chain also states that every other token is unchanged (the
# frame).


def _equal(left: Z3TermArray, right: Z3TermArray) -> list[z3.BoolRef]:
    """Return the element-wise equalities between two arrays of Z3 terms."""
    return [lhs == rhs for lhs, rhs in zip(left.flat, right.flat)]


def _ite(condition: z3.BoolRef, then: Z3TermArray, otherwise: Z3TermArray) -> Z3TermArray:
    """Return the element-wise ``If(condition, then, otherwise)`` of two arrays."""
    return _object_array(then.shape, lambda i, j: z3.If(condition, then[i, j], otherwise[i, j]))


def _distinct(ctx: z3.Context, terms: Sequence[z3.ExprRef]) -> z3.BoolRef:
    """Return that ``terms`` are pairwise distinct; ``True`` for fewer than two terms."""
    return z3.Distinct(*terms) if len(terms) > 1 else z3.BoolVal(True, ctx)


@dataclass(frozen=True)
class Firing:
    """The firing of one transition: a disjunct of the transition relation.

    Attributes:
        transition: The transition that fires.
        inputs: The Skolem constants for the consumed tokens, one per input
            place, in the order of ``transition.inputs``.
        outputs: The Skolem constants for the produced tokens, one per output
            place, in the order of ``transition.outputs``.
        formula: The firing, over the pre- and post-state vocabularies.
    """

    transition: "Transition"
    inputs: tuple[z3.ExprRef, ...]
    outputs: tuple[z3.ExprRef, ...]
    formula: z3.BoolRef


def _firing(
    pre: EPRVocabulary, post: EPRVocabulary, places: "Sequence[Place]",
    transition: "Transition", name: str,
) -> Firing:
    """Return the firing of ``transition``."""

    ctx, absent = pre.ctx, pre.place_const[None]
    inputs = tuple(
        z3.Const(f"{name}.in{i}", pre.token_sort) for i in range(len(transition.inputs))
    )
    outputs = tuple(
        z3.Const(f"{name}.out{j}", pre.token_sort) for j in range(len(transition.outputs))
    )

    # The post-state is defined for an arbitrary token `t`:
    #     ∀ t. at'(t) == ... and P.x'(t) == ... and ...
    t = z3.Const("t", pre.token_sort)

    # post-state place: consumed tokens become absent, produced tokens reside
    # in their output place, all other tokens stay in their place. With `at'`
    # the post-state's `at` (`post.at`), the place equation is
    #
    #   at'(t) == If(t == out{m-1}, O_{m-1}, ... If(t == out0, O_0,
    #               If(t == in{k-1}, absent, ... If(t == in0, absent,
    #                 at(t))))))
    #
    # e.g. for `Complete` (Work -> Finished):
    #
    #   at'(t) == If(t == Complete.out0, Finished, If(t == Complete.in0, absent, at(t)))
    place_ite_chain = pre.at(t)  # <- frame rule: all other tokens remain at their old place
    for bound_token in inputs:
        place_ite_chain = z3.If(t == bound_token, absent, place_ite_chain)
    for bound_token, place in zip(outputs, transition.outputs):
        place_ite_chain = z3.If(t == bound_token, pre.place_const[place], place_ite_chain)
    place_equation = post.at(t) == place_ite_chain

    # post-state colours: produced tokens get their produced colours, all other
    # colours are unchanged.
    #
    # For each place `P`, colour field `x` of `P` and matrix element of `x`, we
    # construct an ite-chain over the outputs `out_0, ..., out_{m-1}` (in order) that
    # go to `P`, and equate it with the post-state colour (shown for a `[1, 1]`
    # field; a larger field has one such equation per element):
    #
    #   P.x'(t) == If(t == out_{m-1}, produce_{m-1}.x, ... If(t == out_0, produce_0.x,
    #                P.x(t)))
    #
    # where `produce_j.x` is field `x` of the colours that `produce` gives output
    # `j`. A place that no output goes to gets `P.x'(t) == P.x(t)`.
    color_equations = []
    new_colors = produce_terms(pre, transition, inputs)
    for place in places:
        # `color_ite_chains` is the post-state value of `place`'s colour functions
        # at token `t`, i.e. the right-hand sides of `P.x'(t) == ...`: one array
        # per colour field, holding one ite-chain per matrix element.
        color_ite_chains: Z3TokenColors = pre.token_colors(place, t)
        for output_token, output_place, output_colors in zip(
            outputs, transition.outputs, new_colors,
        ):
            if output_place is place:
                color_ite_chains = tuple(
                    _ite(t == output_token, produced, chain)
                    for produced, chain in zip(output_colors, color_ite_chains)
                )
        for lhs, rhs in zip(post.token_colors(place, t), color_ite_chains):
            color_equations += _equal(lhs, rhs)

    formula = z3.And(
        # input and output bindings are distinct skolemized constants
        _distinct(ctx, inputs),
        _distinct(ctx, outputs),
        # the inputs are in the input places
        *(pre.at(token) == pre.place_const[place]
          for place, token in zip(transition.inputs, inputs)),
        # the outputs are fresh tokens
        *(pre.at(token) == absent for token in outputs),
        # the binding is enabled
        guard_term(pre, transition, inputs),
        # ∀ t. at'(t) == ... and P.x'(t) == ... and ...
        z3.ForAll([t], z3.And(place_equation, *color_equations)),
    )
    return Firing(transition=transition, inputs=inputs, outputs=outputs, formula=formula)


def _tick(pre: EPRVocabulary, post: EPRVocabulary, net) -> z3.BoolRef:
    """Return the tick: if no transition is enabled, every token runs its resident place's ``update``.

    A tick is possible only if no transition is enabled (urgency). Every token
    stays in its place; its colours evolve by the place's ``update``.
    Its colours in all other places remain unchanged.
    """

    # no transition is enabled for any binding (urgency):
    disabled = []
    for transition in net.transitions:
        binding = tuple(z3.Const(f"b{i}", pre.token_sort) for i in range(len(transition.inputs)))
        # the binding is enabled (as in `_firing`)
        enabled = z3.And(
            _distinct(pre.ctx, binding),
            *(pre.at(token) == pre.place_const[place]
              for place, token in zip(transition.inputs, binding)),
            guard_term(pre, transition, binding),
        )
        not_enabled = z3.Not(enabled)
        # quantify binding if the transition has inputs
        disabled.append(z3.ForAll(list(binding), not_enabled) if binding else not_enabled)
    # `none_enabled` holds iff every transition is disabled for every binding
    none_enabled = z3.And(*disabled, pre.ctx)

    # The post-state is defined for an arbitrary token `t`:
    #     ∀ t. at'(t) == ... and P.x'(t) == ... and ...
    t = z3.Const("t", pre.token_sort)

    # post-state place: every token stays in its place:
    #   at'(t) == at(t)
    place_equation = post.at(t) == pre.at(t)

    # post-state colours: a token's colours in its resident place evolve by the
    # place's `update`; its colours in all other places are unchanged.
    #
    # For each place `P`, colour field `x` of `P` and matrix element of `x`
    # (shown for a `[1, 1]` field):
    #
    #   P.x'(t) == If(at(t) == P, update_P(colours of t in P, extl_P).x, P.x(t))
    #
    # where a place without `update` has `update_P(...).x == P.x(t)`. E.g. for
    # `Work` (progress increases by the external input `increment`):
    #
    #   Work.progress'(t) == If(at(t) == Work, Work.progress(t) + increment,
    #                           Work.progress(t))
    color_equations = []
    for place in net.places:
        resident = pre.at(t) == pre.place_const[place]
        post_colors = post.token_colors(place, t)
        updated_colors = update_terms(pre, place, t)
        unchanged_colors = pre.token_colors(place, t)
        # one colour field of `place` at a time
        for post_color, updated_color, unchanged_color in zip(
            post_colors, updated_colors, unchanged_colors,
        ):
            color_equations += _equal(post_color, _ite(resident, updated_color, unchanged_color))

    return z3.And(
        # no transition is enabled (transition urgency)
        none_enabled,
        # the post-state is defined for an arbitrary token `t`:
        #     ∀ t. at'(t) == ... and P.x'(t) == ... and ...
        z3.ForAll([t], z3.And(place_equation, *color_equations)),
    )


@dataclass(frozen=True)
class TransitionRelation:
    """The transition relation of a net, as its disjuncts.

    Attributes:
        firings: Firings keyed by their transition.
        tick: The tick (resident update).
    """

    firings: "dict[Transition, Firing]"
    tick: z3.BoolRef

    @property
    def formula(self) -> z3.BoolRef:
        """The transition relation: the disjunction of the tick and all firings."""
        return z3.Or(self.tick, *(firing.formula for firing in self.firings.values()))


def transition_relation(net, pre: EPRVocabulary, post: EPRVocabulary) -> TransitionRelation:
    """Return the transition relation of ``net`` over the vocabularies ``pre`` and ``post``."""
    firings = {
        transition: _firing(pre, post, net.places, transition, name)
        for name, transition in zip(_unique_names(net.transitions), net.transitions)
    }
    return TransitionRelation(firings=firings, tick=_tick(pre, post, net))


# ---------------------------------------------------------------------------
# Initial states
# ---------------------------------------------------------------------------


def _zero(dtype):
    """Return the zero (or False) tensor of an LIA colour sort."""
    match dtype:
        case Int(shape):
            return torch.zeros(list(shape), dtype=torch.int64)
        case Bool(shape):
            return torch.zeros(list(shape), dtype=torch.bool)
    raise TypeError(f"LIA colors must be Int or Bool, got {dtype}")


def _initial_marking(net, pre: EPRVocabulary, initial_marking) -> z3.BoolRef:
    """Return the initial condition of a concrete marking, over the pre-state.

    ``initial_marking`` has one entry ``(place, {colour_field: value, ...})``
    per token; omitted colour fields are zero or False.

    Each resident token becomes an SMT constant ``init0, init1, ...``.
    """
    resident = [_validate_initial_marking(net, entry) for entry in initial_marking]
    tokens = tuple(z3.Const(f"init{i}", pre.token_sort) for i in range(len(resident)))

    # initial tokens are distinct
    conjuncts = [_distinct(pre.ctx, tokens)]

    # initial tokens have the given place and colours
    for token, (place, colors) in zip(tokens, resident):
        conjuncts.append(pre.at(token) == pre.place_const[place])
        # translate the given (or zero) colour literals to Z3
        with collecting() as terms:
            values = [
                _value(colors.get(color_field.name, _zero(var.dtype)), var.dtype)
                for color_field, var in zip(fields(place.Color), place.ctrl)
            ]
        translation = _translate(terms, {}, pre.ctx) # env={} since we have only literals
        for color, value in zip(pre.token_colors(place, token), values):
            conjuncts += _equal(color, translation[value.wire])

    # all other tokens are absent:
    #   ∀ t. (t != init0 ∧ t != init1 ∧ ...) -> at(t) == absent
    t = z3.Const("t", pre.token_sort)
    is_other = z3.And(*(t != token for token in tokens), pre.ctx)
    conjuncts.append(z3.ForAll([t], z3.Implies(is_other, pre.at(t) == pre.place_const[None])))

    return z3.And(*conjuncts)


# ---------------------------------------------------------------------------
# Decidable fragment
# ---------------------------------------------------------------------------
#
# A query is decidable if it is stratified many-sorted EPR: its sort graph, with
# an edge `S -> S'` for every function with an argument of sort `S` and result
# sort `S'`, and for every existential `exists y: S'` in the scope of a
# universal `forall x: S` after negation normal form (Skolemization turns `y`
# into a function `S -> S'`), must be acyclic. Moreover, arithmetic may only
# occur on the leaves of uninterpreted functions, so we only allow quantifiers
# over the uninterpreted sort `token`.
#
# We compute the sort graph without converting to negation normal form: a
# quantifier's polarity (positive, negative, or both, e.g. under `==` of
# Booleans) determines whether it is effectively universal (`forall` in positive
# or `exists` in negative polarity) or existential (the other two cases).


class FragmentError(ValueError):
    """A query lies outside the decidable fragment (see ``_check_fragment``)."""


def _check_fragment(query: z3.BoolRef) -> None:
    """Check that ``query`` lies in the decidable fragment.

    Raises:
        FragmentError: If ``query`` quantifies over a sort other than an
            uninterpreted sort (e.g. ``Int`` or ``place``), or if its sort graph
            has a cycle (e.g. a ``forall t. exists u.`` alternation over tokens).
    """
    edges: dict[str, set[str]] = {}
    seen = set()

    def visit(term: z3.ExprRef, polarity: int, universals: tuple[str, ...]) -> None:
        # `polarity` is 1 (positive), -1 (negative) or 0 (both); `universals`
        # are the sorts of the effectively universal variables in scope

        # Z3 terms are shared DAGs; visit each subterm once per context (=
        # polarity and universals), to avoid unfolding the DAG
        key = (term.get_id(), polarity, universals)
        if key in seen:
            return
        seen.add(key)

        if z3.is_quantifier(term):
            if term.is_lambda():
                raise FragmentError("lambda terms are not supported")
            if polarity == 0:
                # in both polarities, the quantifier is both universal and existential
                visit(term, 1, universals)
                visit(term, -1, universals)
                return
            sorts = [term.var_sort(i) for i in range(term.num_vars())]
            for sort in sorts:
                if sort.kind() != z3.Z3_UNINTERPRETED_SORT:
                    raise FragmentError(
                        f"quantifier over sort {sort}: only tokens may be quantified"
                    )
            if term.is_forall() == (polarity > 0):  # effectively universal
                visit(term.body(), polarity, universals + tuple(str(sort) for sort in sorts))
            else:  # effectively existential: Skolemized over the universals in scope
                for universal in universals:
                    # add edges universal -> { *sorts }
                    edges.setdefault(universal, set()).update(str(sort) for sort in sorts)
                visit(term.body(), polarity, universals)
        elif z3.is_app(term):
            decl = term.decl()
            if decl.kind() == z3.Z3_OP_UNINTERPRETED:
                for i in range(decl.arity()):
                    # add edge domain(i) -> range
                    edges.setdefault(str(decl.domain(i)), set()).add(str(decl.range()))

            children = term.children()
            match decl.kind():
                case z3.Z3_OP_NOT:
                    polarities = [-polarity]
                case z3.Z3_OP_AND | z3.Z3_OP_OR:
                    polarities = [polarity] * len(children)
                case z3.Z3_OP_IMPLIES:
                    polarities = [-polarity, polarity]
                case z3.Z3_OP_ITE:
                    polarities = [0, polarity, polarity]
                case _:
                    # e.g. `==` of Booleans: both polarities; other children are terms
                    polarities = [0] * len(children)
            for child, child_polarity in zip(children, polarities):
                visit(child, child_polarity, universals)
        else:
            # `term` is a bound variable: a leaf without edges or children
            assert z3.is_var(term), f"unexpected term {term}"

    visit(query, 1, ())

    cycle = _find_cycle(edges)
    if cycle is not None:
        raise FragmentError(
            f"the sort graph has a cycle, {' -> '.join(cycle)}, so the query is not "
            "stratified (e.g. a forall-exists alternation over tokens)"
        )


def _find_cycle(edges: dict[str, set[str]]) -> list[str] | None:
    """Return a cycle of the graph ``edges`` as a path ``[n, ..., n]``, or ``None``."""
    visiting, done = set(), set()
    path = []

    # Depth-first search, with the usual three node states: unvisited; `visiting`,
    # i.e. on the current search path `path` (from the search's start node to
    # `node`); and `done`, i.e. fully explored without finding a cycle. An edge
    # back to a `visiting` node closes a cycle, which is the part of `path` from
    # that node on. An edge to a `done` node cannot lead to a cycle, so it is
    # skipped. The outer loop starts a search from every node not yet `done`, so
    # every node is visited once: O(nodes + edges). Successors are sorted only
    # to make the reported cycle deterministic.
    def search(node):
        visiting.add(node)
        path.append(node)
        for successor in sorted(edges.get(node, ())):
            if successor in visiting:
                # closing a cycle
                return path[path.index(successor):] + [successor]
            if successor not in done:
                # explore `successor`; `done` successors are skipped, since
                # their subtree is fully explored
                cycle = search(successor)
                if cycle is not None:
                    return cycle
        visiting.remove(node)
        done.add(node)
        path.pop()
        return None

    for node in sorted(edges):
        if node not in done:
            cycle = search(node)
            if cycle is not None:
                return cycle
    return None


# ---------------------------------------------------------------------------
# Checking inductive invariants
# ---------------------------------------------------------------------------
#
# Given a candidate invariant `Inv` and a safety property `Safe`, both callables
# over a vocabulary, we check the validity of
#
#     Init -> Inv,    Inv and TR -> Inv',    Inv -> Safe
#
# as the unsatisfiability of their negations. Consecution is checked one
# disjunct of the transition relation at a time.

# A token's state: its place (``None`` if absent) and its colours there, by
# field name; a ``[1, 1]`` colour is a scalar, a larger one a nested list.
type TokenState = tuple["Place | None", dict[str, object]]

# A state of the net: the state of each present token, keyed by the token's name
# in the Z3 model (e.g. ``token!val!0``).
type State = dict[str, TokenState]


@dataclass(frozen=True)
class Counterexample:
    """A counterexample to induction, decoded from a Z3 model.

    Attributes:
        check: The check that fails: ``"initiation"`` (``Init -> Inv``),
            ``"consecution"`` (``Inv and TR -> Inv'``) or ``"safety"``
            (``Inv -> Safe``).
        firing: For a consecution failure, the firing that leaves the
            invariant, or ``None`` if it is the tick; ``None`` for the other
            checks.
        pre: The (initial, for initiation) state that violates the property.
            For consecution, the state before the step.
        post: For consecution, the state after the step; ``None`` otherwise.
        inputs: For a firing, the names of its consumed tokens, in the order
            of the transition's inputs; ``()`` otherwise.
        outputs: For a firing, the names of its produced tokens, in the order
            of the transition's outputs; ``()`` otherwise.
    """

    check: str
    firing: Firing | None
    pre: State
    post: State | None = None
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()


def _decode_value(model: z3.ModelRef, term: z3.ExprRef) -> bool | int:
    """Return the value of a Bool or Int term in ``model`` as a Python value."""
    value = model.eval(term, model_completion=True)
    return z3.is_true(value) if z3.is_bool(value) else value.as_long()


def _decode_state(model: z3.ModelRef, vocab: EPRVocabulary) -> State:
    """Return the present tokens of ``vocab``'s state in ``model``."""
    universe = model.get_universe(vocab.token_sort) or []
    places = {str(const): place for place, const in vocab.place_const.items()}
    state = {}
    for token in universe:
        place = places[str(model.eval(vocab.at(token), model_completion=True))]
        if place is None:
            # skip absent tokens
            continue
        colors = {}
        for color_field, values in zip(fields(place.Color), vocab.token_colors(place, token)):
            decoded = [[_decode_value(model, value) for value in row] for row in values]
            colors[color_field.name] = decoded[0][0] if values.shape == (1, 1) else decoded
        state[str(token)] = (place, colors)
    return state


@dataclass(frozen=True)
class EPRSystem:
    """The EPR encoding of a net: vocabularies, initial condition and transitions.

    Attributes:
        net: The encoded net.
        pre: The pre-state vocabulary.
        post: The post-state vocabulary.
        initial: The initial condition, over ``pre``.
        transitions: The transition relation, over ``pre`` and ``post``.
    """

    net: object
    pre: EPRVocabulary
    post: EPRVocabulary
    initial: z3.BoolRef
    transitions: TransitionRelation

    @classmethod
    def from_net(cls, net, initial=()) -> "EPRSystem":
        """Encode ``net`` with an initial condition.

        Args:
            net: The net, a ``DCPN``.
            initial: Either a concrete marking, with one entry
                ``(place, {field: value})`` per token. Or a callable taking
                the pre-state vocabulary and returning a Z3 Boolean, for
                parameterized initial states. Defaults to the empty
                marking.
        """
        pre, post = _vocabularies(net)

        # init
        if callable(initial):
            initial_condition = initial(pre)
        else:
            initial_condition = _initial_marking(net, pre, initial)

        # transition relation
        transitions = transition_relation(net, pre, post)

        return cls(net=net, pre=pre, post=post, initial=initial_condition, transitions=transitions)

    def check_inductive(self, inv, safe=None) -> Counterexample | None:
        """Check that ``inv`` is an inductive invariant that implies ``safe``.

        Args:
            inv: The candidate invariant: a callable taking a vocabulary and
                returning a Z3 Boolean. It is applied to ``pre`` and ``post``.
            safe: An optional safety property, a callable as ``inv``, applied
                to ``pre``.

        Returns:
            ``None`` if all checks pass, i.e. ``inv`` is inductive (and implies
            ``safe``, if given). Otherwise, the counterexample of the first
            failing check.

        Raises:
            FragmentError: If a check's query lies outside the decidable
                fragment, e.g. because ``inv`` has a ``forall``-``exists``
                alternation over tokens (see ``_check_fragment``). All queries
                are checked before any is solved.
            RuntimeError: If Z3 returns ``unknown`` for a check. The checks are
                decidable in the fragment, so this is not expected.
        """
        inv_pre, inv_post = inv(self.pre), inv(self.post)
        checks = [("initiation", None, z3.And(self.initial, z3.Not(inv_pre)))]
        for firing in self.transitions.firings.values():
            consecution = z3.And(inv_pre, firing.formula, z3.Not(inv_post))
            checks.append(("consecution", firing, consecution))
        consecution = z3.And(inv_pre, self.transitions.tick, z3.Not(inv_post))
        checks.append(("consecution", None, consecution))
        if safe is not None:
            checks.append(("safety", None, z3.And(inv_pre, z3.Not(safe(self.pre)))))
        for _, _, query in checks:
            _check_fragment(query)

        for check, firing, query in checks:
            solver = z3.Solver(ctx=self.pre.ctx)
            # model-based quantifier instantiation (Ge and de Moura, 2009)
            # is complete for the EPR fragment with LIA leaves
            solver.set("mbqi", True)
            solver.add(query)
            result = solver.check()
            if result == z3.unknown:
                raise RuntimeError(
                    f"Z3 returned unknown for the {check} check: {solver.reason_unknown()}"
                )
            if result == z3.sat:
                return self._counterexample(solver.model(), check, firing)
        return None

    def _counterexample(self, model: z3.ModelRef, check: str, firing: Firing | None):
        """Decode a model of a failing check into a ``Counterexample``."""
        pre = _decode_state(model, self.pre)

        # initiation or safety
        if check != "consecution":
            return Counterexample(check=check, firing=None, pre=pre)

        # consecution
        post = _decode_state(model, self.post)
        if firing is None:
            # consecution: tick
            return Counterexample(check=check, firing=None, pre=pre, post=post)

        # consectuion: transition firing
        def names(tokens):
            return tuple(str(model.eval(token, model_completion=True)) for token in tokens)

        return Counterexample(
            check=check, firing=firing, pre=pre, post=post,
            inputs=names(firing.inputs), outputs=names(firing.outputs),
        )
