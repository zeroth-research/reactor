"""Tests for `reactor.builder` (the term builder used by the gym / SMV / analyzer front-ends)."""

import pytest
import torch

from reactor import T, Wire, real
from reactor.real import Real
from reactor.int import Int
from reactor.word import Word
from reactor.builder import builder_for, RealTermBuilder, WordTermBuilder
from reactor.eval import eval_itype


@pytest.mark.parametrize("sort,dtype", [
    (Real, torch.float32),
    (Int, torch.int64),
])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_mul_multiplies_pointwise(sort, dtype, n):
    builder = builder_for(sort)
    x = Wire(sort([n, 1]))
    const = builder.const(torch.full((n, 1), 3, dtype=dtype))

    term = builder.mul(const, x)

    vals = torch.arange(1, n + 1, dtype=dtype).reshape(n, 1)
    out = eval_itype(term.itype, [torch.full((n, 1), 3, dtype=dtype), vals], term.write[0].dtype)[0]
    assert out.flatten().tolist() == [3 * v for v in range(1, n + 1)]


@pytest.mark.parametrize("sort,dtype", [(Real, torch.float64), (Int, torch.int64)])
def test_const_takes_the_numeric_sort(sort, dtype):
    term = builder_for(sort).const(torch.tensor([[3]]))
    assert term.write[0].dtype == sort([1, 1])
    assert term.itype.tensor.dtype == dtype


def test_word_constants_must_fit_in_their_width():
    builder = builder_for(Word)
    # of the width of the builder, without a codomain
    assert builder.const(torch.tensor([[5]])).itype.tensor.item() == 5
    with pytest.raises(ValueError):
        builder.const(torch.tensor([[1e30]]))
    # of the width of the codomain, in its unsigned or two's complement reading
    byte = Wire(Word(8, [1, 1]))
    for value in [255, -128]:
        assert builder.const(torch.tensor([[value]]), output_wire=byte).itype.tensor.item() == value
    for value in [256, -129]:
        with pytest.raises(ValueError):
            builder.const(torch.tensor([[value]]), output_wire=byte)
    # and of no codomain past 64 bits
    with pytest.raises(ValueError):
        builder.const(torch.tensor([[5]]), output_wire=Wire(Word(65, [1, 1])))


def test_the_width_of_a_word_builder_is_at_most_64():
    assert WordTermBuilder().width == 64 and WordTermBuilder(64).width == 64
    with pytest.raises(ValueError):
        WordTermBuilder(65)


def _real(degree):
    """The `[2, 3]` real matrices of `degree`: `T` applied `degree` times to plain ones."""
    sort = Real([2, 3])
    for _ in range(degree):
        sort = T(sort)
    return sort


@pytest.mark.parametrize("p,q", [(1, 1), (1, 0), (0, 1)])
def test_mul_adds_the_degrees_of_reals(p, q):
    builder = builder_for(Real)
    x, y = Wire(_real(p)), Wire(_real(q))

    term = builder.mul(x, y)

    assert term.itype == real.Mul([_real(p), _real(q)])
    assert term.write[0].dtype == _real(p + q)


def test_transpose_keeps_the_degree_of_reals():
    term = RealTermBuilder().transpose(Wire(T(Real([2, 3]))))
    assert term.write[0].dtype == T(Real([3, 2]))


def test_linear_keeps_the_degree_of_reals():
    terms = RealTermBuilder().linear(Wire(T(Real([1, 2]))), torch.ones(3, 2), torch.zeros(3))
    assert [t.write[0].dtype for t in terms] == [T(Real([2, 1])), T(Real([3, 1])), T(Real([1, 3]))]


def test_add_keeps_the_degree_of_reals():
    builder = builder_for(Real)
    x, y = Wire(T(Real([2, 3]))), Wire(T(Real([2, 3])))

    term = builder.add(x, y)

    assert term.itype == real.Add([T(Real([2, 3]))] * 2)
    assert term.write[0].dtype == T(Real([2, 3]))


@pytest.mark.parametrize("op", [RealTermBuilder.add, RealTermBuilder.sub])
def test_reals_of_different_degrees_do_not_add_up(op):
    x, y = Wire(T(Real([2, 3]))), Wire(Real([2, 3]))

    # the theory rejects them
    with pytest.raises(ValueError):
        op(RealTermBuilder(), x, y)


@pytest.mark.parametrize("sort,dtype", [
    (Real, torch.float32),
    (Int, torch.int64),
])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_mul_scales_a_column_vector(sort, dtype, n):
    builder = builder_for(sort)
    # `linear` maps row vectors, as `nn.Linear` does: transpose in, Linear, transpose out
    x = Wire(sort([1, n]))

    terms = builder.linear(x, 3 * torch.eye(n, dtype=dtype))

    env = {x: torch.arange(1, n + 1, dtype=dtype).reshape(1, n)}
    for t in terms:
        outs = eval_itype(t.itype, [env[w] for w in t.read], t.write[0].dtype)
        env.update(zip(t.write, outs))
    out = env[terms[-1].write[0]]
    assert out.flatten().tolist() == [3 * v for v in range(1, n + 1)]


def test_neg_keeps_the_degree_of_reals():
    x = Wire(T(Real([1, 1])))
    term = RealTermBuilder().neg(x)
    assert term.itype.dom == (T(Real([1, 1])),)
    assert term.write[0].dtype == T(Real([1, 1]))


def test_builder_takes_the_degree_of_reals():
    b = RealTermBuilder()
    x, dx = Wire(Real([1, 1])), Wire(T(Real([1, 1])))
    assert b.relu(dx).itype.dom == (T(Real([1, 1])),)
    assert b.lt(dx, dx).itype.dom == (T(Real([1, 1])),) * 2
    assert b.div(dx, x).write[0].dtype == T(Real([1, 1]))
    # the theory rejects the others
    with pytest.raises(ValueError):
        b.div(x, dx)  # a negative degree is not defined
    with pytest.raises(ValueError):
        b.lt(x, dx)  # reals of different degrees are not comparable
