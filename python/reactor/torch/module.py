import inspect
import torch.nn as nn

from ..reactor import Module as _BaseModule, Wire, Block, Term, Havoc
from ..real import Real
from ..int import Int
from ..builder import builder_for
from ..analyzer import convert_method, resolve_wire


# The wires of the variables: minted here, a (latched, next) pair for each, over which
# `forward` is converted and the atom is built.
_PAIRS = {}


def _pair(v):
    """The (latched, next) wires of the variable `v`, minted on first use."""
    if v not in _PAIRS:
        _PAIRS[v] = (Wire(v.dtype), Wire(v.dtype))
    return _PAIRS[v]


def X(v):
    """The wire of the next value of the variable `v`."""
    return _pair(v)[1]


def _numeric_sort(number_sort, n):
    """The numeric row-vector sort of width `n`, of the sort family `number_sort`."""
    return builder_for(number_sort).number([1, n])


def _validate_number_supports_nn(number_sort):
    """A neural module compiles to `Linear`, `Transpose` and `ReLU`, which only reals and
    integers have; reject any other numeric sort with a clear error."""
    if number_sort not in (Real, Int):
        name = getattr(number_sort, "__name__", repr(number_sort))
        raise NotImplementedError(
            f"neural modules need real or integer numbers, got {name}; use Real or Int"
        )


def _validate_weight_dtypes(live_layers, number_sort):
    """Weights are used as-is (no coercion), so their dtype must match the numeric sort:
    floating-point for Real, integer for Int. Raise otherwise."""
    want_float = number_sort is Real
    kind = "floating-point" if want_float else "integer"
    for name, layer in live_layers.items():
        for attr in ("weight", "bias"):
            t = getattr(layer, attr, None)
            if t is None:
                continue
            if t.is_floating_point() != want_float:
                raise TypeError(
                    f"{number_sort.__name__} numbers need {kind} weights, but layer "
                    f"'{name or '<root>'}'.{attr} has dtype {t.dtype}; "
                    f"quantise/cast the network to match"
                )


def _extract_nn_module(nn_instance, number_sort=Real, combinatorial=False, **kwargs):
    """Analyze an nn.Module instance and extract a symbolic Module.

    Uses live tensor references for weight/bias so that training updates
    flow through to the symbolic module automatically.

    ``combinatorial`` selects the kind of module built from ``forward``:
      * ``False`` (default) — a **sequential** module over the latched input,
        e.g. V(s): ``update`` reads the *latched* input and writes the next
        output; the initial output is havoced.
      * ``True`` — a **combinatorial** module: ``forward`` reads the awaited
        *next* input, so it computes the output in the same step, e.g. V(s').
    """
    nn_cls = type(nn_instance)

    user_extl = kwargs.pop("extl", None)
    user_ctrl = kwargs.pop("ctrl", None)
    if kwargs:
        raise TypeError(f"unknown arguments: {sorted(kwargs)}")

    obs_param = next(
        p for p in inspect.signature(nn_cls.forward).parameters if p != "self"
    )

    # Infer layer structure from the actual nn.Module instance
    layers = {}
    live_layers = {}
    for name, child in nn_instance.named_modules():
        if isinstance(child, nn.Linear):
            layers[name] = (child.in_features, child.out_features)
            live_layers[name] = child

    if not layers:
        raise ValueError("No nn.Linear layers found in the module")

    layer_list = list(layers.values())
    obs_size = layer_list[0][0]
    qval_size = layer_list[-1][1]

    _validate_number_supports_nn(number_sort)
    _validate_weight_dtypes(live_layers, number_sort)

    extl = resolve_wire("extl", _numeric_sort(number_sort, obs_size), user_extl)
    ctrl = resolve_wire("ctrl", _numeric_sort(number_sort, qval_size), user_ctrl)

    layer_out_features = {name: out for name, (_, out) in layers.items()}

    def _forward_terms(read_next: bool):
        # `forward` reads its input as the variable's *latched* slot (index 0). Put the
        # next wire there (read_next=True) to read s'; put the latched wire there
        # (read_next=False) to read s. The output is always the next intf wire.
        latched, nxt = _pair(extl)
        in_wire, other = (nxt, latched) if read_next else (latched, nxt)
        return convert_method(
            nn_cls.forward, {obs_param: [in_wire, other]}, [X(ctrl)], cls=nn_cls,
            layers=layer_out_features, live_layers=live_layers, builder=builder_for(number_sort),
        )

    # The blocks are over the ports of the interfaces: `init` reads the next values of
    # `wait`, `update` the latched values of `read` and then the next values of `wait`;
    # both write the next value of `ctrl`.
    if combinatorial:
        # V(s'): memoryless, reads the awaited next input.
        assign = _forward_terms(True)
        return dict(
            ctrl=[ctrl], read=[ctrl], wait=[extl],
            init=Block([X(extl)], [X(ctrl)], assign),
            update=Block([_pair(ctrl)[0], X(extl)], [X(ctrl)], assign),
        )
    else:
        # V(s): init havocs; update reads the latched input.
        return dict(
            ctrl=[ctrl], read=[ctrl, extl], wait=[],
            init=Block([], [X(ctrl)], [Term(Havoc(ctrl.dtype), [X(ctrl)], [])]),
            update=Block([_pair(ctrl)[0], _pair(extl)[0]], [X(ctrl)], _forward_terms(False)),
        )


class Module(_BaseModule, nn.Module):
    """An nn.Module backed by a symbolic Module with live tensor references.

    Inherits both Module (symbolic reactive module) and nn.Module (trainable).

    Usage:
        from reactor.torch import Module

        wrapped = Module(nn_module_instance)                     # sequential, V(s)
        wrapped = Module(nn_module_instance, number_sort=Int)    # integer (e.g. quantised) net
        wrapped = Module(nn_module_instance, combinatorial=True) # combinatorial, V(s')
        wrapped.parameters()   # returns original nn.Module parameters
        wrapped(x)             # runs forward pass via original nn.Module
        wrapped.atoms          # symbolic module structure

    ``number_sort`` selects the numeric sort of the interface and the weights, ``Real``
    (default) or ``Int``. ``combinatorial`` selects whether
    ``forward`` becomes a sequential atom over the latched input (``False``,
    default) or a combinatorial atom over the next input (``True``).

    Training the original nn.Module automatically updates the symbolic module
    because the Linear op holds a reference to the live weight tensors.
    """

    def __new__(cls, nn_module, number_sort=Real, combinatorial=False, **kwargs):
        if not isinstance(nn_module, nn.Module):
            raise TypeError(f"Expected nn.Module, got {type(nn_module)}")
        parts = _extract_nn_module(
            nn_module, number_sort=number_sort, combinatorial=combinatorial, **kwargs
        )
        return _BaseModule.__new__(cls, **parts)

    def __init__(self, nn_module, number_sort=Real, combinatorial=False, **kwargs):
        nn.Module.__init__(self)
        self.inner = nn_module

    def forward(self, x):
        return self.inner(x)
