import torch

import reactor as rr
from reactor import Wire, Term, Block, Module, Var
from reactor import sugar
from reactor.int import Int
from reactor.real import Real
from reactor.visual.server import _der_id, _serialize_module, _var_ids


# The wires of the variables, minted here on first use: the latched and the next wire of
# each.
_LTCS = {}
_NEXTS = {}


def ltc(v):
    """The wire of the latched value of the variable `v`."""
    if v not in _LTCS:
        _LTCS[v] = Wire(v.dtype)
    return _LTCS[v]


def X(v):
    """The wire of the next value of the variable `v`."""
    if v not in _NEXTS:
        _NEXTS[v] = Wire(v.dtype)
    return _NEXTS[v]


def _counter(v):
    """The counter of `v`: initially 0, then incremented at every step."""
    one = Wire(Int([1, 1]))
    init = Block([], [X(v)], [Term(rr.int.Num(torch.tensor([[0]]), Int([1, 1])), [X(v)])])
    nxt = Block([ltc(v)], [X(v)], [
        Term(rr.int.Num(torch.tensor([[1]]), Int([1, 1])), [one]),
        Term(rr.int.Add([Int([1, 1]), Int([1, 1])]), [X(v)], [ltc(v), one]),
    ])
    return Module.sequential([v], [v], [], init, nxt)


def test_serialize_module_links_vars_to_term_wires():
    v = Var(Int([1, 1]))
    out = _serialize_module(_counter(v))

    [atom] = out["atoms"]
    ctrl_ids = {c["id"] for c in atom["ctrl"]}
    assert ctrl_ids <= {w for t in atom["init"] for w in t["writes"]}
    assert ctrl_ids <= {w for t in atom["next"] for w in t["writes"]}
    assert {c["id"] for c in atom["read"]} <= {r for t in atom["next"] for r in t["reads"]}
    assert out["extl"] == []
    ltc, nxt = _var_ids(v)
    assert out["intf"] == [{"ltc": ltc, "nxt": nxt, "dtype": str(v.dtype)}]


def _snapshot(page):
    "The module data inlined in a static page."
    import json
    start = page.index("const SNAPSHOT=") + len("const SNAPSHOT=")
    return json.loads(page[start:page.index(";\n", start)])


def _unlabelled(atoms):
    """Serialized atoms without term labels (those of some terms carry object addresses),
    and with the local wires of each block numbered in order of appearance, so that the
    comparison does not depend on their ids."""
    def block(a, terms):
        ports = {p["id"] for k in ("ctrl", "read", "wait") for p in a[k]}
        local = {}
        def wire(w):
            return w if w in ports else ("local", local.setdefault(w, len(local)))
        return [{**t, "label": None, "reads": [wire(w) for w in t["reads"]],
                 "writes": [wire(w) for w in t["writes"]]} for t in terms]
    return [{k: block(a, v) if k in ("init", "next") else v for k, v in a.items()}
            for a in atoms]


def test_to_html_inlines_the_module_and_needs_no_server(tmp_path):
    from reactor.visual import to_html

    v = Var(Int([1, 1]))
    module = _counter(v)
    path = tmp_path / "module.html"
    page = to_html(module, names={v: "x"}, path=path)

    assert path.read_text() == page
    assert "{{" not in page
    data = _snapshot(page)
    assert _unlabelled(data["atoms"]) == _unlabelled(_serialize_module(module)["atoms"])
    ltc, nxt = _var_ids(v)
    assert data["wire_names"] == {str(ltc): "x", str(nxt): "x'"}


def test_to_html_keeps_names_from_closing_the_script():
    from reactor.visual import to_html

    v = Var(Int([1, 1]))
    page = to_html(_counter(v), names={v: "</script><b>"})

    assert page.count("</script>") == 1
    assert _snapshot(page)["wire_names"][str(_var_ids(v)[0])] == "</script><b>"


def test_embed_wraps_the_static_page_in_an_iframe():
    from html import unescape
    from reactor.visual import embed

    v = Var(Int([1, 1]))
    module = _counter(v)
    out = embed(module, height=321)._repr_html_()

    assert out.startswith('<iframe srcdoc="') and "height: 321px" in out
    srcdoc = out[len('<iframe srcdoc="'):out.index('" style=')]
    assert '"' not in srcdoc
    page = unescape(srcdoc)
    assert page.startswith("<!DOCTYPE html>") and page.endswith("</html>\n")
    assert _unlabelled(_snapshot(page)["atoms"]) == _unlabelled(_serialize_module(module)["atoms"])


class _Clock(sugar.Module):
    def init(self, t):
        return 0.0

    def next(self, x, t):
        return sugar.ite(sugar.X(t) == 1.0, 0.0, x)

    def flow(self, x, t):
        return 1.0 * sugar.d(t)


def test_serialize_module_carries_the_flow_block():
    x, t = Var(Real([1, 1])), Var(Real([1, 1]))
    module = _Clock(ctrl=(x,), extl=(t,))
    [atom] = module.atoms

    data = _serialize_module(module)
    out = data["atoms"][0]
    assert len(out["flow"]) == len(list(atom.flow)) > 0
    ids = [term["id"] for phase in ("init", "next", "flow") for term in out[phase]]
    assert len(ids) == len(set(ids))
    assert all(term["id"].startswith("a0_flow_") for term in out["flow"])


def test_a_flow_block_reads_and_writes_derivatives_with_ids_of_their_own():
    x, t = Var(Real([1, 1])), Var(Real([1, 1]))
    data = _serialize_module(_Clock(ctrl=(x,), extl=(t,)))
    flow = data["atoms"][0]["flow"]

    ders = {d["id"]: d for d in data["ders"]}
    assert set(ders) == {_der_id(x), _der_id(t)}
    assert not set(ders) & {*_var_ids(x), *_var_ids(t)}
    assert (ders[_der_id(x)]["ltc"], ders[_der_id(x)]["nxt"]) == _var_ids(x)
    assert _der_id(t) in {r for term in flow for r in term["reads"]}
    assert _der_id(x) in {w for term in flow for w in term["writes"]}
    assert not {*_var_ids(x), *_var_ids(t)} & {w for term in flow for w in term["writes"]}


def test_a_discrete_module_writes_the_derivative_of_its_variable_in_its_flow():
    v = Var(Int([1, 1]))
    out = _serialize_module(_counter(v))
    assert [d["id"] for d in out["ders"]] == [_der_id(v)]
    assert _der_id(v) in {w for term in out["atoms"][0]["flow"] for w in term["writes"]}
