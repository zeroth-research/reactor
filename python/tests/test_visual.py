import pytest

from reactor import Var
from reactor.int import Int
from reactor.real import Real
from reactor.sugar import Module, X, d, ite
from reactor.visual import cli
from reactor.visual.server import _serialize_module


class _Counter(Module):
    def init(self):
        return 0

    def update(self, x):
        return x + 1


def test_serialize_module_links_vars_to_term_wires():
    v = Var(Int([1, 1]))
    out = _serialize_module(_Counter(ctrl=(v,)))

    [atom] = out["atoms"]
    ctrl_ids = {c["id"] for c in atom["ctrl"]}
    assert ctrl_ids <= {w for t in atom["init"] for w in t["writes"]}
    assert ctrl_ids <= {w for t in atom["update"] for w in t["writes"]}
    assert {c["id"] for c in atom["read"]} <= {r for t in atom["update"] for r in t["reads"]}
    assert out["extl"] == []
    assert out["intf"] == [{"ltc": v.id, "nxt": X(v).id, "dtype": str(v.dtype)}]


def _snapshot(page):
    "The module data inlined in a static page."
    import json
    start = page.index("const SNAPSHOT=") + len("const SNAPSHOT=")
    return json.loads(page[start:page.index(";\n", start)])


def _unlabelled(atoms):
    "Serialized atoms without term labels (those of some terms carry object addresses)."
    return [{k: [{**t, "label": None} for t in v] if k in ("init", "update") else v
             for k, v in a.items()} for a in atoms]


def test_to_html_inlines_the_module_and_needs_no_server(tmp_path):
    from reactor.visual import to_html

    v = Var(Int([1, 1]))
    module = _Counter(ctrl=(v,))
    path = tmp_path / "module.html"
    page = to_html(module, names={v: "x"}, path=path)

    assert path.read_text() == page
    assert "{{" not in page
    data = _snapshot(page)
    assert _unlabelled(data["atoms"]) == _unlabelled(_serialize_module(module)["atoms"])
    assert data["wire_names"] == {str(v.id): "x", str(X(v).id): "x'"}


def test_to_html_keeps_names_from_closing_the_script():
    from reactor.visual import to_html

    v = Var(Int([1, 1]))
    page = to_html(_Counter(ctrl=(v,)), names={v: "</script><b>"})

    assert page.count("</script>") == 1
    assert _snapshot(page)["wire_names"][str(v.id)] == "</script><b>"


def test_embed_wraps_the_static_page_in_an_iframe():
    from html import unescape
    from reactor.visual import embed

    v = Var(Int([1, 1]))
    module = _Counter(ctrl=(v,))
    out = embed(module, height=321)._repr_html_()

    assert out.startswith('<iframe srcdoc="') and "height: 321px" in out
    srcdoc = out[len('<iframe srcdoc="'):out.index('" style=')]
    assert '"' not in srcdoc
    page = unescape(srcdoc)
    assert page.startswith("<!DOCTYPE html>") and page.endswith("</html>\n")
    assert _unlabelled(_snapshot(page)["atoms"]) == _unlabelled(_serialize_module(module)["atoms"])


class _Clock(Module):
    """An open hybrid clock: init, update and delay all populated."""

    def init(self, t):
        return 0

    def update(self, x, t):
        return ite(X(t) == 1, 0, x)

    def delay(self, x, t):
        return 1 * d(t)


def _clock():
    return _Clock(ctrl=(Var(Real([1, 1])),), extl=(Var(Real([1, 1])),))


def test_serialize_module_carries_the_flow_block():
    module = _clock()
    [atom] = module.atoms

    out = _serialize_module(module)["atoms"][0]
    # `flow` is the atom's delay block, kept distinct from the others
    assert len(out["flow"]) == len(atom.delay) and "Skip" in [t["label"] for t in out["flow"]]
    ids = [t["id"] for phase in ("init", "update", "flow") for t in out[phase]]
    assert len(ids) == len(set(ids))
    assert all(t["id"].startswith("a0_flow_") for t in out["flow"])


_MODULE_FILE = '''
from reactor import Var
from reactor.int import Int
from reactor.sugar import Module


class Counter(Module):
    def init(self):
        return 0

    def update(self, x):
        return x + 1


def module_fun():
    return Counter(ctrl=(Var(Int([1, 1])),))


def not_a_module():
    return 42


def needs_args(n):
    return module_fun()
'''


@pytest.fixture
def module_py(tmp_path):
    path = tmp_path / "mymodule.py"
    path.write_text(_MODULE_FILE)
    return path


def test_cli_writes_the_page(module_py, tmp_path):
    out = tmp_path / "module.html"
    assert cli.main([f"{module_py}:module_fun", "--output", str(out)]) == 0
    assert "const SNAPSHOT={" in out.read_text()


def test_cli_open_flag_opens_what_it_wrote(module_py, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", opened.append)
    out = tmp_path / "module.html"
    cli.main([f"{module_py}:module_fun", "--output", str(out)])
    assert opened == []
    cli.main([f"{module_py}:module_fun", "--output", str(out), "--open"])
    assert opened == [out.resolve().as_uri()]


@pytest.mark.parametrize("spec, msg", [
    ("{f}:not_a_module", "not a reactor Module"),
    ("{f}:needs_args", "required argument"),
    ("{f}:absent", "defines no 'absent'"),
    ("{f}", "expected a FILE:FUNCTION spec"),
    ("no_such_file.py:module_fun", "no such file"),
])
def test_cli_rejects_bad_specs(module_py, tmp_path, spec, msg):
    with pytest.raises(SystemExit) as e:
        cli.main([spec.format(f=module_py), "--output", str(tmp_path / "o.html")])
    assert msg in str(e.value)
