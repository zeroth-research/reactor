"""Module visualizer: live, auto-updating via WebSocket, or as a static page.

Usage:
    from reactor.visual import show, to_html, embed
    show(module)           # opens browser, auto-refreshes on value changes
    show(module, poll=0.5) # custom poll interval in seconds
    to_html(module, path="module.html")  # self-contained page, no server
    embed(module)          # the static page inline in a Jupyter notebook
"""
import json
import os
import socket
import threading
import webbrowser
from html import escape
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import asyncio
import websockets

from ..reactor import Var


_TEMPLATE_PATH = Path(__file__).parent / "template.html"


# The ids of the variables on the page start here: above every wire id, so that they are
# distinct from the ids of the wires internal to the blocks, and still exact as numbers
# of JavaScript.
_VAR_IDS = 1 << 52


def _var_ids(v):
    """The ids of the latched and of the next value of the variable `v` on the page: the
    wires of the blocks are their own, so the page links a variable across blocks and
    atoms by these instead."""
    return _VAR_IDS + 2 * v.id, _VAR_IDS + 2 * v.id + 1


def _der_id(v):
    """The id of the derivative of the variable `v` on the page, which the flow blocks
    read and write."""
    return _VAR_IDS + (1 << 51) + v.id


def _serialize_terms(block, ports, atom_idx, phase, counter):
    """Serialize a block of terms to JSON-compatible dicts, its port wires by the ids of
    their variables in `ports`, as many as the ports of the block, inputs then outputs."""
    ids = dict(zip([w.id for w in list(block.read) + list(block.write)], ports))
    result = []
    for term in block:
        tid = f"a{atom_idx}_{phase}_{counter[0]}"
        counter[0] += 1
        writes = list(term.write)
        result.append({
            "id": tid,
            "label": str(term.itype),
            "reads": [ids.get(w.id, w.id) for w in term.read],
            "writes": [ids.get(w.id, w.id) for w in writes],
            "dtype": str(writes[0].dtype) if writes else None,
        })
    return result


def _serialize_module(module):
    """Serialize a Module to a JSON-compatible dict."""
    counter = [0]
    atoms = []
    ders = {}

    for atom_idx, atom in enumerate(module.atoms):
        ltc = [_var_ids(v)[0] for v in atom.read]
        wait = [_var_ids(v)[1] for v in atom.wait]
        ctrl = [_var_ids(v)[1] for v in atom.ctrl]
        rate = [_der_id(v) for v in [*atom.wait, *atom.ctrl]]
        for v, w in zip([*atom.wait, *atom.ctrl], [*list(atom.flow.read)[len(ltc):], *atom.flow.write]):
            ders[_der_id(v)] = {"id": _der_id(v), "ltc": _var_ids(v)[0], "nxt": _var_ids(v)[1], "dtype": str(w.dtype)}
        atoms.append({
            "id": atom_idx,
            # ctrl and wait circles carry the ids of the next values, the ones the
            # init/next terms write and await; reads are latched
            "ctrl": [{"id": i, "dtype": str(v.dtype)} for i, v in zip(ctrl, atom.ctrl)],
            "wait": [{"id": i, "dtype": str(v.dtype)} for i, v in zip(wait, atom.wait)],
            "read": [{"id": i, "dtype": str(v.dtype)} for i, v in zip(ltc, atom.read)],
            # `init` reads the next values of `wait`, `next` the latched values of
            # `read` and then the next values of `wait`; both write those of `ctrl`.
            # `flow` reads the latched values of `read` and then the derivatives of
            # `wait`, and writes those of `ctrl`
            "init": _serialize_terms(atom.init, wait + ctrl, atom_idx, "init", counter),
            "next": _serialize_terms(atom.next, ltc + wait + ctrl, atom_idx, "next", counter),
            "flow": _serialize_terms(atom.flow, ltc + rate, atom_idx, "flow", counter),
        })

    def wire_pairs(iface):
        return [{"ltc": ltc, "nxt": nxt, "dtype": str(v.dtype)} for v in iface for ltc, nxt in [_var_ids(v)]]

    return {
        "atoms": atoms,
        "extl": wire_pairs(module.extl),
        "intf": wire_pairs(module.intf),
        "prvt": wire_pairs(module.prvt),
        "ders": list(ders.values()),
    }


def _find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _wire_names(names):
    """Map the keys of `names` (see `show`) to wire ids."""
    wire_names = {}
    for k, v in (names or {}).items():
        if isinstance(k, Var):
            ltc, nxt = _var_ids(k)
            wire_names[ltc] = str(v)
            wire_names[nxt] = str(v) + "'"
        else:
            wire_names[k.id if hasattr(k, 'id') else int(k)] = str(v)
    return wire_names


def to_html(module, names=None, path=None):
    """Render the visualizer of the given module as a self-contained HTML page.

    Unlike `show`, this starts no server: the page carries a snapshot of the
    module, taken when called, and needs nothing but a browser, so it can be
    saved, shared and published (e.g., in documentation; see `embed`).

    Args:
        module: A reactor Module (or Env/torch.Module instance).
        names: Optional display names of wires, as for `show`.
        path: If given, the page is also written to this file.

    Returns:
        The page, as a string.
    """
    data = _serialize_module(module)
    data['wire_names'] = _wire_names(names)
    # `<` escaped, so that no label can end the <script> the snapshot sits in
    snapshot = json.dumps(data).replace("<", "\\u003c")
    page = (_TEMPLATE_PATH.read_text()
            .replace("{{WS_PORT}}", "")
            .replace("{{SNAPSHOT}}", snapshot))
    if path is not None:
        Path(path).write_text(page)
    return page


class _Embedded:
    """A static visualizer page that Jupyter shows inline (see `embed`)."""

    def __init__(self, page, height):
        self.page = page
        self.height = height

    def _repr_html_(self):
        return (f'<iframe srcdoc="{escape(self.page, quote=True)}" '
                f'style="width: 100%; height: {self.height}px; border: 0;" '
                'sandbox="allow-scripts"></iframe>')

    def __repr__(self):
        return "<module visualizer: rendered by frontends that display HTML>"


def embed(module, names=None, height=600):
    """Show the visualizer of the given module inline in a Jupyter notebook.

    The cell's output is the static page of `to_html` in an iframe, so it stays
    interactive with no server running, wherever the notebook's HTML outputs are
    rendered: in Jupyter, and in documentation built from the notebook.

    Args:
        module: A reactor Module (or Env/torch.Module instance).
        names: Optional display names of wires, as for `show`.
        height: Height of the viewer in pixels.

    Returns:
        An object that Jupyter displays as the viewer.
    """
    return _Embedded(to_html(module, names), height)


def show(module, names=None, poll=0.5, open_browser=True):
    """Start a live visualizer for the given module.

    Args:
        module: A reactor Module (or Env/torch.Module instance).
        names: Optional dict mapping Vars, Wires, or wire ids to display
               names (str); a Var names its latched wire and, primed, its
               next wire. If None, circles show no labels (topology only).
        poll: Interval in seconds between state pushes.
        open_browser: Whether to open the browser automatically. Overridden
               by the REACTOR_NO_BROWSER environment variable (for headless
               runs, e.g. executing the notebooks as tests).

    Returns:
        A stop function that shuts down the server.
    """
    wire_names = _wire_names(names)
    http_port = _find_free_port()
    ws_port = _find_free_port()

    html = (_TEMPLATE_PATH.read_text()
            .replace("{{WS_PORT}}", str(ws_port))
            .replace("{{SNAPSHOT}}", "null"))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(html.encode())

        def log_message(self, format, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", http_port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    stop_event = threading.Event()

    async def ws_handler(websocket):
        while not stop_event.is_set():
            data = _serialize_module(module)
            data['wire_names'] = wire_names
            try:
                await websocket.send(json.dumps({"type": "full", "data": data}))
            except websockets.exceptions.ConnectionClosed:
                break
            await asyncio.sleep(poll)

    async def ws_main():
        async with websockets.serve(ws_handler, "127.0.0.1", ws_port):
            while not stop_event.is_set():
                await asyncio.sleep(0.1)

    def run_ws():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(ws_main())
        loop.close()

    threading.Thread(target=run_ws, daemon=True).start()

    url = f"http://127.0.0.1:{http_port}"
    if open_browser and not os.environ.get("REACTOR_NO_BROWSER"):
        webbrowser.open(url)
    print(f"Module viewer running at {url} (ws://127.0.0.1:{ws_port})")

    def stop():
        stop_event.set()
        httpd.shutdown()
        print("Module viewer stopped.")

    return stop
