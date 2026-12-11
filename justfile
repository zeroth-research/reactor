# Use bash for better scripting features
# set shell := ["bash", "-eu", "-o", "pipefail", "-c"]
#
# Recipes are named by target: `rs-` for Rust, `py-` for Python, `nb-` for
# notebooks; an unprefixed name means "all" (e.g. `test` = `rs-test` + `py-test`
# + `nb-test`), and a `-fix` suffix marks the recipes that modify files in the
# repository — everything else is read-only towards the sources.
#
# Prerequisites are declared as native dependencies (not `@just` calls in the
# bodies), so shared ones run at most once per invocation: `just test` builds
# the python crate once, although both `py-test` and `nb-test` require it.

# Default recipe (runs when `just` is invoked with no args)
default:
    @just --list

# -------------------------------------------------
# Variables
# -------------------------------------------------
# Allow overriding from the CLI: `just PROFILE=release build`

PROFILE := ""
FEATURES := ""
# Run cargo through `uv` so the build/test env uses the project's Python
# and PyTorch — `theory` transitively links libtorch (via pyo3-tch/torch-sys),
# and `.cargo/config.toml` sets LIBTORCH_USE_PYTORCH=1, so cargo must see the
# venv's torch. If neccessary, override with `just CARGO=cargo ...` to use
# a bare toolchain.
CARGO := "uv run cargo"

# The uv venv is uv's default `.venv` in the repo root; a machine sharing the checkout
# with another OS points UV_PROJECT_ENVIRONMENT elsewhere in its own environment.
#
# The target dir is asked to plain cargo (not `uv run`, which would create a venv
# first) from the repo root and exported as an absolute path: a relative
# CARGO_TARGET_DIR (e.g. `target-linux`, to keep per-OS builds apart in a shared
# checkout) then means the same dir in recipes that `cd` elsewhere.
TARGET_DIR := `cargo metadata --no-deps --format-version 1 --offline | sed 's/.*"target_directory":"\([^"]*\)".*/\1/'`
export CARGO_TARGET_DIR := TARGET_DIR
# Bytecode goes in the target dir too, not in `__pycache__` next to the sources: a .pyc
# records its source's absolute path, so one written by another host of a shared
# checkout breaks `inspect.getsource` here. Pytest's rewritten test modules honour it too.
export PYTHONPYCACHEPREFIX := env("PYTHONPYCACHEPREFIX", TARGET_DIR / "pycache")
NBSTRIPOUT := "uvx nbstripout@0.9.1 --max-size 64k --drop-empty-cells"
# Pinned like nbstripout, so that CI and every checkout lint with the same rules
RUFF := "uvx ruff@0.15.13"

# Convert FEATURES into a flag only if set

profile_flag := if PROFILE == "" { "" } else { "--profile " + PROFILE }
features_flag := if FEATURES == "" { "" } else { "--features " + FEATURES }

# -------------------------------------------------
# All (unprefixed = Rust + Python + notebooks)
# -------------------------------------------------

# Build everything: the Rust workspace (all targets and features) and the Python crate
build: rs-build-all py-build

# Run the whole test suite (Rust + Python + notebooks)
test: rs-test py-test nb-test

# `cargo clean` needs no torch, and running it under `uv run` would trigger a
# sync that can fail — cleaning the repo works fine outside the virtual env.

# Clean the current build (the cargo target dir)
clean:
    cargo clean

# Full rebuild from scratch
rebuild: clean build

# -------------------------------------------------
# Rust (rs-)
# -------------------------------------------------

# Build the Rust workspace in the default mode (use PROFILE and FEATURES variables to adjust)
rs-build:
    {{ CARGO }} build {{ profile_flag }} {{ features_flag }}

# Build the Rust workspace with all its targets and features. Split like `rs-test`:
# `pyo3-tch` forces pyo3's `extension-module`, so no binary links libpython, and
# only `theory` (via its build.rs) links it into its test binaries — with
# `--all-features` the other crates' test binaries would pull in `torch` and fail to link.
rs-build-all:
    {{ CARGO }} build --all-targets {{ profile_flag }}
    {{ CARGO }} build --all-targets -p theory --features torch {{ profile_flag }}

# The test binaries of `theory` with `torch` link libpython and libtorch (without
# features the workspace uses no pyo3). `uv run` does not set up the dynamic-linker path, so we
# add both libdirs to it here, per-OS. Only a search path: on macOS, injecting libpython
# with DYLD_INSERT_LIBRARIES would also reach the build scripts' `python -c "import torch"`
# (torch-sys, theory), whose interpreter then crashes with a second libpython.
# The tests that embed Python import `torch` from the venv, so its site-packages go on
# PYTHONPATH: an embedded interpreter finds the venv on Linux through the `python3` on
# PATH, but on macOS it starts from the test binary's own path and never sees the venv.

# Run the Rust test suite (all features)
rs-test:
    #!/usr/bin/env bash
    set -euo pipefail
    TORCH_LIB="$(uv run python -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
    PY_LIB="$(uv run python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
    export PYTHONPATH="$(uv run python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')${PYTHONPATH:+:$PYTHONPATH}"
    if [ "$(uname)" = "Darwin" ]; then
        export DYLD_FALLBACK_LIBRARY_PATH="$TORCH_LIB:$PY_LIB${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
        # a uv-managed Python has a placeholder prefix compiled in; the embedded interpreter needs the real one
        export PYTHONHOME="$(uv run python -c 'import sys; print(sys.base_prefix)')"
    else
        export LD_LIBRARY_PATH="$TORCH_LIB:$PY_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    # Split by feature set: the `torch` feature is exclusive to `theory`, the rest of
    # the workspace is exercised without it.
    {{ CARGO }} test {{ profile_flag }}
    {{ CARGO }} test -p theory --features torch {{ profile_flag }}

# Run clippy on every crate of the workspace, the python crate included, on all targets
# and with all features (warnings are errors)
rs-clippy:
    {{ CARGO }} clippy --workspace --all-targets --all-features -- -D warnings

# `cargo fmt` needs no torch, so both fmt recipes skip the uv wrapper.

# Check formatting without modifying files (used by CI)
rs-fmt:
    cargo fmt --all -- --check

# Format the sources in place
rs-fmt-fix:
    cargo fmt --all

# -------------------------------------------------
# Python (py-)
# -------------------------------------------------

# Spot is built from its tarball. Its installer has two macOS bugs: it probes
# `install_name_tool --version`, which Apple's tool answers with exit code 1, so a shim
# answers it for the one build (uv caches the wheel afterwards); and it leaves the
# installed libraries linked by the absolute paths of the build directory, so they are
# relinked here through `@rpath` and `@loader_path`.

# Install the Python dependencies, all groups, without the `reactor` package itself
py-sync:
    #!/usr/bin/env bash
    set -euo pipefail
    shim=$(mktemp -d)
    trap 'rm -rf "$shim"' EXIT
    printf '#!/bin/sh\n[ "$1" = "--version" ] && exit 0\nexec xcrun install_name_tool "$@"\n' > "$shim/install_name_tool"
    chmod +x "$shim/install_name_tool"
    cd python && PATH="$shim:$PATH" AUTOMAKE=: ACLOCAL=: AUTOCONF=: AUTOHEADER=: MAKEINFO=: \
        uv sync --all-groups --no-install-project
    [ "$(uname)" = Darwin ] || exit 0
    lib="$(uv run --no-sync python -c 'import sys; print(sys.prefix)')/lib"
    for f in "$lib"/libspot*.dylib "$lib"/libbddx*.dylib; do
        [ -L "$f" ] && continue
        install_name_tool -id "@rpath/$(basename "$f")" "$f"
        for dep in $(otool -L "$f" | awk 'NR > 1 && $1 ~ /^\// && $1 ~ /libspot|libbddx/ {print $1}'); do
            install_name_tool -change "$dep" "@loader_path/$(basename "$dep")" "$f"
        done
    done

# Build the Python crate (maturin builds the workspace crates it depends on itself)
py-build:
    cd python && uv run maturin develop

# Build Python (from scratch) with all possible bindings
py-rebuild: py-sync clean rs-build-all py-build
    #DISABLED: build the `torch` crate and make sure it uses the libtorch that will
    #DISABLED:  be used also by the `python` crate
    #DISABLED: cd python && uv sync --no-build-package reactor --no-install-project
    #DISABLED: cd python && source .venv/bin/activate  && LIBTORCH_USE_PYTORCH=1 {{ CARGO }} build --package torch
    #DISABLED: cd python && uv run maturin develop  --features enable-torch
    @echo "Now you can go into the \`python\` directory and use \`uv run <script.py>\`"\
          "(or \`uv run python\` to get Python interpreter with \`reactor\` available)"

# Run all or a concrete python test (rebuilding the Python crate first)
py-test *args: (py-run "pytest" args)

# Run a command inside the `python` crate (with rebuilding the Python crate). The command given is executed from *within* the `python` crate, i.e., with paths relative to the root of the crate.
py-run *args: py-build
    cd python && uv run {{ args }}

# Lint the Python crate with ruff (used by CI)
py-ruff:
    cd python && {{ RUFF }} check

# Apply ruff's safe lint fixes to the Python crate in place
py-ruff-fix:
    cd python && {{ RUFF }} check --fix

# -------------------------------------------------
# Notebooks (nb-)
# -------------------------------------------------

# Install the tutorials dependency group
nb-sync:
    uv sync --group tutorials

# Build code and prepare for running tutorials
nb-build: build nb-sync

# Open the tutorial notebooks in Jupyter
nb-run: nb-build
    uv run jupyter notebook tutorials/

# mountaincar and pendulum are parked: they need non-linear ops (sin/cos/
# tanh/pow) and Stack, which no current theory provides — the analyzer
# raises on them by design.
# (REACTOR_NO_BROWSER keeps reactor.visual.show from opening browser pages during the run)

# Execute the tutorial notebooks against the current python crate without modifying them; fails on the first cell that errors
nb-test *notebooks="tutorials/counter.ipynb tutorials/gym_and_sugar.ipynb tutorials/decrement_1d/decrement_1d.ipynb tutorials/cairo/cairo.ipynb tutorials/singapore-2/Singapore-2.ipynb": py-build nb-sync
    REACTOR_NO_BROWSER=1 uv run jupyter nbconvert --to notebook --execute --stdout \
        --ExecutePreprocessor.timeout=600 {{ notebooks }} > /dev/null

# Fail when a committed notebook carries outputs the stripper would remove (used by CI)
nb-strip:
    {{ NBSTRIPOUT }} --verify $(git ls-files '*.ipynb')

# Strip bulky generated notebook outputs in place; outputs under 64k (verification results, module prints, plots) survive
nb-strip-fix:
    {{ NBSTRIPOUT }} $(git ls-files '*.ipynb')
