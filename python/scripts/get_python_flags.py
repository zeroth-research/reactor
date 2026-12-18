#!/usr/bin/env python3

import os
import sys
from pathlib import Path


def torch_libdir():
    """
    Returns the directory that contains libtorch*.dylib, libc10.dylib, etc.
    This uses the currently active python (venv aware).
    """
    try:
        import torch  # type: ignore
    except Exception:
        # If torch isn't available, we just don't emit torch-related flags.
        # You might want to hard-fail instead depending on your project guarantees.
        return None

    torch_root = Path(torch.__file__).parent  # .../site-packages/torch
    libdir = torch_root / "lib"  # .../site-packages/torch/lib
    return str(libdir)


def emit_rustc_flags(torch_lib):
    # The extension module does not link libpython (pyo3's `extension-module`): the
    # interpreter that imports it provides the symbols, so it needs no path to Python.

    if torch_lib is not None:
        # Make rustc aware of torch's native libs at link time
        print(f"cargo:rustc-link-search=native={torch_lib}")

        # At runtime the extension takes libtorch from the `torch` package of the importing
        # environment, never from the build environment's path, which does not exist where
        # a wheel is installed. `reactor/__init__.py` imports torch first, so the libraries
        # are loaded already when the extension loads; the rpath, relative to the extension
        # (`site-packages/reactor/`), finds them in `site-packages/torch/lib` when anything
        # loads it alone. (Windows has no rpath: there `import torch` adds its DLL directory.)
        target_os = os.environ.get("CARGO_CFG_TARGET_OS")
        if target_os == "macos":
            print("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/../torch/lib")
        elif target_os == "linux":
            print("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../torch/lib")

        # Let downstream crates know we're using the PyTorch build of libtorch
        print("cargo:rustc-env=LIBTORCH_USE_PYTORCH=1")
    else:
        print("cargo:warning=Could not import torch in build environment",
              file=sys.stderr)
        sys.exit(1)

    # Tell Cargo when to rerun the build script:
    # - if the virtualenv changes
    # - or if this script changes (Cargo auto-handles build.rs, but you're shelling to Python)
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        print(f"cargo:rerun-if-env-changed=VIRTUAL_ENV={venv}")
    else:
        # Still emit something stable so Cargo knows about rerun-if-env-changed
        print("cargo:rerun-if-env-changed=VIRTUAL_ENV")

    # Always rerun if this script changes
    print(f"cargo:rerun-if-changed={__file__}")


if __name__ == "__main__":
    emit_rustc_flags(torch_libdir())
