"""Kernel setup, display and repository data lookup for the example notebooks."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

def repo_root(start: Optional[Path] = None) -> Path:
    """Find the checkout containing repository data, starting from a notebook's directory."""
    start = Path.cwd() if start is None else Path(start).resolve()
    for path in (start, *start.parents):
        if (path / "src" / "hyperplane_arrangements").is_dir():
            return path
    raise RuntimeError(
        "Run from the package checkout to access its example data."
    )


def require_sage_kernel(quiet: bool = False) -> None:
    """Require the Sage notebook shell so examples use the Sage preparser."""
    try:
        from IPython import get_ipython
        from sage.repl.interpreter import SageNotebookInteractiveShell
    except ImportError as exc:
        raise RuntimeError("Select the SageMath kernel to run this notebook.") from exc
    if not isinstance(get_ipython(), SageNotebookInteractiveShell):
        raise RuntimeError("Select the SageMath kernel to run this notebook.")
    if not quiet:
        print(f"OK: SageMath kernel (Python {sys.version.split()[0]})")


def latex_show():
    """Return a ``show`` that renders LaTeX inline in VS Code notebooks.

    Sage's own ``show`` relies on a rich-output backend that VS Code does not
    drive; this wrapper renders through ``IPython.display.Math`` instead and
    falls back to Sage's ``show`` if that fails.
    """
    import sage.misc.latex as sage_latex
    from IPython.display import Math, display
    from sage.repl.rich_output.pretty_print import show as sage_show

    def show(*args, **kwargs):
        for expr in args:
            try:
                if hasattr(expr, "_latex_"):
                    display(Math(expr._latex_()))
                else:
                    display(Math(sage_latex.latex(expr)))
            except Exception as exc:             # noqa: BLE001 - rendering only
                print(f"LaTeX rendering failed: {exc}")
                sage_show(expr, **kwargs)

    return show


def get_tqdm(quiet: bool = False):
    """Return ``tqdm``, or a no-op stand-in when it is not installed.

    ``tqdm`` is not part of Sage, so a bare ``from tqdm.auto import tqdm``
    aborts the whole notebook on environments that lack it.  ``quiet=True``
    skips the notice, for library code that merely wants a progress bar.
    """
    try:
        from tqdm.auto import tqdm
        return tqdm
    except ImportError:
        if not quiet:
            print("tqdm is not installed; progress bars are disabled.")

        def tqdm(iterable=None, *args, **kwargs):
            return iterable

        return tqdm


def setup(quiet: bool = False, banner: bool = False):
    """Check the kernel and return the VS Code-friendly ``show``.

    Assign the result over the built-in in the notebook::

        show = setup()
    """
    require_sage_kernel(quiet=quiet)
    if banner:
        import sage
        print(sage.version.banner)
    return latex_show()


__all__ = ["repo_root", "require_sage_kernel", "latex_show", "get_tqdm", "setup"]
