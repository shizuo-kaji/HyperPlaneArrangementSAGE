"""Shared setup for the Jupyter notebooks in ``notebooks/``.

Every notebook used to carry its own ~40-line copy of the same three things: a
repository-root search, a SageMath-kernel check, and a ``show`` replacement that
renders LaTeX properly in VS Code.  They are collected here so a notebook
prelude reduces to::

    import sys
    from pathlib import Path
    for _p in (Path.cwd(), *Path.cwd().parents):          # bootstrap only
        if (_p / "src" / "hyperplane_arrangements").is_dir():
            sys.path.insert(0, str(_p / "src")); ROOT = _p; break

    from hyperplane_arrangements import *
    from hyperplane_arrangements.notebook import setup
    show = setup()

The path search has to stay inline -- it is what makes this module importable in
the first place -- but everything after it lives here.

This module deliberately does not import ``sage.all`` at load time, so that
:func:`require_sage_kernel` can report a *useful* message rather than dying on
the import.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Optional

_WRONG_KERNEL = (
    "## ⚠ Wrong Kernel\n\n"
    "{problems}\n\n"
    "**This notebook must be run with the SageMath kernel, not a plain Python "
    "kernel.**\n\n"
    "In JupyterLab: *Kernel → Change Kernel → SageMath*\n\n"
    "In VS Code: click the kernel name in the top-right corner and select "
    "*SageMath*."
)


def repo_root(start: Optional[Path] = None) -> Path:
    """Return the repository root, i.e. the nearest ancestor holding ``src/``.

    Useful once the package is importable; the notebook prelude still needs its
    own inline copy of this search to get that far.
    """
    start = Path.cwd() if start is None else Path(start).resolve()
    for path in (start, *start.parents):
        if (path / "src" / "hyperplane_arrangements").is_dir():
            return path
    raise RuntimeError(
        "Run this notebook from inside the repository, or install the package "
        "with `sage -pip install -e .`"
    )


def require_sage_kernel(quiet: bool = False) -> None:
    """Raise ``SystemExit`` with a readable message unless Sage is usable.

    Checks both that ``sage.all`` imports and that the ``sage`` executable is on
    ``PATH`` -- the latter because Sage raises ``FeatureNotPresentError`` (not
    ``ImportError``) the first time it needs Singular, which is easy to mistake
    for a broken notebook.
    """
    problems = []
    if shutil.which("sage") is None:
        problems.append("- 'sage' command not found on PATH.")
    try:
        import sage.all  # noqa: F401
    except Exception as exc:                     # noqa: BLE001 - report anything
        problems.append(f"- SageMath is not usable in this Python environment: {exc}")

    if problems:
        try:
            from IPython.display import Markdown, display
            display(Markdown(_WRONG_KERNEL.format(problems="\n".join(problems))))
        except ImportError:
            print("\n".join(problems), file=sys.stderr)
        raise SystemExit("Switch to the SageMath kernel and re-run.")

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
    from sage.all import show as sage_show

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
