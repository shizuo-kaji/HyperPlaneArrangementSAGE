"""Build the reference against an installed package or a checkout on PYTHONPATH."""
from pathlib import Path
import tomllib

from docutils import nodes
from sage.misc.cachefunc import CachedMethodCaller, CachedMethodCallerNoArgs
from sage.misc.sagedoc import skip_TESTS_block
from sphinx import addnodes
from sphinx.util.inspect import safe_getattr

with (Path(__file__).resolve().parents[1] / "pyproject.toml").open("rb") as metadata:
    package = tomllib.load(metadata)["project"]

project = "Hyperplane arrangements"
author = " and ".join(person["name"] for person in package["authors"])
release = package["version"]
extensions = ["sphinx.ext.autodoc", "sphinx.ext.mathjax"]
default_role = "math"
_macros = {letter * 2: rf"\mathbb{{{letter}}}" for letter in "ZQRC"}
mathjax3_config = {"tex": {"macros": _macros}}
mathjax4_config = mathjax3_config
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_inherit_docstrings = False
highlight_language = "none"
html_theme = "alabaster"
html_title = f"{project} · SageMath reference"
html_theme_options = {"page_width": "74em", "sidebar_width": "18em"}
latex_engine = "lualatex"
# The index consists of ASCII Python identifiers. Use MakeIndex so the
# generated latexmk configuration also works without xindy's language files.
latex_use_xindy = False
latex_elements = {
    "papersize": "a4paper",
    "preamble": "\n".join(rf"\providecommand{{\{name}}}{{{value}}}"
                          for name, value in _macros.items()),
}
latex_documents = [
    ("index", "arrangements.tex", "Hyperplane arrangements", author, "manual"),
]


def _class_attribute(cls, name, *default):
    """Expose the method signature and docstring behind Sage's cache wrapper."""
    value = safe_getattr(cls, name, *default)
    if isinstance(value, (CachedMethodCaller, CachedMethodCallerNoArgs)):
        # The wrapper embeds the absolute source path in its docstring.
        return value.f
    return value


def _prepare_docstring(app, what, name, obj, options, lines):
    """Match Sage's interactive help by omitting developer-only tests."""
    lines[:] = skip_TESTS_block("\n".join(lines)).splitlines()


def _print_signatures(app, doctree, docname):
    """Keep Python's * and / without printing Sphinx's PEP tooltip every time."""
    if app.builder.format == "latex":
        for signature in doctree.findall(addnodes.desc_signature):
            for abbr in signature.findall(nodes.abbreviation):
                if abbr.astext() in {"*", "/"}:
                    abbr.replace_self(nodes.Text(abbr.astext()))


def setup(app):
    app.add_autodoc_attrgetter(type, _class_attribute)
    app.connect("autodoc-process-docstring", _prepare_docstring)
    app.connect("doctree-resolved", _print_signatures)
