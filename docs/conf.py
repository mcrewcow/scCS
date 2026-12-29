from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

project = "scCS"
author = "Emil Kriukov"
copyright = "2026, Emil Kriukov"

from scCS import __version__  # noqa: E402

version = __version__
release = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "nbsphinx",
]
autosummary_generate = True
autodoc_typehints = "description"
napoleon_numpy_docstring = True
napoleon_google_docstring = False

source_suffix = {".rst": "restructuredtext"}
master_doc = "index"
exclude_patterns = [
    "_build", "Thumbs.db", ".DS_Store", "**/.ipynb_checkpoints",
    # Retain these source notebooks and their data guide outside the published tutorials.
    "neuroblastoma_data.rst",
    "tutorials/23_neuroblastoma_inputs.ipynb",
    "tutorials/24_neuroblastoma_multi_scorer.ipynb",
]

try:
    import furo  # noqa: F401
except ImportError:
    html_theme = "alabaster"
else:
    html_theme = "furo"
    html_theme_options = {"sidebar_hide_name": True}
html_title = "scCS documentation"
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", "")
html_logo = "_static/logo.png"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["tutorial-folds.js"]
templates_path = ["_templates"]

nbsphinx_execute = "never"
nbsphinx_allow_errors = False

# Preserve bookmarks when a page moves.
html_extra_path = ["_redirects"]


def _fold_preparation(app, doctree, docname):
    """Wrap tagged inputs in native details, leaving outputs visible and searchable."""
    if app.builder.format != "html" or not docname.startswith("tutorials/"):
        return
    import json
    from html import escape
    from docutils import nodes
    from sphinx.errors import SphinxError

    path = Path(app.srcdir, docname + ".ipynb")
    if not path.is_file():
        return
    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [
        c for c in notebook["cells"]
        if c["cell_type"] == "code" and c["metadata"].get("nbsphinx") != "hidden"
    ]
    inputs = [
        node for node in doctree.findall(nodes.container) if "nbinput" in node["classes"]
    ]
    if len(inputs) != len(cells):
        raise SphinxError(f"Cannot match the rendered code cells in {docname} to their sources.")
    for cell, block in zip(cells, inputs):
        if "sccs-prep" not in cell["metadata"].get("tags", []):
            continue
        parent = block.parent
        position = parent.index(block)
        source = "".join(cell["source"])
        label = "Preparation code" if source.startswith(("import ", "from ")) else "Export code"
        custom = cell["metadata"].get("sccs_label")
        label = escape(custom or label)
        marker = " data-custom-label" if custom else ""
        opening = (
            f'<details class="sccs-prep"{marker}><summary>'
            f'{label}<span class="sccs-step">Cell {cell["execution_count"]}</span>'
            '</summary>'
        )
        parent.insert(position, nodes.raw("", opening, format="html"))
        parent.insert(position + 2, nodes.raw("", "</details>", format="html"))


def setup(app):
    app.connect("doctree-resolved", _fold_preparation)
