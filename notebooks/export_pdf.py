#!/usr/bin/env python3
"""Export the executed notebooks of this folder to PDF: nbconvert writes HTML, a headless Chrome or Chromium prints it.

A print style sheet is added to the HTML so that long code lines and wide tables wrap inside the page (numbers are
not broken) and no scroll bars are printed. The browser is taken from the environment variable CHROME or found on the PATH
(google-chrome, chromium, chromium-browser). The equations are typeset by MathJax, which nbconvert loads from the
network, so the export needs an internet connection.
Usage: python notebooks/export_pdf.py [notebook.ipynb ...] [--out DIR]     (default: all notebooks, PDFs next to them)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

from nbconvert import HTMLExporter

HERE = os.path.dirname(os.path.abspath(__file__))
PRINT_STYLE = """
<style>
@page { size: A4; margin: 14mm 12mm; }
body { font-size: 11px; }
pre, code, .highlight pre { white-space: pre-wrap !important; overflow-wrap: anywhere !important; word-break: break-word; }
.jp-OutputArea-output, .jp-RenderedHTMLCommon, .jp-InputArea-editor, div.output_area { overflow: visible !important; }
.jp-RenderedHTMLCommon table, table.dataframe { font-size: 9.5px; max-width: 100%; }
.jp-RenderedHTMLCommon td, .jp-RenderedHTMLCommon th { white-space: normal !important; overflow-wrap: break-word; padding: 2px 5px; }
.jp-RenderedHTMLCommon img, .jp-OutputArea-output img { max-width: 100% !important; height: auto !important; }
tr, img { page-break-inside: avoid; }
</style>
"""


def find_browser():
    """Path of a Chrome or Chromium executable."""
    candidates = [os.environ.get("CHROME"), "google-chrome", "chromium", "chromium-browser"]
    for name in candidates:
        if name and shutil.which(name):
            return shutil.which(name)
    sys.exit("no Chrome or Chromium found; set the environment variable CHROME to the executable")


def export(notebook, out_dir, browser):
    """Write <out_dir>/<name>.pdf for one executed notebook; returns the path of the PDF."""
    body, _ = HTMLExporter().from_filename(notebook)
    body = body.replace("</head>", PRINT_STYLE + "</head>", 1)
    name = os.path.splitext(os.path.basename(notebook))[0]
    pdf = os.path.join(out_dir, name + ".pdf")
    with tempfile.TemporaryDirectory() as folder:
        html = os.path.join(folder, name + ".html")
        with open(html, "w", encoding="utf8") as f:
            f.write(body)
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=60000",
                        f"--user-data-dir={os.path.join(folder, 'profile')}", f"--print-to-pdf={pdf}", "file://" + html],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebooks", nargs="*", default=sorted(glob.glob(os.path.join(HERE, "0*.ipynb"))))
    parser.add_argument("--out", default=None, help="folder of the PDFs (default: next to each notebook)")
    args = parser.parse_args()
    browser = find_browser()
    for notebook in args.notebooks:
        out_dir = args.out or os.path.dirname(os.path.abspath(notebook))
        os.makedirs(out_dir, exist_ok=True)
        print("wrote", export(notebook, out_dir, browser))


if __name__ == "__main__":
    main()
