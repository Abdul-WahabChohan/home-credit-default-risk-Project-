"""Turn reports/report.md into reports/report.pdf (needs Microsoft Edge).

Run from the project root, after every change of the report:  python reports/make_pdf.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import mistune  # installed together with nbconvert

HERE = Path(__file__).resolve().parent
EDGE = [Path(p) / "Microsoft/Edge/Application/msedge.exe" for p in (r"C:\Program Files (x86)", r"C:\Program Files")]
CSS = """
@page { size: A4; margin: 17mm 16mm; }
body { font: 10.5pt/1.45 "Segoe UI", Arial, sans-serif; color: #191919; }
h1 { font-size: 21pt; } h2 { font-size: 15pt; border-bottom: 1px solid #bbb; margin-top: 22pt; } h3 { font-size: 12pt; }
h1, h2, h3 { break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9pt; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; text-align: left; vertical-align: top; } th { background: #eef3fa; }
tr, img { break-inside: avoid; }
img { display: block; max-width: 100%; max-height: 105mm; margin: 6pt auto; }
code { font: 9pt Consolas, monospace; }
.wide table { font-size: 6.6pt; } .wide th, .wide td { padding: 2pt; } .wide td:first-child { width: 25%; overflow-wrap: anywhere; }
"""


def main():
    text = (HERE / "report.md").read_text(encoding="utf-8")
    body = mistune.create_markdown(escape=False, plugins=["table"])(text)
    body = body.replace("<!-- LEADERBOARD -->", '<div class="wide">').replace("<!-- END -->", "</div>")
    html = f'<!doctype html><meta charset="utf-8"><base href="{HERE.as_uri()}/"><title>Home Credit Default Risk</title><style>{CSS}</style>{body}'
    edge = next((e for e in EDGE if e.exists()), None)
    if edge is None:
        sys.exit("Microsoft Edge was not found. Open report.md in VS Code and export it from there.")
    out = HERE / "report.pdf"
    out.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([str(edge), "--headless", "--disable-gpu", f"--user-data-dir={tmp}/profile", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True, timeout=120)
    if not out.exists():
        sys.exit("Edge did not create the PDF.")
    print("Saved", out)


if __name__ == "__main__":
    main()
