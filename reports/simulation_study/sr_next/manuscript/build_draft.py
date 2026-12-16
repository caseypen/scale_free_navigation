"""Sync chapter extracts. Add --pdf for a local proof using Pandoc 3 and XeLaTeX."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "MANUSCRIPT_DRAFT_EN.md"
CHAPTERS = (
    ("01_INTRODUCTION.md", "Introduction", "Results"),
    ("02_METHODOLOGY.md", "Materials and methods", "Data and code availability"),
    ("03_RESULTS.md", "Results", "Discussion"),
)
PAGE = "<!-- page -->"


def sync_chapters(source):
    for name, first, following in CHAPTERS:
        start = source.index(f"\n## {first}\n") + 1
        stop = source.index(f"\n## {following}\n", start)
        content = source[start:stop].replace(PAGE + "\n", "")
        content = re.sub(r"^#(?=#)", "", content, flags=re.MULTILINE)
        (HERE / name).write_text(content.rstrip() + "\n", encoding="utf-8")


def build_pdf(source):
    text = source.replace(PAGE, r"\clearpage")
    # Keep PNG previews in Markdown and embed vector versions in print.
    text = re.sub(r"(!\[.*?\]\(.*?)\.png\)", r"\1.pdf)", text)
    result = subprocess.run(
        ["pandoc", "--from=markdown-implicit_figures-smart", "--to=latex",
         "--top-level-division=section", "--wrap=none"],
        input=text, text=True, stdout=subprocess.PIPE, check=True, cwd=HERE,
    )
    with TemporaryDirectory() as out:
        work = Path(out)
        (work / "body.tex").write_text(result.stdout, encoding="utf-8")
        env = dict(os.environ, TEXINPUTS=str(work) + os.pathsep + os.getenv("TEXINPUTS", ""))
        for _ in range(2):
            run = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", "-halt-on-error",
                 f"-output-directory={work}", "draft.tex"],
                cwd=HERE, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            if run.returncode:
                print(run.stdout[-2500:])
                run.check_returncode()
        for line in run.stdout.splitlines():
            if any(key in line for key in ("Warning", "Overfull", "Missing character", "Output written")):
                print(line)
        shutil.copyfile(work / "draft.pdf", SOURCE.with_suffix(".pdf"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true")
    args = parser.parse_args()
    source = SOURCE.read_text(encoding="utf-8")
    for url in re.findall(r"\]\(([^)]+)\)", source):
        if "://" not in url and not (HERE / url).is_file():
            raise FileNotFoundError(url)
    sync_chapters(source)
    if args.pdf:
        build_pdf(source)
