"""Assemble the curriculum and notes into .site/docs for MkDocs; also used as a MkDocs hook."""
import re
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / ".site" / "docs"
CURRICULUM = ["README.md", "AI_POLICY.md", "PROGRESS.md", "data/README.md", "modules/*/README.md"]
ASSETS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
MATHJAX_CONFIG = """window.MathJax = {
  tex: {inlineMath: [["\\\\(", "\\\\)"]], displayMath: [["\\\\[", "\\\\]"]], processEscapes: true, processEnvironments: true},
  options: {ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex"}
};
document$.subscribe(() => MathJax.typesetPromise && MathJax.typesetPromise());
"""

_loader = SourceFileLoader("obsidian2gh", str(ROOT / "bin" / "obsidian2gh"))
o2g = module_from_spec(spec_from_loader("obsidian2gh", _loader))
_loader.exec_module(o2g)


def sources() -> dict[Path, bytes]:
    files: dict[Path, bytes] = {}
    for pattern in CURRICULUM:
        for src in sorted(ROOT.glob(pattern)):
            files[src.relative_to(ROOT)] = src.read_bytes()
    for src in sorted((ROOT / "workspace").rglob("*")):
        if src.suffix == ".md":
            stats = {"images": 0, "links": 0, "callouts": 0, "highlights": 0, "comments": 0,
                     "image blocks": 0, "unresolved": []}
            files[src.relative_to(ROOT)] = o2g.convert(src.read_text(), src, stats).encode()
        elif src.suffix.lower() in ASSETS:
            files[src.relative_to(ROOT)] = src.read_bytes()
    files[Path("assets/mathjax.js")] = MATHJAX_CONFIG.encode()
    return files


def assemble() -> None:
    """Sync sources into STAGE, writing only what changed so `mkdocs serve` doesn't rebuild forever."""
    files = sources()
    for rel, data in files.items():
        dest = STAGE / rel
        if not dest.exists() or dest.read_bytes() != data:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    for dest in sorted(STAGE.rglob("*"), reverse=True):
        rel = dest.relative_to(STAGE)
        if dest.is_file() and rel not in files:
            dest.unlink()
        elif dest.is_dir() and not any(dest.iterdir()):
            dest.rmdir()


def title(path: Path) -> str:
    m = re.search(r"^# (.+)$", path.read_text(), re.M)
    return m.group(1).strip() if m else path.stem


def nav() -> list:
    modules = [{title(p): p.relative_to(ROOT).as_posix()} for p in sorted(ROOT.glob("modules/*/README.md"))]
    notes = []
    for folder in sorted(p for p in (ROOT / "workspace").iterdir() if p.is_dir()):
        pages = [{title(p): p.relative_to(ROOT).as_posix()} for p in sorted(folder.rglob("*.md"))]
        if pages:
            notes.append({folder.name: pages})
    return [
        {"Home": "README.md"},
        {"Curriculum": modules},
        {"Notes": notes or ["workspace/README.md"]},
        {"Progress": "PROGRESS.md"},
        {"AI policy": "AI_POLICY.md"},
    ]


def on_config(config, **kwargs):
    config["nav"] = nav()
    return config


def on_pre_build(config, **kwargs):
    assemble()


if __name__ == "__main__":
    assemble()
