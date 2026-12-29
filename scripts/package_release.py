"""Make a portable source release with exactly one policy and no game files."""

import hashlib
import json
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent.parent
FIXED = (
    ".gitignore",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "checkpoints/best.pt",
    "checkpoints/SHA256SUMS",
    "configs/all-stages.yaml",
    "configs/research.yaml",
    "configs/legacy.yaml",
    "configs/mario.yaml",
    "configs/search50.yaml",
    "configs/control.yaml",
    "configs/dynamics.yaml",
    "configs/goals.yaml",
    "configs/rnd.yaml",
    "docs/training.md",
    "docs/mario-research-plan.md",
    "docs/mario-research.md",
    "docs/mario-experiments.md",
    "results/summary.json",
    "results/stages.csv",
    "results/training.csv",
    "scripts/package_release.py",
    "scripts/summarize.py",
)


def build():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    name = f"GameGPT-{version}"
    files = {ROOT / item for item in FIXED}
    for directory in ("src/gamegpt", "tests"):
        files.update((ROOT / directory).rglob("*.py"))
    if (ROOT / "LICENSE").is_file():
        files.add(ROOT / "LICENSE")
    for path in files:
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Expected a regular file inside this checkout: {path}")
    digest = hashlib.sha256((ROOT / "checkpoints/best.pt").read_bytes()).hexdigest()
    checksum = (ROOT / "checkpoints/SHA256SUMS").read_text().split()
    results = json.loads((ROOT / "results/summary.json").read_text())
    if checksum != [digest, "best.pt"] or results["checkpoint"]["sha256"] != digest:
        raise ValueError("Checkpoint digest does not match the release measurements")
    config = (ROOT / "configs/all-stages.yaml").read_text()
    if f"initialize_sha256: {digest}" not in config:
        raise ValueError("Fine-tuning config must use the measured release checkpoint")
    directory = ROOT / "dist"
    directory.mkdir(exist_ok=True)
    archive = directory / f"{name}.zip"
    temporary = archive.with_suffix(".tmp")
    with ZipFile(temporary, "w") as package:
        for file in sorted(files):
            # Fixed paths, mode and timestamps keep local machine metadata out of the zip.
            item = ZipInfo(name + "/" + file.relative_to(ROOT).as_posix())
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            package.writestr(item, file.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(temporary) as package:
        policies = [n for n in package.namelist() if n.endswith(".pt")]
        if policies != [name + "/checkpoints/best.pt"] or package.testzip() is not None:
            raise ValueError("Invalid release archive")
        if hashlib.sha256(package.read(policies[0])).hexdigest() != digest:
            raise ValueError("The archived checkpoint differs from the measured one")
    temporary.replace(archive)
    print(f"{archive} ({len(files)} files, {archive.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build()
