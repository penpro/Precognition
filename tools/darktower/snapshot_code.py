"""Copy the code a job runs with into <dest>/code_at_run_<time>/ with a SHA256SUMS file, and say whether it is the same code as
the job's previous attempt. The T3a modules are not in git, so this copy is the record of what made a result.
  python tools/darktower/snapshot_code.py D:\\Precognition\\results\\t3a_block"""
import hashlib
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GLOBS = ("precog/*.py", "precog/lm/*.py", "tests/*.py", "tools/darktower/*.py", "tools/darktower/*.sh", "tools/darktower/jobs/*.cmd")


def sums(root: Path) -> dict:
    return {str(f.relative_to(root)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest()
            for g in GLOBS for f in sorted(root.glob(g)) if f.is_file()}


def main(dest: str) -> None:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    before = sorted(dest.glob("code_at_run_*"))
    out = dest / f"code_at_run_{time.strftime('%Y%m%d_%H%M%S')}"
    now = sums(REPO)
    for rel in now:
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, out / rel)
    (out / "SHA256SUMS").write_text("".join(f"{h}  {rel}\n" for rel, h in now.items()), encoding="utf-8")
    if not before:
        print(f"code snapshot {out.name}: {len(now)} files (first attempt)")
        return
    old = {x.split("  ", 1)[1]: x.split("  ", 1)[0] for x in (before[-1] / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if x}
    diff = sorted(k for k in set(old) | set(now) if old.get(k) != now.get(k))
    print(f"code snapshot {out.name}: {len(now)} files, " + ("the same as " + before[-1].name if not diff else
          f"DIFFERS from {before[-1].name} in {len(diff)} files: {', '.join(diff[:10])}"))


if __name__ == "__main__":
    main(sys.argv[1])
