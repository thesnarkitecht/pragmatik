"""Identify the installed DeepSeek engine source, including the collective and weight reader."""
import hashlib
from pathlib import Path


def engine_revision():
    package = Path(__file__).resolve().parent
    files = [*package.glob("*.py"), package.parent / "comm.py", package.parent / "ernie/st.py"]
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(package.parent)).encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


ENGINE_REVISION = engine_revision()
