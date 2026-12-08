"""Locations of large artifacts. Kept outside the course folder so cloud-sync (OneDrive, iCloud, Dropbox)
does not try to upload multi-GB model files. Override with the LLM_LAB_HOME environment variable."""
import os
import shutil
import sys
from pathlib import Path


def lab_home() -> Path:
    return Path(os.environ.get("LLM_LAB_HOME", Path.home() / "llm-lab"))


def gguf_dir() -> Path:
    return lab_home() / "models" / "gguf"


def results_dir() -> Path:
    d = lab_home() / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def llama_cpp_bin(name: str) -> Path | None:
    """Find a llama.cpp executable (e.g. 'llama-server') in $LLAMA_CPP_DIR, ~/llm-lab/llama.cpp, or PATH."""
    exe = name + (".exe" if sys.platform == "win32" else "")
    for d in (os.environ.get("LLAMA_CPP_DIR"), lab_home() / "llama.cpp", lab_home() / "llama.cpp" / "build" / "bin"):
        if d and (Path(d) / exe).exists():
            return Path(d) / exe
    found = shutil.which(name)
    return Path(found) if found else None
