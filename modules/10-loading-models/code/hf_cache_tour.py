"""Lesson 10.2 -- how the Hugging Face cache stores repos, revisions and files, and how offline mode behaves.

No downloads: everything uses local_files_only / HF_HUB_OFFLINE=1.

Run:
  ~/llm-lab/venv/Scripts/python modules/10-loading-models/code/hf_cache_tour.py
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from llmlab import DEFAULT_MODEL  # noqa: E402

PINNED = "7ae557604adf67be50417f59c2c2f167def9a775"  # Qwen2.5-0.5B-Instruct commit used by the course


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=PINNED)
    ap.add_argument("--uncached", default="Qwen/Qwen2.5-3B-Instruct", help="a repo NOT in the cache")
    args = ap.parse_args()
    try:
        import huggingface_hub as hh
        from huggingface_hub import constants, hf_hub_download, scan_cache_dir
    except ImportError:
        sys.exit("pip install huggingface_hub")

    print(f"huggingface_hub {hh.__version__}")
    print(f"HF_HOME      = {constants.HF_HOME}")
    print(f"HF_HUB_CACHE = {constants.HF_HUB_CACHE}")
    print(f"HF_HUB_OFFLINE = {constants.HF_HUB_OFFLINE}   (env var set: {'HF_HUB_OFFLINE' in os.environ})")

    info = scan_cache_dir()
    print(f"\ncache: {len(info.repos)} repos, {info.size_on_disk / 2**30:.2f} GiB on disk")
    for repo in sorted(info.repos, key=lambda r: -r.size_on_disk)[:8]:
        print(f"  {repo.repo_type:<7} {repo.repo_id:<45} {repo.size_on_disk / 2**30:>7.2f} GiB  "
              f"{len(repo.revisions)} revision(s), refs={sorted(r for rev in repo.revisions for r in rev.refs)}")

    repo_dir = Path(constants.HF_HUB_CACHE) / ("models--" + args.model.replace("/", "--"))
    print(f"\nlayout of {repo_dir.name}:")
    for sub in ("refs", "snapshots", "blobs"):
        d = repo_dir / sub
        if d.exists():
            items = sorted(d.iterdir())
            print(f"  {sub}/  ({len(items)} entries)")
            for it in items[:3]:
                extra = f" -> {it.read_text().strip()}" if sub == "refs" else ""
                print(f"     {it.name}{extra}")

    path = hf_hub_download(args.model, "config.json", revision=args.revision, local_files_only=True)
    p = Path(path)
    print(f"\nhf_hub_download(revision={args.revision[:12]}..., local_files_only=True)\n  -> {p}")
    print(f"  is symlink: {p.is_symlink()}  -> resolves to blobs/{p.resolve().name[:16]}...")

    # offline mode in a child process (env var must be set before huggingface_hub is imported)
    code = ("from transformers import AutoConfig\n"
            f"c = AutoConfig.from_pretrained('{args.model}', revision='{args.revision}'); print('  cached repo  :', c.model_type, c.num_hidden_layers, 'layers -> OK')\n"
            "try:\n"
            f"    AutoConfig.from_pretrained('{args.uncached}')\n"
            "except Exception as e:\n"
            "    print('  uncached repo:', type(e).__name__, '-', str(e).splitlines()[0][:120])\n")
    print(f"\nHF_HUB_OFFLINE=1 child process:")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_VERBOSITY="error")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    print(out.stdout.rstrip() or out.stderr[-500:])


if __name__ == "__main__":
    main()
