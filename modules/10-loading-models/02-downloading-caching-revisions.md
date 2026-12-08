# Lesson 10.2 — Downloading, caching, revisions

> **Track notes:** All tracks. Nothing here needs a GPU. **Prerequisites:** 10.1. **Effort:** 1 h.

## 1. Learning objectives

1. Explain the Hugging Face cache layout: `refs/`, `snapshots/` and `blobs/`.
2. Download only the files you need with the `hf` CLI and `hf_hub_download`/`snapshot_download`.
3. Pin a revision by commit hash and work fully offline.
4. Inspect and clean the cache.

## 2. Conceptual explanation

Every Hub repository is a git repository. A **revision** can be a branch (`main`), a tag, or a commit hash. Only the
commit hash is immutable. The library keeps one shared cache under `HF_HOME` (default `~/.cache/huggingface`).
Models live in `HF_HUB_CACHE = $HF_HOME/hub`. Every library uses this cache: Transformers, Diffusers,
sentence-transformers, vLLM and `hf`. A file you download once is reused by all of them.

## 3. Internal mechanics

```
hub/models--Qwen--Qwen2.5-0.5B-Instruct/
  refs/main                 -> text file containing the commit hash
  snapshots/<commit>/...    -> the repo's files as symlinks
  blobs/<sha256 or git sha> -> the actual bytes, stored once
```

When you request a file, the library resolves the revision to a commit, either through `refs/` or through an HTTP
`HEAD` request. It then checks whether that commit's snapshot already has the file. If not, it downloads the blob and
creates the symlink. Two revisions that share an unchanged 1 GB safetensors file share one blob.

On Windows without Developer Mode, symlinks cannot be created. The cache then **copies** files instead, which uses
more disk space; the library warns once when this happens.

Large files are now served by the Hub's **Xet** storage backend through `hf_xet`. Xet transfers deduplicated chunks,
so re-downloading a slightly changed model fetches only the chunks that changed.

## 4. Mathematics (worked example)

Suppose you keep two revisions of a 7B bf16 model, and the second revision changed only `tokenizer.json` (7 MB) and
`config.json`. Weights take 2 × 7.6 × 10⁹ B ≈ 15.2 GB.

- **With blob deduplication:** disk use is 15.2 GB + 2 × 7 MB ≈ 15.2 GB.
- **With the Windows copy fallback:** disk use is 30.4 GB.
- **Download cost of revision 2:** with Xet chunk deduplication, the second download moves only the changed chunks,
  a few MB instead of 15 GB.

## 5. Practical implementation

[`code/hf_cache_tour.py`](code/hf_cache_tour.py) does five things:

1. prints the cache paths;
2. lists the largest cached repos;
3. walks the layout of the course model;
4. resolves `config.json` at the pinned commit with `local_files_only=True`;
5. starts a child process with `HF_HUB_OFFLINE=1`, which loads a cached repo and fails on an uncached one.

```bash
python modules/10-loading-models/code/hf_cache_tour.py
```

Output on the reference machine (huggingface_hub 2.5.0):

```
HF_HOME      = C:\Users\<you>\.cache\huggingface
HF_HUB_CACHE = C:\Users\<you>\.cache\huggingface\hub
cache: 33 repos, 16.82 GiB on disk
  model   Qwen/Qwen2.5-0.5B-Instruct                       0.93 GiB  1 revision(s), refs=['main']
layout of models--Qwen--Qwen2.5-0.5B-Instruct:
  refs/  main -> 7ae557604adf67be50417f59c2c2f167def9a775
  snapshots/  7ae557604adf67be50417f59c2c2f167def9a775
  blobs/  (10 entries)
hf_hub_download(revision=7ae557604adf..., local_files_only=True)
  -> ...\snapshots\7ae557604adf67be50417f59c2c2f167def9a775\config.json
  is symlink: True  -> resolves to blobs/0dbb161213629a23...
HF_HUB_OFFLINE=1 child process:
  cached repo  : qwen2 24 layers -> OK
  uncached repo: OSError - We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the cached files.
```

(The listing is shortened; the full output lists the eight largest repos.)

**The `hf` CLI** (`hf --help` lists `auth`, `cache`, `download`, `models`, `repos` and other commands):

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF --include "*q4_k_m*" --dry-run       # 1 file, 491.4M
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --dry-run
                                                                                 # 0 of 10 files to download (cached)
hf download Qwen/Qwen2.5-0.5B-Instruct-GGUF --include "*q8_0*" --local-dir ~/llm-lab/models/gguf
hf cache ls                       # columns: id, size, last_accessed, last_modified, refs
hf cache rm model/<repo>          # delete a repo;  hf cache prune  removes detached revisions
hf cache verify <repo>            # re-check the checksums
```

The two `--dry-run` commands were run on the reference machine. The other commands are standard usage taken from
`hf <cmd> --help`.

**In Python:**

```python
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                         revision="7ae557604adf67be50417f59c2c2f167def9a775")
```

**Environment variables:**

| Variable | Effect |
|---|---|
| `HF_HOME` | root of the cache |
| `HF_HUB_CACHE` | model cache location only |
| `HF_HUB_OFFLINE=1` | never touch the network |
| `HF_TOKEN` | token for gated or private repos |
| `HF_XET_HIGH_PERFORMANCE=1` | faster Xet transfers |

## 6. Performance implications

- **First load vs later loads.** Download time dominates a model's first load. Every later load reads from disk
  through mmap; Lesson 10.4 shows loads of 1–10 s.
- **Offline mode.** `HF_HUB_OFFLINE=1` also removes the per-file `HEAD` requests. Those add noticeable latency on a
  slow network, even when every file is already cached.
- **Disk location.** Put `HF_HOME` on a fast local SSD. Do not use a OneDrive-synced folder: it is slow, and sync
  tools fight with multi-GB blobs.

## 7. Experiments

1. Run `hf download ... --dry-run` with and without `--include`, and compare the reported totals.
2. Set `HF_HUB_OFFLINE=1` and load a model by **branch name**. Does it still work? (It does when `refs/main` exists.)
3. Use `hf cache ls` to find your three largest repos and decide which to `hf cache rm`.

## 8. Common mistakes

- Pinning `revision="main"` and believing the run is reproducible. Pin the commit hash.
- Downloading every GGUF quant in a repo by forgetting `--include`. GGUF repos can hold 10–40 GB.
- Copying files out of `snapshots/` on Windows and getting tiny symlink placeholders instead of the data.
- Running in an air-gapped environment without `HF_HUB_OFFLINE=1`, which leads to long timeouts.

## 9. Best practices

- Record the model id and commit hash in every result. `save_result` stores whatever config you pass, and P1's
  `config.json` pins the commit.
- Set `HF_HOME` once per machine, and use `--local-dir` only for files that another tool (llama.cpp) needs at a
  fixed path.
- Prefer safetensors and GGUF files from the original organisation (Lesson 10.1).

## 10. Knowledge checks

1. What do `refs/`, `snapshots/` and `blobs/` hold?
2. Why is `revision="main"` not reproducible?
3. What does `HF_HUB_OFFLINE=1` change for a cached model?
4. Why can a Windows cache use twice the disk space of a Linux cache?

<details><summary>Answers</summary>

1. `refs/` maps branch and tag names to commit hashes. `snapshots/<commit>/` holds the repo tree as symlinks.
   `blobs/` holds the deduplicated file contents.
2. `main` is a moving pointer. A later push changes which commit, and therefore which weights, it resolves to.
3. The library makes no network calls: it resolves revisions from `refs/` and the local snapshots, and raises
   `OSError` for anything that is not cached.
4. Without symlink permission, the library copies each file into the snapshot instead of linking to the blob.

</details>

## References

- Hub cache guide: https://huggingface.co/docs/huggingface_hub/guides/manage-cache
- `hf` CLI: https://huggingface.co/docs/huggingface_hub/en/guides/cli
- Environment variables: https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables
- Xet storage: https://huggingface.co/docs/hub/storage-backends
