"""Build calib.txt for portable.py.

    python3.13 makecalib.py                      # wikitext-2 from the HF hub
    python3.13 makecalib.py --repo Salesforce/wikitext --config wikitext-103-raw-v1
    python3.13 makecalib.py --from-files book.txt notes.txt

Any large English prose works. portable.py drops every line mentioning a task
operand, answer, cue word or control noun, so you do not need to clean this.
"""
import argparse, re
from pathlib import Path

SENT = re.compile(r"(?<=[.!?])\s+")


def sentences_from(texts, lo=8, hi=60, limit=None):
    out = []
    for t in texts:
        t = (t or "").strip()
        if not t or t.startswith("="):
            continue
        for part in SENT.split(t):
            part = " ".join(part.split())
            if lo <= len(part.split()) <= hi:
                out.append(part)
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out


def from_hub(repo, config, n):
    """Read the parquet export directly. Avoids the dataset-script resolution
    that breaks on newer huggingface_hub ('Repository id must be
    namespace/name')."""
    from huggingface_hub import list_repo_files, hf_hub_download
    import pyarrow.parquet as pq

    print(f"listing {repo} ...", flush=True)
    files = list_repo_files(repo, repo_type="dataset")
    want = [f for f in files
            if f.endswith(".parquet") and config in f and "train" in f.lower()]
    if not want:
        configs = sorted({f.split("/")[0] for f in files if f.endswith(".parquet") and "/" in f})
        raise SystemExit(f"no train parquet for config '{config}' in {repo}.\n"
                         f"available configs: {configs or '(none found)'}")
    texts = []
    for f in sorted(want):
        print(f"  downloading {f}", flush=True)
        path = hf_hub_download(repo, f, repo_type="dataset")
        col = pq.read_table(path)
        name = "text" if "text" in col.column_names else col.column_names[0]
        texts.extend(col.column(name).to_pylist())
        if len(texts) > n * 4:
            break
    return sentences_from(texts, limit=n)


def from_files(paths, n):
    texts = []
    for p in paths:
        texts.extend(Path(p).read_text(encoding="utf-8", errors="ignore").split("\n"))
    return sentences_from(texts, limit=n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="calib.txt")
    ap.add_argument("--lines", type=int, default=60000,
                    help="before filtering; portable.py drops task-contaminated lines")
    ap.add_argument("--repo", default="Salesforce/wikitext")
    ap.add_argument("--config", default="wikitext-2-raw-v1")
    ap.add_argument("--from-files", nargs="+", default=None)
    a = ap.parse_args()
    try:
        lines = (from_files(a.from_files, a.lines) if a.from_files
                 else from_hub(a.repo, a.config, a.lines))
    except SystemExit:
        raise
    except Exception as e:
        raise SystemExit(f"{type(e).__name__}: {e}\n\n"
                         "Fallback: download any large English text in a browser "
                         "(a Project Gutenberg .txt works) and run\n"
                         "  python3.13 makecalib.py --from-files THATFILE.txt")
    if not lines:
        raise SystemExit("no usable sentences found")
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    words = sum(len(l.split()) for l in lines)
    print(f"wrote {a.out}: {len(lines)} lines, ~{words} word anchors")
    print(f"(a 2048-wide map wants well over 8192; after crossmodel's task filter "
          f"expect roughly half of these to survive)")