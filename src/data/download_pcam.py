"""Parallel, resumable, MD5-verified downloader for PatchCamelyon (Zenodo record 2546921).

Zenodo throttles single connections (~0.4 MB/s observed), so files are fetched with
parallel HTTP range requests. File names, sizes and MD5s come from the Zenodo API
(https://zenodo.org/api/records/2546921), queried at run time.

Usage:
    python src/data/download_pcam.py --files valid_x train_x test_x --workers 16
"""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import threading
import time
import subprocess
from concurrent.futures import ThreadPoolExecutor

RECORD_API = "https://zenodo.org/api/records/2546921"
PREFIX = "camelyonpatch_level_2_split_"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "data", "raw")
CHUNK = 16 * 1024 * 1024


def _curl(args, timeout=180):
    # curl is used instead of urllib because python.org builds on macOS may lack CA certificates.
    return subprocess.run(["curl", "-sSL", "--fail", "-m", str(timeout)] + args, capture_output=True, check=True).stdout


def record_files():
    d = json.loads(_curl([RECORD_API]))
    return {f["key"]: (f["size"], f["checksum"].split(":")[1], f["links"]["self"]) for f in d["files"]}


def fetch_range(url, start, end, retries=20):
    for attempt in range(retries):
        try:
            data = _curl(["-r", f"{start}-{end}", url])
            if len(data) == end - start + 1:
                return data
        except subprocess.CalledProcessError:
            pass
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"range {start}-{end} failed after {retries} attempts")


def download(key, size, md5, url, workers):
    gz_path = os.path.join(OUT, key)
    final = gz_path[:-3] if key.endswith(".gz") else gz_path
    in_progress = os.path.exists(gz_path + ".progress.json")
    done_gz = final != gz_path and os.path.exists(final)                       # decompressed .h5 present
    done_plain = final == gz_path and os.path.exists(final) and os.path.getsize(final) == size  # e.g. CSV
    if not in_progress and (done_gz or done_plain):
        print(f"[skip] {os.path.basename(final)} exists", flush=True)
        return
    prog_path = gz_path + ".progress.json"
    done = set(json.load(open(prog_path))) if os.path.exists(prog_path) else set()
    if not os.path.exists(gz_path) or os.path.getsize(gz_path) != size:
        with open(gz_path, "wb") as f:
            f.truncate(size)
        done = set()
    n_chunks = (size + CHUNK - 1) // CHUNK
    todo = [i for i in range(n_chunks) if i not in done]
    lock = threading.Lock()
    fd = os.open(gz_path, os.O_RDWR)
    t0 = time.time()
    got = [0]

    def work(i):
        s = i * CHUNK
        e = min(size, s + CHUNK) - 1
        data = fetch_range(url, s, e)
        os.pwrite(fd, data, s)
        with lock:
            done.add(i)
            got[0] += len(data)
            if len(done) % 8 == 0 or len(done) == n_chunks:
                json.dump(sorted(done), open(prog_path, "w"))
                rate = got[0] / max(time.time() - t0, 1e-6) / 1e6
                print(f"[{key}] {len(done)}/{n_chunks} chunks, {rate:.2f} MB/s", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    os.close(fd)
    json.dump(sorted(done), open(prog_path, "w"))
    h = hashlib.md5()
    with open(gz_path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    if h.hexdigest() != md5:
        print(f"[FAIL] md5 mismatch {key}: {h.hexdigest()} != {md5}", flush=True)
        sys.exit(1)
    print(f"[ok] md5 verified {key}", flush=True)
    os.remove(prog_path)
    if key.endswith(".gz"):
        with gzip.open(gz_path, "rb") as fi, open(final + ".part", "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 24)
        os.replace(final + ".part", final)
        os.remove(gz_path)
        print(f"[ok] decompressed {os.path.basename(final)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["valid_y", "test_y", "train_y", "valid_meta", "test_meta", "train_meta", "valid_x", "train_x", "test_x"])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = record_files()
    for short in a.files:
        key = next(k for k in files if k.startswith(PREFIX + short + "."))
        size, md5, url = files[key]
        print(f"[get] {key} ({size/1e6:.1f} MB)", flush=True)
        download(key, size, md5, url, a.workers)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
