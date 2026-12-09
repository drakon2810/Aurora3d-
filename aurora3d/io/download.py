import io
import shutil
import sys
import tarfile
import time
import zipfile
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RETRY_CODES = {429, 500, 502, 503, 504}


def _progress(done, total):
    if total:
        sys.stdout.write(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB")
    else:
        sys.stdout.write(f"\r  {done / 1e6:8.1f} MB")
    sys.stdout.flush()


def fetch(request, read=True, tries=8):
    """urlopen that waits and tries again when the server is busy (429 Too Many Requests) or the connection drops."""
    for attempt in range(tries):
        try:
            if not read:
                return urlopen(request, timeout=60)
            with urlopen(request, timeout=60) as r:
                return r.status, r.headers, r.read()
        except HTTPError as e:
            if e.code not in RETRY_CODES or attempt == tries - 1:
                raise
            wait = e.headers.get("Retry-After", "")
            wait = int(wait) if wait.isdigit() else 10 * 2 ** attempt
            err = f"HTTP {e.code}"
        except (URLError, IncompleteRead, ConnectionError, TimeoutError) as e:
            if attempt == tries - 1:
                raise
            wait, err = 10 * 2 ** attempt, e
        wait = min(wait, 300)
        print(f"\n  server did not answer ({err}), trying again in {wait}s")
        time.sleep(wait)


def download(url, dest):
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"downloading {url}")
    with fetch(url, read=False) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            _progress(done, total)
    print()
    tmp.replace(dest)
    return dest


def extract_tar(archive, dest):
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


class RangeNotSupported(Exception):
    pass


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file using HTTP range requests."""

    def __init__(self, url):
        self.url = url
        self.pos = 0
        status, headers, _ = fetch(Request(url, headers={"Range": "bytes=0-0"}))
        if status != 206:
            raise RangeNotSupported(url)
        self.size = int(headers["Content-Range"].split("/")[-1])
        self.fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        status, _, data = fetch(Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"}))
        if status != 206:
            raise RangeNotSupported(self.url)
        n = len(data)
        buf[:n] = data
        self.pos += n
        self.fetched += n
        return n


def extract_from_remote_zip(url, dest, keep, cache_zip=None):
    """Extract members for which keep(name) is true.

    Tries to read only those members with range requests; if the server does
    not support it, downloads the whole archive to cache_zip first.
    """
    dest = Path(dest)
    try:
        raw = HttpRangeFile(url)
        fileobj = io.BufferedReader(raw, buffer_size=8 << 20)
        print(f"reading {url} (only the needed files)")
    except RangeNotSupported:
        if cache_zip is None:
            raise
        raw = None
        fileobj = open(download(url, cache_zip), "rb")

    with fileobj, zipfile.ZipFile(fileobj) as zf:
        members = sorted((m for m in zf.infolist() if not m.is_dir() and keep(m.filename)),
                         key=lambda m: m.header_offset)
        if not members:
            raise RuntimeError("nothing to extract, check the scene name")
        total = sum(m.compress_size for m in members)
        done = 0
        for m in members:
            target = dest / m.filename
            if not target.resolve().is_relative_to(dest.resolve()):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            done += m.compress_size
            _progress(done, total)
        print()
    return len(members)
