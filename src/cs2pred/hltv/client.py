"""Polite, cached HTTP client for HLTV.

- Impersonates Chrome via curl_cffi (passes Cloudflare in most cases from residential IPs).
- Rate limit: >= MIN_DELAY seconds between network requests (+ jitter).
- Disk cache: every successful HTML response is stored under data/raw/html/<sha1>.html,
  so re-runs never hit the network for the same URL (unless refresh=True).
- Raises CloudflareBlocked when a challenge page is returned, so callers can fall back.
"""

from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

from curl_cffi import requests

BASE = "https://www.hltv.org"
ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "data" / "raw" / "html"
MIN_DELAY = 2.5
JITTER = 1.0


class CloudflareBlocked(RuntimeError):
    pass


class HLTVClient:
    def __init__(self, min_delay: float = MIN_DELAY, cache_dir: Path = CACHE_DIR):
        self.session = requests.Session(impersonate="chrome")
        self.min_delay = min_delay
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last = 0.0

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".html")

    def _wait(self) -> None:
        dt = time.monotonic() - self._last
        delay = self.min_delay + random.uniform(0, JITTER)
        if dt < delay:
            time.sleep(delay - dt)
        self._last = time.monotonic()

    @staticmethod
    def _is_challenge(status: int, text: str) -> bool:
        t = text[:5000].lower()
        return status in (403, 503) and ("cf-chl" in t or "just a moment" in t or "challenge" in t)

    def get(self, path_or_url: str, refresh: bool = False, retries: int = 3) -> str:
        url = path_or_url if path_or_url.startswith("http") else BASE + path_or_url
        cp = self._cache_path(url)
        if cp.exists() and not refresh:
            return cp.read_text(encoding="utf-8")
        last_exc: Exception | None = None
        for attempt in range(retries):
            self._wait()
            try:
                r = self.session.get(url, timeout=30)
            except Exception as e:  # network error -> backoff and retry
                last_exc = e
                time.sleep(5 * (attempt + 1))
                continue
            if self._is_challenge(r.status_code, r.text):
                raise CloudflareBlocked(f"Cloudflare challenge on {url}")
            if r.status_code == 429:
                time.sleep(30 * (attempt + 1))
                continue
            if r.status_code != 200:
                last_exc = RuntimeError(f"HTTP {r.status_code} on {url}")
                time.sleep(5 * (attempt + 1))
                continue
            cp.write_text(r.text, encoding="utf-8")
            return r.text
        raise last_exc or RuntimeError(f"failed {url}")

    def download(self, url: str, dest: Path, chunk: int = 1 << 20) -> Path:
        """Stream a binary file (e.g. demo archive) to dest. Not cached in html cache."""
        self._wait()
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = self.session.get(url, stream=True, timeout=120, allow_redirects=True)
        if r.status_code != 200:
            body = r.text if r.status_code in (403, 503) else ""
            if self._is_challenge(r.status_code, body):
                raise CloudflareBlocked(f"Cloudflare challenge on {url}")
            raise RuntimeError(f"HTTP {r.status_code} on {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for part in r.iter_content(chunk_size=chunk):
                f.write(part)
        tmp.replace(dest)
        return dest
