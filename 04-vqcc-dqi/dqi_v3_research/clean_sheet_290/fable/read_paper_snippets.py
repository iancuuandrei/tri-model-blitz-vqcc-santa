# SPDX-License-Identifier: Apache-2.0
"""Bounded read of the public competition paper (arXiv:2610.23832) to locate the scoring rule.

One HTTPS GET per candidate URL, generic client name, 20 s timeout, at most 4 MiB read,
nothing written to disk. Prints short text windows around the scoring keywords only.
"""
import html
import re
import sys
import urllib.request

URLS = ("https://arxiv.org/html/2610.23832", "https://arxiv.org/html/2610.23832v1",
        "https://arxiv.org/abs/2610.23832")
KEYS = tuple(sys.argv[1:]) or ("Clopper", "principal eigenvector", "2^{-128}", "1/16", "popcount")
for url in URLS:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib research-reader"})
        with urllib.request.urlopen(req, timeout=20) as r:
            raw = r.read(4 * 1024 * 1024)
            status = r.status
    except Exception as exc:  # report openly, try the next candidate
        print("FAIL %s : %r" % (url, exc))
        continue
    text = raw.decode("utf-8", "replace")
    title = re.search(r"<title>(.*?)</title>", text, re.S)
    plain = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)))
    print("OK %s status=%s bytes=%d title=%r" % (url, status, len(raw), title.group(1).strip()[:160] if title else None))
    shown = 0
    for key in KEYS:
        for m in list(re.finditer(re.escape(key), plain))[:2]:
            a, b = max(0, m.start() - 260), min(len(plain), m.end() + 340)
            print("--- [%s] ...%s..." % (key, plain[a:b]))
            shown += 1
    if shown:
        sys.exit(0)
print("no scoring text located")
