#!/usr/bin/env python3
"""Public Google Drive folders (no account): listing through the embedded folder view, and file
downloads through the public download URL, resumable with Range.

usage: gdrive.py list <folder_id> [--depth N]
       gdrive.py get <file_id> <out_path>
"""

import html
import re
import sys
import time
import urllib.request
from pathlib import Path

ENTRY = re.compile(r'<a href="(https://drive\.google\.com/[^"]+)"[^>]*>.*?'
                   r'<div class="flip-entry-title">(.*?)</div>', re.S)


def _get(url, headers=None):
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}),
                                        timeout=60) as r:
                return r.read().decode('utf-8', 'replace')
        except OSError:
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))


def children(folder_id):
    """[(name, kind ('folder' or 'file'), id)]"""
    s = _get(f'https://drive.google.com/embeddedfolderview?id={folder_id}')
    out = []
    for url, name in ENTRY.findall(s):
        m = re.search(r'/folders/([\w-]+)', url)
        if m:
            out.append((html.unescape(name), 'folder', m.group(1)))
            continue
        m = re.search(r'/file/d/([\w-]+)', url) or re.search(r'id=([\w-]+)', url)
        if m:
            out.append((html.unescape(name), 'file', m.group(1)))
    return out


def walk(folder_id, depth, prefix=''):
    for name, kind, fid in children(folder_id):
        print(f'{prefix}{name}{"/" if kind == "folder" else ""}  {fid}')
        if kind == 'folder' and depth > 0:
            walk(fid, depth - 1, prefix + '  ')


def size_of(file_id):
    url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
    with urllib.request.urlopen(urllib.request.Request(url, headers={'Range': 'bytes=0-0'}),
                                timeout=60) as r:
        cr = r.headers.get('Content-Range')
        if cr:
            return int(cr.split('/')[1])
        if 'text/html' in r.headers.get('Content-Type', ''):
            raise RuntimeError(f'{file_id}: Drive answered with a page, not the file')
        return int(r.headers['Content-Length'])   # small files: sent whole, without Range


def get(file_id, out):
    out = Path(out)
    url = f'https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t'
    if out.exists():
        with open(out, 'rb') as f:
            if f.read(15).lower().startswith(b'<!doctype html'):
                out.unlink()   # an error page saved as the file's start: start again
    size = size_of(file_id)
    for attempt in range(5):
        have = out.stat().st_size if out.exists() else 0
        if have >= size:
            print(f'{out.name}: {size} bytes ok', flush=True)
            return
        try:
            r = urllib.request.Request(url, headers={'Range': f'bytes={have}-'})
            with urllib.request.urlopen(r, timeout=120) as resp:
                if 'text/html' in resp.headers.get('Content-Type', ''):
                    raise RuntimeError('Drive answered with a page (quota?), not the file')
                if have and resp.status != 206:
                    raise RuntimeError(f'HTTP {resp.status}: no Range')
                f = open(out, 'ab')
                t0, n = time.time(), 0
                with f:
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                        n += len(chunk)
                        if n % (512 << 20) < (1 << 20):
                            print(f'  {out.name}: {(have + n) / size:.0%}, '
                                  f'{n / (time.time() - t0) / 2**20:.1f} MiB/s', flush=True)
        except Exception as e:  # noqa: BLE001
            print(f'  {out.name}: {e}, resuming', flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise RuntimeError(f'{out.name}: incomplete')


if __name__ == '__main__':
    if sys.argv[1] == 'list':
        depth = int(sys.argv[sys.argv.index('--depth') + 1]) if '--depth' in sys.argv else 0
        walk(sys.argv[2], depth)
    elif sys.argv[1] == 'size':
        print(size_of(sys.argv[2]))
    else:
        get(sys.argv[2], sys.argv[3])
