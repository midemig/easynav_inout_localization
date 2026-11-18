#!/usr/bin/env python3
"""Anonymous access to a public OneDrive share (by default the i2Nav-Robot one, the authors'
download link; --share <link> for any other, e.g. M2DGR's per-file links).

1. An anonymous "badger" token for OneDrive's public web app id (no account).
2. The share redeemed with it (Prefer: autoredeem); without this the listing fails.
3. The folder's children, each with a temporary pre-authenticated @content.downloadUrl (it
   accepts Range). The URLs expire soon: list again instead of keeping them.

usage: onedrive.py [--share <link>] list [<folder>]
       onedrive.py [--share <link>] get <folder> <out_dir> [<name> ...]   (resumes partial files)
       ('-' as <folder>: the share's root; a share of one file lists that file)
"""

import base64
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHARE = 'https://1drv.ms/f/c/7da41598f6f07e02/EgJ-8PaYFaQggH3CBQAAAAABlmP45s_NHaBuLd3xXk04AA'
APP_ID = '5cbed6ac-a083-4e14-b191-b4ba07653de2'  # OneDrive web
API = 'https://my.microsoftpersonalcontent.com/_api/v2.0'


def _req(url, token=None, data=None, headers=None):
    h = {'Content-Type': 'application/json'} if data is not None else {}
    if token:
        h['Authorization'] = 'Badger ' + token
    h.update(headers or {})
    r = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                               headers=h, method='POST' if data is not None else 'GET')
    for attempt in range(6):
        try:
            with urllib.request.urlopen(r, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 5:   # a client error does not go away by retrying
                raise
            time.sleep(5 * (attempt + 1))
        except OSError:  # URLError, SSL errors, timeouts: the API fails now and then
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))


def token():
    return _req('https://api-badgerp.svc.ms/v1.0/token', data={'appId': APP_ID})['token']


def share_id(url):
    return 'u!' + base64.urlsafe_b64encode(url.encode()).decode().rstrip('=')


def root(tok):
    url = f'{API}/shares/{share_id(SHARE)}/driveitem'
    try:
        return _req(url + '?$expand=children', tok, headers={'Prefer': 'autoredeem'})
    except urllib.error.HTTPError as e:
        if e.code != 422:   # a file: it has no children to expand
            raise
        return _req(url, tok, headers={'Prefer': 'autoredeem'})


def files(folder=None, tok=None):
    """{name: (size, downloadUrl or None, id)} of the share's root or of one of its folders."""
    tok = tok or token()
    r = root(tok)
    if 'file' in r:  # a share of a single file
        return {r['name']: (r.get('size', 0), r.get('@content.downloadUrl'), r['id'])}
    items = r.get('children', [])
    if folder and folder != '-':
        sub = [c for c in items if c['name'] == folder]
        if not sub:
            raise KeyError(folder)
        drive = sub[0]['parentReference']['driveId']
        items = _req(f'{API}/drives/{drive}/items/{sub[0]["id"]}/children', tok,
                     headers={'Prefer': 'autoredeem'})['value']
    return {c['name']: (c.get('size', 0), c.get('@content.downloadUrl'), c['id']) for c in items}


PART = 256 << 20


def download(folder, name, path, size, workers=8):
    """Parallel ranged download in parts of PART bytes into a file of its final size; the parts
    done are kept in <path>.parts, so it resumes. Each part gets a fresh URL when it fails."""
    path = Path(path)
    done_file = path.with_name(path.name + '.parts')
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()
    if not path.exists() or path.stat().st_size != size:
        if done:
            done = set()
        done_file.write_text('[]')  # first: a file of the final size is not taken as complete
        with open(path, 'wb') as f:
            f.truncate(size)
    parts = [k for k in range((size + PART - 1) // PART) if k not in done]
    lock = threading.Lock()
    state = {'url': files(folder)[name][1], 'bytes': 0, 't0': time.time()}

    def fetch(k):
        a, b = k * PART, min(size, (k + 1) * PART) - 1
        for attempt in range(8):
            try:
                r = urllib.request.Request(state['url'], headers={'Range': f'bytes={a}-{b}'})
                with urllib.request.urlopen(r, timeout=120) as resp, open(path, 'r+b') as f:
                    if resp.status != 206:
                        raise RuntimeError(f'HTTP {resp.status} instead of 206')
                    f.seek(a)
                    n = 0
                    while chunk := resp.read(1 << 20):
                        f.write(chunk)
                        n += len(chunk)
                    if n != b - a + 1:
                        raise RuntimeError(f'part {k}: {n} of {b - a + 1} bytes')
                with lock:
                    done.add(k)
                    done_file.write_text(json.dumps(sorted(done)))
                    state['bytes'] += n
                    rate = state['bytes'] / (time.time() - state['t0']) / 2**20
                    print(f'  {name}: {len(done)}/{(size + PART - 1) // PART} parts, '
                          f'{rate:.1f} MiB/s', flush=True)
                return
            except Exception as e:  # noqa: BLE001
                print(f'  {name} part {k}: {e}, retrying', flush=True)
                time.sleep(5 * (attempt + 1))
                with lock:
                    try:
                        state['url'] = files(folder)[name][1]
                    except Exception:  # noqa: BLE001
                        pass
        raise RuntimeError(f'part {k} failed')

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch, parts))
    if len(done) == (size + PART - 1) // PART:
        done_file.unlink()


def main():
    global SHARE
    if sys.argv[1] == '--share':
        SHARE = sys.argv[2]
        del sys.argv[1:3]
    cmd = sys.argv[1]
    if cmd == 'list':
        for name, (size, url, _) in files(sys.argv[2] if len(sys.argv) > 2 else None).items():
            print(f'{size / 2**20:12.1f} MiB  {name}  {"url" if url else ""}')
    elif cmd == 'get':
        folder, out = sys.argv[2], Path(sys.argv[3])
        out.mkdir(parents=True, exist_ok=True)
        wanted = set(sys.argv[4:])
        for name, (size, _, _) in sorted(files(folder).items()):
            if wanted and name not in wanted:
                continue
            p = out / name
            if p.exists() and p.stat().st_size == size and \
                    not p.with_name(p.name + '.parts').exists():
                print(f'{name}: already complete', flush=True)
                continue
            download(folder, name, p, size)
            print(f'{name}: {size} bytes ok', flush=True)


if __name__ == '__main__':
    main()
