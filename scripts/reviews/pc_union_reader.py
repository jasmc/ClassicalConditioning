"""Serve a read-only combined PC/JOAQUIM view of split historical reviews.

Run in the foreground on the working PC and open the printed localhost URL.
Relative HTML links work without copying either source. Absolute filesystem
links and dynamic code that constructs them remain outside this reader.
"""
from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path, PurePosixPath
from urllib.parse import quote, unquote, urlsplit

from classical_conditioning.pc_working_storage import OUTPUTS, TECHNICAL, activation


def enrolled_review_files(rows):
    enrolled = {row['relative_path'].casefold(): row for row in rows}
    for key, row in tuple(enrolled.items()):
        if key.startswith(TECHNICAL.casefold() + '/'):
            enrolled.setdefault(OUTPUTS.casefold() + key[len(TECHNICAL):], row)
    return enrolled


def make_handler(pc, old, rows):
    pc, old = Path(pc).resolve(), Path(old).resolve()
    enrolled = enrolled_review_files(rows)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            text = unquote(urlsplit(self.path).path).lstrip('/')
            parts = PurePosixPath(text)
            if (not text or '\\' in text or ':' in text or any(p in ('.', '..') for p in parts.parts)
                    or parts.as_posix() != text):
                self.send_error(400); return
            row = enrolled.get(text.casefold())
            root = pc if row else old
            physical = PurePosixPath(row['relative_path']) if row else parts
            candidate = root.joinpath(*physical.parts)
            try:
                if not candidate.resolve().is_relative_to(root):
                    raise ValueError('Path escapes source root')
                raw = candidate.read_bytes()
                if row and (len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']):
                    raise ValueError('Enrolled file identity changed')
            except (OSError, ValueError):
                self.send_error(404); return
            self.send_response(200)
            self.send_header('Content-Type', mimetypes.guess_type(candidate.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers(); self.wfile.write(raw)

        def log_message(self, fmt, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('page', help='Project-home-relative review page')
    parser.add_argument('--pc', type=Path, default=Path('F:/Analysis + Paper'))
    parser.add_argument('--old', type=Path, default=Path('J:/Analysis + Paper'))
    args = parser.parse_args()
    if activation() is None:
        raise ValueError('PC working storage is not activated')
    pointer = json.loads((args.pc/'.pc-working-storage.json').read_bytes())
    raw = (args.pc/pointer['manifest']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != pointer['sha256']:
        raise ValueError('Activation manifest changed')
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(args.pc, args.old, json.loads(raw)['files']))
    print('Open http://127.0.0.1:%s/%s' % (server.server_port, quote(args.page, safe='/')), flush=True)
    print('Read-only review server; press Ctrl+C to stop.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
