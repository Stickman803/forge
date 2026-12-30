from __future__ import annotations

import base64
import collections
import hashlib
import http.client
import io
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

KINDS = {'image', 'input_image', 'image_url'}
LOOPBACK = re.compile(r'\Ahttp://((?:127\.0\.0\.1|localhost)(?::\d+)?)(/[!-~]*)\Z')
NAMED = re.compile(r'/([0-9a-f]{64})\.[a-z0-9]+\Z')
LINKS, LINKS_LOCK = collections.deque(), threading.Lock()


class PictureError(ValueError):
    pass


def loopback_bytes(host, target):
    with LINKS_LOCK:
        kept = next((pair for pair in LINKS if pair[0] == host), None)
        if kept:
            LINKS.remove(kept)
    for link in (kept and kept[1], http.client.HTTPConnection(host, timeout=30)):
        if not link:
            continue
        try:
            link.request('GET', target)
            answer = link.getresponse()
            data = answer.read()
        except (http.client.HTTPException, OSError):
            link.close()
            continue
        with LINKS_LOCK:
            LINKS.append((host, link))
            old = LINKS.popleft()[1] if len(LINKS) > 4 else None
        if old:
            old.close()
        return data if answer.status == 200 else None


def picture_source(part):
    given = next((part[key] for key in ('image_url', 'url', 'image', 'input_image') if part.get(key)), None)
    if isinstance(given, dict):
        given = given.get('url') or given.get('data')
    source = part.get('source')
    if given is None and isinstance(source, dict):
        given = source.get('url') or source.get('data')
    if not isinstance(given, str) or not given:
        raise PictureError('an image part without a url or data')
    return given


def picture_key(given):
    if LOOPBACK.match(given):
        named = NAMED.search(given)
        return named and named[1]
    if given.startswith('data:'):
        return 'data:' + hashlib.sha256(given.encode('utf-8', 'surrogatepass')).hexdigest()


def picture_bytes(part):
    given = picture_source(part)
    try:
        if given.startswith('data:'):
            return base64.b64decode(given.split(',', 1)[1])
        if (near := LOOPBACK.match(given)) and (data := loopback_bytes(*near.groups())) is not None:
            return data
        if given.startswith(('http://', 'https://')):
            with urllib.request.urlopen(given, timeout=30) as answer:
                return answer.read()
        if given.startswith('file://'):
            given = given[7:].lstrip('/') if re.match(r'^file:///[A-Za-z]:', given) else given[7:]
        if len(given) < 4096 and os.path.exists(given):
            return Path(given).read_bytes()
        return base64.b64decode(given, validate=True)
    except Exception as error:
        raise PictureError(f'cannot read the picture ({type(error).__name__}: {error})') from error


class PictureReader:
    ANSWER_S, KEEP_BYTES, KEEP_S, KNOWN = 120, 8 << 30, 600, 512
    END, QUIT, CARD = '.f32', b'Q\n', 'GLIMEYES_DEV'
    FILES = 'GLIMEYES_PACK', 'GLIMEYES_MAXTOK', 'EYES_PACK', 'M5EYES_PACK'

    def __init__(self, command, folder, room, env=None, idle_s=300, log=None, beside=False):
        self.command, self.room, self.env, self.idle_s, self.log, self.beside = command, room, env, idle_s, log, beside
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock, self.child, self.last, self.lent = threading.Lock(), None, 0.0, False
        self.known, self.known_lock = collections.OrderedDict(), threading.Lock()
        self.mark = '|'.join(self._stamp(path) for path in (*command, *map((env or os.environ).get, self.FILES)) if path)
        self._sweep()
        threading.Thread(target=self._idle, daemon=True).start()

    @staticmethod
    def _stamp(path):
        try:
            about = os.stat(path)
        except OSError:
            return str(path)
        return f'{path}:{about.st_size}:{int(about.st_mtime)}'

    def running(self):
        return self.child is not None and self.child.poll() is None

    def warm(self):
        with self.lock:
            self.last = time.monotonic()
            try:
                if not self.running():
                    self._start()
            except (PictureError, OSError):
                return

    def _start(self):
        self.stop()
        if not self.beside:
            self.room('V', True)
            self.lent = True
        try:
            self._open()
        except Exception:
            self.stop()
            raise

    def _open(self):
        out = open(self.log, 'ab') if self.log else subprocess.DEVNULL
        try:
            self.child = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=out, env=self.env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        finally:
            if self.log:
                out.close()
        line = self._line()
        if not line.startswith('READY'):
            raise PictureError(f"the picture reader did not start ({line or 'no answer'})")

    def _line(self):
        timer = threading.Timer(self.ANSWER_S, self.child.kill)
        timer.start()
        try:
            return self.child.stdout.readline().decode('utf-8', 'replace').strip()
        finally:
            timer.cancel()

    def stop(self):
        child, self.child = self.child, None
        if child is not None:
            try:
                child.stdin.write(self.QUIT)
                child.stdin.flush()
                child.wait(10)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                child.kill()
                child.wait(10)
        if self.lent:
            self.lent = False
            self.room('V', False)

    def _idle(self):
        while True:
            time.sleep(2)
            with self.lock:
                if self.child is not None and not self.beside and time.monotonic() - self.last > self.idle_s:
                    self.stop()

    def _order(self, data, picture, rows):
        picture.write_bytes(data)
        return f'ENC {picture} {rows}\n'

    def _said(self, line):
        said = re.match(r'OK (\d+) \d+ \d+ ([\d.]+) pre=([\d,]*) post=([\d,]*)', line)
        if said:
            before, after = ([int(i) for i in part.split(',') if i] for part in said.group(3, 4))
            return {'rows': int(said[1]), 'before': before[1:], 'after': after[:-1], 'ms': float(said[2])}

    def see(self, part):
        key = picture_key(picture_source(part))
        if key and (found := self._again(key)):
            return found
        found = self(picture_bytes(part))
        if key:
            with self.known_lock:
                self.known[key] = [found, time.time()]
                self.known.move_to_end(key)
                while len(self.known) > self.KNOWN:
                    self.known.popitem(last=False)
        return found

    def _again(self, key):
        with self.known_lock:
            if not (kept := self.known.get(key)):
                return None
            if not os.path.exists(kept[0]['path']):
                del self.known[key]
                return None
            kept[1] = time.time()
            self.known.move_to_end(key)
            return kept[0]

    def __call__(self, data):
        key = hashlib.sha1(data + self.mark.encode()).hexdigest()[:20]
        rows, about, picture = (self.folder / (key + end) for end in (self.END, '.json', '.img'))
        if found := self._found(rows, about):
            return found
        with self.lock:
            if found := self._found(rows, about):
                return found
            self.last = time.monotonic()
            try:
                order = self._order(data, picture, rows)
                self.room('H', True)
                try:
                    if not self.running():
                        self._start()
                    try:
                        self.child.stdin.write(order.encode())
                        self.child.stdin.flush()
                        line = self._line()
                    except OSError:
                        line = ''
                    self.last = time.monotonic()
                    if not line:
                        self.stop()
                finally:
                    self.room('H', False)
            finally:
                self._sweep()
            found = self._said(line)
            if not found:
                raise PictureError(f"the picture reader failed: {line or 'no answer'}")
            found['path'] = rows.as_posix()
            about.write_text(json.dumps(found))
            self._prune()
            return found

    @staticmethod
    def _found(rows, about):
        if rows.exists() and about.exists() and about.stat().st_mtime > time.time() - time.monotonic():
            os.utime(rows)
            return json.loads(about.read_text())
        return None

    def _sweep(self):
        for picture in self.folder.glob('*.img'):
            try:
                picture.unlink(missing_ok=True)
            except OSError:
                continue

    def _prune(self):
        self._sweep()
        with self.known_lock:
            used, total = {}, 0
            for found, at in self.known.values():
                used[found['path']] = max(at, used.get(found['path'], 0))
            files = [(max(about.st_mtime, used.get(rows.as_posix(), 0)), about.st_size, rows) for rows in self.folder.glob('*' + self.END) for about in [rows.stat()]]
            for at, size, rows in sorted(files, reverse=True):
                total += size
                if total > self.KEEP_BYTES and time.time() - at > self.KEEP_S:
                    rows.unlink(missing_ok=True)
                    rows.with_suffix('.json').unlink(missing_ok=True)


class QwenReader(PictureReader):
    END, QUIT, CARD = '.sve', b'QUIT\n', 'HIP_VISIBLE_DEVICES'
    START, PATCH, STOP = 248053, 248056, 248054

    def _said(self, line):
        if said := re.match(r'OK (\d+) \d+ \d+ ([\d.]+)', line):
            rows = int(said[1])
            return {'rows': rows, 'ids': [self.START, *[self.PATCH] * rows, self.STOP], 'ms': float(said[2])}


class MistralReader(PictureReader):
    END, CARD = '.bf16', 'M5EYES_DEV'
    PATCH, BREAK, STOP = 10, 12, 13
    SIDE, STEP = 1540, 28
    MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

    def _order(self, data, picture, rows):
        try:
            pixels, nx, ny = self.patches(data)
        except Exception as error:
            raise PictureError(f'cannot decode the picture ({type(error).__name__}: {error})') from error
        picture.write_bytes(pixels)
        return f'ENC {nx} {ny} {picture}|{rows}\n'

    def patches(self, data):
        import cv2
        import numpy as np
        from PIL import Image
        picture = Image.open(io.BytesIO(data))
        if picture.mode in ('RGBA', 'LA') or 'transparency' in picture.info:
            picture = picture.convert('RGBA')
            picture = Image.alpha_composite(Image.new('RGBA', picture.size, (255, 255, 255, 255)), picture)
        picture = picture.convert('RGB')
        wide, high = picture.size
        ratio = max(wide, high) / self.SIDE
        if ratio > 1:
            wide, high = max(1, round(wide / ratio)), max(1, round(high / ratio))
        nx, ny = ((n - 1) // self.STEP + 1 for n in (wide, high))
        x = cv2.resize(np.asarray(picture, dtype=np.float32), (nx * self.STEP, ny * self.STEP), interpolation=cv2.INTER_AREA)
        x = ((x / np.float32(255) - np.float32(self.MEAN)) / np.float32(self.STD)).transpose(2, 0, 1)
        return x.reshape(3, ny * 2, 14, nx * 2, 14).transpose(1, 3, 0, 2, 4).astype(np.float16).tobytes(), nx, ny

    def _said(self, line):
        if said := re.match(r'OK (\d+) (\d+) (\d+) ([\d.]+)', line):
            nx, ny = int(said[2]), int(said[3])
            ids = [i for row in range(ny) for i in (*[self.PATCH] * nx, self.STOP if row == ny - 1 else self.BREAK)]
            return {'rows': int(said[1]), 'ids': ids, 'ms': float(said[4])}


READERS = {'glimmer': PictureReader, 'qwen': QwenReader, 'mistral': MistralReader}
