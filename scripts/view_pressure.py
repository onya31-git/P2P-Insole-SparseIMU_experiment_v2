"""
インソールの圧力分布を、前処理 (アーチファクトの補間) の前後で見比べるツール。

    uv run scripts/view_pressure.py                    # ブラウザが開く。画面上で収録を選ぶ
    uv run scripts/view_pressure.py --id D5S4T1        # 最初に表示する収録
    uv run scripts/view_pressure.py --no-browser --port 8770

ローカルに HTTP サーバー (127.0.0.1) を立て、scripts/view_pressure.html を開く。収録を選ぶと、
学習・テストと同じ関数で前処理した結果を返す:
    - 読み込み          : InsoleIMUDataset._read_sensor_csv (タイムスタンプの並べ替え・重複の削除)
    - 無負荷の値 (ゼロ点): 机置きデータ (A0)。InsoleIMUDataset._static_calib と同じ探し方
                          (同じ D?S? → 同じ収集回 D? の他の被験者)
    - 張り付いたセル    : stats.json (学習済みモデル) の press_stuck。無ければ被験者の学習データから求める
    - 検出と補間        : dataset/pressure_clean.py の detect / clean (config.yaml の pressure_clean の値)
表示はセンサーのサンプル単位 (約 60 Hz) で、mocap の 100 Hz への補間・T ポーズの体重基準化・正規化の前の値。
「補間後 − ゼロ点」はモデルに入る圧力の元 (この後 T ポーズの合計で割り、統計量で正規化する)。

オフラインの処理 (dataset/, train.py, test.py) は変更せず、読み込むだけ。
"""
import argparse
import fnmatch
import glob
import gzip
import http.server
import json
import os
import struct
import sys
import threading
import traceback
import webbrowser
from collections import OrderedDict
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset import pressure_clean as pclean                                   # noqa: E402
from dataset.dataset import InsoleIMUDataset, SENSOR_RE, subject_key            # noqa: E402
from utils.paths import load_config, get_paths, DEFAULT_CONFIG                  # noqa: E402

FEET = ('FL', 'FR')
HTML = Path(__file__).with_suffix('.html')

# セルごとの検出の種類 (ビットフラグ。ブラウザ側と同じ値)
SAT, FLOOR, SPIKE, FRAME, STUCK, LDROP, LLIFT = 1, 2, 4, 8, 16, 32, 64


class _A0Finder:
    """InsoleIMUDataset._static_calib をそのまま使うための最小限の入れ物 (机置きデータの探し方を揃える)。"""
    _read_sensor_csv = staticmethod(InsoleIMUDataset._read_sensor_csv)
    _static_calib = InsoleIMUDataset._static_calib

    def __init__(self, data_path):
        self.data_path = str(data_path)
        self._a0_cache = {}


class PressureData:
    def __init__(self, config):
        self.config = config
        self.paths = get_paths(config)
        self.data_dir = Path(self.paths.data_dir)
        self.cfg = pclean.merge_config(dict(config.get('pressure_clean') or {}, enabled=True))
        self.calib_cfg = config.get('calibration') or {}
        ds = config.get('dataset') or {}
        self.train_ids = self._patterns(ds.get('train_ids'))
        self.test_ids = self._patterns(ds.get('test_ids'))
        self.a0 = _A0Finder(self.data_dir)
        self.stats = {}
        if Path(self.paths.stats).exists():
            with open(self.paths.stats, encoding='utf-8') as f:
                self.stats = json.load(f)
        self.files = self._find_files()
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _patterns(ids):
        if ids is None:
            return None
        return [str(i).upper() for i in ([ids] if isinstance(ids, str) else ids)]

    def _find_files(self):
        """{data_id: {'FL': path, 'FR': path, 'folder': train/test}} (机置きデータの calib は除く)。"""
        files = {}
        for path in sorted(glob.glob(str(self.data_dir / 'sensor' / '*' / '*.csv'))):
            folder = Path(path).parent.name
            m = SENSOR_RE.match(os.path.basename(path))
            if folder == 'calib' or not m or m.group(2).upper() not in FEET:
                continue
            d = files.setdefault(m.group(1).upper(), {'folder': folder})
            d[m.group(2).upper()] = path
        return {k: v for k, v in files.items() if all(f in v for f in FEET)}

    def _usage(self, data_id, folder):
        """config の train_ids / test_ids での使われ方。"""
        def match(pats):
            return any(fnmatch.fnmatch(data_id, p) for p in pats)
        if self.train_ids is None and self.test_ids is None:
            return folder
        if self.train_ids is not None and match(self.train_ids):
            return 'train'
        if self.test_ids is not None and match(self.test_ids):
            return 'test'
        return 'unused'

    def listing(self):
        order = {'train': 0, 'test': 1, 'unused': 2}
        items = [{'id': d, 'folder': v['folder'], 'usage': self._usage(d, v['folder'])} for d, v in self.files.items()]
        items.sort(key=lambda x: (order.get(x['usage'], 3), x['id']))
        return {'recordings': items,
                'stats': str(self.paths.stats) if self.stats else None,
                'pressure_zero': bool(self.calib_cfg.get('enabled', True) and self.calib_cfg.get('pressure_zero', True))}

    def _stuck(self, key):
        """張り付いたセル {foot: [0 始まりの番号]} と、その出どころ。"""
        st = self.stats.get(key) or {}
        if st.get('press_stuck') is not None:
            return {f: [int(i) for i in st['press_stuck'].get(f, [])] for f in FEET}, 'stats.json (学習済みモデル)'
        # 学習時と同じく、被験者の学習データ (train_ids、無ければ sensor/train) から求める
        ids = [d for d, v in self.files.items() if subject_key(d) == key and
               (self._usage(d, v['folder']) == 'train' if self.train_ids is not None else v['folder'] == 'train')]
        if not ids:
            ids = [d for d in self.files if subject_key(d) == key]
        res = {}
        for f in FEET:
            presses = [InsoleIMUDataset._read_sensor_csv(self.files[d][f], True)[2] for d in ids]
            res[f] = pclean.stuck_cells(presses, self.cfg)
        return res, f"このツールで計算 ({', '.join(sorted(ids))})"

    def load(self, data_id):
        data_id = data_id.upper()
        with self._lock:
            if data_id in self._cache:
                self._cache.move_to_end(data_id)
                return self._cache[data_id]
        if data_id not in self.files:
            raise FileNotFoundError(f"{data_id} の FL / FR の CSV が data/sensor/ にありません")
        key = subject_key(data_id)
        a0 = self.a0._static_calib(key)
        stuck, stuck_src = self._stuck(key)
        feet, t0 = {}, None
        raw = {f: InsoleIMUDataset._read_sensor_csv(self.files[data_id][f], True) for f in FEET}
        t0 = min(raw[f][0][0] for f in FEET)
        meta = {'id': data_id, 'subject': key, 'a0': a0['source'] if a0 else None,
                'stuck_source': stuck_src, 'feet': {}, 'cfg': {k: v for k, v in self.cfg.items() if k != 'augment'}}
        arrays = []
        for f in FEET:
            t_ms, _, press = raw[f]
            c = ((a0 or {}).get('parts') or {}).get(f) or {}
            baseline = c.get('press_zero')
            det = pclean.detect(press, baseline, self.cfg, stuck.get(f))
            cleaned, mask, info = pclean.clean(press, baseline, self.cfg, stuck.get(f))
            code = (det['sat'] * SAT | det['floor'] * FLOOR | det['spike'] * SPIKE |
                    det['line_drop'] * LDROP | det['line_lift'] * LLIFT).astype(np.uint8)
            code[det['frame']] |= FRAME
            if stuck.get(f):
                code[:, stuck[f]] |= STUCK
            assert np.array_equal(code != 0, mask > 0)
            n = len(press)
            meta['feet'][f] = {
                'n': int(n),
                'fps': round(float((n - 1) / max((t_ms[-1] - t_ms[0]) / 1000.0, 1e-6)), 2),
                'max_raw': float(press.max()),
                'zero': None if baseline is None else [round(float(v), 1) for v in baseline],
                'stuck': [int(i) for i in stuck.get(f, [])],
                'info': info,
            }
            arrays += [(f'{f}.t', ((t_ms - t0) / 1000.0).astype(np.float32)),
                       (f'{f}.raw', np.clip(np.rint(press), 0, 65535).astype(np.uint16)),
                       (f'{f}.clean', np.clip(np.rint(cleaned), 0, 65535).astype(np.uint16)),
                       (f'{f}.code', code)]
        payload = _pack(meta, arrays)
        print(f"[view_pressure] {data_id}: FL {meta['feet']['FL']['n']} / FR {meta['feet']['FR']['n']} サンプル, "
              f"補間したセル FL {meta['feet']['FL']['info']['invalid_ratio']:.1%} / "
              f"FR {meta['feet']['FR']['info']['invalid_ratio']:.1%} ({len(payload) / 1e6:.1f} MB)")
        with self._lock:
            self._cache[data_id] = payload
            while len(self._cache) > 4:
                self._cache.popitem(last=False)
        return payload


def _pack(meta, arrays):
    """[uint32 JSON の長さ][JSON][配列 ...] (各配列は 4 バイト境界から)。JSON の 'arrays' に位置と型を書く。"""
    blobs, layout, off = [], [], 0
    for name, a in arrays:
        b = a.tobytes()
        pad = (-len(b)) % 4
        layout.append({'name': name, 'dtype': str(a.dtype), 'offset': off, 'length': int(a.size)})
        blobs.append(b + b'\0' * pad)
        off += len(b) + pad
    meta = dict(meta, arrays=layout)
    head = json.dumps(meta, ensure_ascii=False).encode('utf-8')
    head += b' ' * ((-len(head)) % 4)
    return gzip.compress(struct.pack('<I', len(head)) + head + b''.join(blobs), compresslevel=1)


def make_handler(store, initial_id):
    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, body, ctype, gz=False, status=200):
            self.send_response(status)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            if gz:
                self.send_header('Content-Encoding', 'gzip')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path in ('/', '/index.html'):
                    self._send(HTML.read_bytes(), 'text/html; charset=utf-8')
                elif url.path == '/api/list':
                    body = dict(store.listing(), initial=initial_id)
                    self._send(json.dumps(body, ensure_ascii=False).encode('utf-8'), 'application/json')
                elif url.path == '/api/data':
                    data_id = (parse_qs(url.query).get('id') or [''])[0]
                    self._send(store.load(data_id), 'application/octet-stream', gz=True)
                else:
                    self._send(b'not found', 'text/plain', status=404)
            except Exception as e:   # エラーは画面に出す
                if not isinstance(e, FileNotFoundError):
                    traceback.print_exc()
                self._send(str(e).encode('utf-8'), 'text/plain; charset=utf-8', status=500)

        def log_message(self, fmt, *args):
            pass
    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=str(DEFAULT_CONFIG))
    ap.add_argument('--id', default=None, help='最初に表示する収録 (例 D5S4T1)')
    ap.add_argument('--port', type=int, default=8770, help='使えなければ次の番号を順に試す')
    ap.add_argument('--no-browser', action='store_true')
    args = ap.parse_args()

    store = PressureData(load_config(args.config))
    if not store.files:
        sys.exit(f"{store.data_dir / 'sensor'} に FL / FR の CSV がありません")
    initial = (args.id or '').upper() or None
    if initial and initial not in store.files:
        sys.exit(f"{initial} の FL / FR の CSV がありません")
    print(f"[view_pressure] 収録 {len(store.files)} 件, 張り付いたセル: "
          f"{'stats.json ' + str(store.paths.stats) if store.stats else '学習データから計算'}")

    httpd = None
    for port in range(args.port, args.port + 20):
        try:
            httpd = http.server.ThreadingHTTPServer(('127.0.0.1', port), make_handler(store, initial))
            break
        except OSError:
            continue
    if httpd is None:
        sys.exit(f"ポート {args.port}〜{args.port + 19} が使えません")
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"[view_pressure] {url} を開いてください (終了は Ctrl+C)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == '__main__':
    main()
