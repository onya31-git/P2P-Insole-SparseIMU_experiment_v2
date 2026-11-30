"""
インソール圧力のアーチファクトの検出と補間 (config の pressure_clean)。

自作インソール (8 x 14 のマトリクス) には、収録中の衝撃や靴の圧迫で次のアーチファクトが出る
(調査結果は data/README.md の「圧力センサーのアーチファクト」):
  1. 振り切れ   : セルが上限値 (FL 3155 / FR 3135) に張り付く。FL の P6・FR の P11 はほぼ常に上限
  2. 欠落       : 行 (14 セル) やその一部が無負荷の値 (約 310) より大きく下がる。D5S4 の左足の行 5 など
  3. 一瞬のノイズ: 1〜2 サンプルだけ行・列の線や行列全体が跳ねる (ジョグなど衝撃の大きい動作で多い)
  4. 線の欠落   : 行 (14 セル) や列 (8 セル) 全体が無負荷の値 (荷重 0) に落ちる。両隣の線には荷重があるので
                  本当の荷重ではない。D4〜D6 の列 6 / 8 / 10 / 12 (FL)・7 / 9 / 11 (FR) は 1 本おきに、
                  サンプル単位で落ちたり戻ったりする。D4S3 の FL の列 12 はほぼ常に落ちている
  5. 線の浮き   : 行や列の全体が両隣より一様に高くなる。張り付いたセル (FL の P6・FR の P11) の列や、
                  隣の線が欠落した直後の線 (D5S4T1 の FL の行 5 → 行 6) に出る

処理 (センサーのサンプル単位。机置きデータのゼロ点を引く前の生の値に対して行う):
  検出
    - 振り切れ: 値が sat_level 以上で、周囲 8 セルの中央値が sat_isolated_ratio x sat_level 未満
                (周囲も高ければ本当に強い荷重なので残す)。
                被験者の学習データで stuck_ratio 以上の割合で振り切れているセル (張り付き) は常に異常
                (stuck_cells。stats.json の press_stuck に保存し、テスト時・リアルタイム処理で使う)
    - 欠落   : 値が floor_ratio x 無負荷の値 (机置きデータ A0 のセルごとの値) 未満。
                A0 の値が min_baseline 未満のデバイス (無負荷で 0 を出す D1 / D3 など) では判定しない
    - 一瞬のノイズ: 直前 spike_past サンプルの中央値と、直後 spike_future サンプルの中央値の
                両方から同じ向きに閾値以上離れている (荷重の変化なら直後もその値が続くので外れない)
    - 異常なセルが frame_ratio を超えるサンプルは全セルを異常とする (ここまでのセル単位の検出で数える)
    - 線の欠落・浮き (_line_artifacts): 荷重 (生の値 − 無負荷の値) を行・列ごとに両隣の線と比べ、
                線全体を異常とする。行列の端の線は判定しない (足の縁で本当に荷重が無いのと区別できない)
        欠落: 両隣に荷重がある位置の line_drop_frac 以上で、セルが両隣の小さい方の line_drop_ratio 倍以下
              (または無負荷より低い)
        浮き: 線のセルの line_lift_frac 以上が、両隣の大きい方の line_lift_ratio 倍 + line_lift_abs を超える
  補間 (異常なセルを次の順に埋める)
    1. 直前 hold_short サンプル以内に正常な値があればその値 (一瞬のノイズ・線が一瞬だけ落ちたとき)
    2. 上下左右の正常なセルの平均 → 斜めも含めた 8 近傍の平均 (張り付いたセル・線の欠落・浮き)
    3. 直前 hold_long サンプル以内の正常な値 (行列全体が続けて乱れたとき)
    4. 無負荷の値 (A0。無ければ 0)
  補間したセルは mask = 1 とし、mask_channel が有効ならモデルの入力の 2 チャネル目になる。

参照するのは「直前 hold_long + spike_past サンプル 〜 直後 spike_future サンプル」の範囲だけなので、
リアルタイム処理 (StreamCleaner) では spike_future サンプル遅れで、オフラインとまったく同じ値を出せる。

学習時のデータ拡張 (augment_pressure): 検出しきれないアーチファクトに強くするため、正規化した後の
チャンクに行・列の欠落 (補間した扱い, mask = 1) と、検出されない線状のノイズ・振り切れ (mask = 0) を加える。
"""
import collections

import numpy as np
import pandas as pd

ROWS, COLS = 8, 14
NUM_CELLS = ROWS * COLS

DEFAULTS = {
    'enabled': True,
    'sat_level': 3100.0,         # これ以上を振り切れとみなす (上限 FL 3155 / FR 3135)
    'sat_isolated_ratio': 0.3,   # 周囲 8 セルの中央値が sat_level のこの割合未満なら異常
    'stuck_ratio': 0.5,          # 被験者の学習データでこの割合以上振り切れているセルは常に異常 (張り付き)
    'floor_ratio': 0.5,          # 無負荷の値のこの割合を下回ったら欠落
    'min_baseline': 100.0,       # 無負荷の値がこれ未満のセルでは欠落を判定しない
    'spike_past': 5,             # 一瞬のノイズの判定に使う直前のサンプル数
    'spike_future': 2,           # 同じく直後のサンプル数 (= リアルタイム処理の遅れ [サンプル])
    'spike_abs': 300.0,          # 一瞬のノイズの閾値 (生の値)
    'spike_rel': 0.5,            # 同じく基準値に対する比 (大きい方を使う)
    'frame_ratio': 0.3,          # 異常なセルがこの割合を超えたら全セルを異常とする
    # 線の欠落・浮きは、設定が無い (追加前の config) と無効 (config.yaml では 0.15 / 1.5)
    'line_drop_ratio': 0.0,      # セルの荷重が両隣の線の同じ位置の小さい方のこの割合以下なら「抜け」(0 で無効)
    'line_drop_support': 50.0,   # 同じく両隣の荷重 (生の値 − 無負荷の値) がともにこれ以上の位置だけ判定
    'line_lift_ratio': 0.0,      # セルが両隣の大きい方の lift_ratio 倍 + line_lift_abs を超えたら「浮き」(0 で無効)
    'line_lift_abs': 100.0,      # 同じく差の最小値 (生の値)
    'line_drop_frac': 0.6,       # 判定できたセルのこの割合以上が抜けていたら線全体を欠落とする
    'line_lift_frac': 0.75,      # 線のセルのこの割合以上が浮いていたら線全体を浮きとする
    'hold_short': 3,             # 補間 1 の範囲 [サンプル]
    'hold_long': 30,             # 補間 3 の範囲 [サンプル]
    'mask_channel': True,        # 補間したセルの mask をモデルの入力 (2 チャネル目) にする
    'augment': {
        'prob': 0.5,             # チャンク・足ごとにアーチファクトを加える確率 (学習時のみ)
        'line_drop_sec': [0.1, 2.0],  # 行・列の欠落の長さ [s]
        'stripe_prob': 0.02,     # フレームごとに線状のノイズを加える確率
        'spike_prob': 0.01,      # フレームごとに単独のセルを振り切れさせる確率
    },
}

# 学習時とテスト時で一致している必要がある設定 (stats.json に保存して照合する)
_FLAG_KEYS = ('sat_level', 'sat_isolated_ratio', 'stuck_ratio', 'floor_ratio', 'min_baseline', 'spike_past',
              'spike_future', 'spike_abs', 'spike_rel', 'frame_ratio', 'hold_short', 'hold_long',
              'mask_channel')
# 線の欠落・浮きの設定。無効 (ratio = 0) のときは照合の文字列に入れない (追加する前に学習したモデルと一致させる)
_LINE_DROP_KEYS = ('line_drop_ratio', 'line_drop_support', 'line_drop_frac')
_LINE_LIFT_KEYS = ('line_lift_ratio', 'line_lift_abs', 'line_lift_frac')


def merge_config(cfg):
    """config.yaml の pressure_clean セクションに既定値を補う (None / 未指定なら無効)。"""
    if cfg is None:
        cfg = {'enabled': False}
    out = {k: v for k, v in DEFAULTS.items() if k != 'augment'}
    out.update({k: v for k, v in cfg.items() if k != 'augment'})
    out['augment'] = dict(DEFAULTS['augment'], **(cfg.get('augment') or {}))
    for k in ('spike_past', 'spike_future', 'hold_short', 'hold_long'):
        out[k] = int(out[k])
        if out[k] < 1:
            raise ValueError(f"pressure_clean.{k} は 1 以上にしてください: {out[k]}")
    for k in set(_LINE_DROP_KEYS + _LINE_LIFT_KEYS):
        out[k] = float(out[k] or 0.0)
    return out


def config_flags(cfg):
    """学習時とテスト時で前処理が一致しているかを確かめるための文字列。"""
    if not cfg['enabled']:
        return 'disabled'
    keys = list(_FLAG_KEYS)
    if cfg['line_drop_ratio'] > 0:
        keys += _LINE_DROP_KEYS
    if cfg['line_lift_ratio'] > 0:
        keys += _LINE_LIFT_KEYS
    return ','.join(f"{k}={cfg[k]}" for k in keys)


def input_channels(cfg):
    """圧力の入力のチャネル数 (値 + mask)。"""
    return 2 if cfg['enabled'] and cfg['mask_channel'] else 1


def receptive_field(cfg):
    """
    サンプル t の結果が依存する範囲 (直前 past サンプル, 直後 future サンプル)。
    StreamCleaner はこの範囲をためて処理する。
    """
    return cfg['hold_long'] + cfg['spike_past'], cfg['spike_future']


# ----------------------------------------------------------------------
# 検出
# ----------------------------------------------------------------------
def _neighbors_at(g, where, offsets, pad_mode='edge'):
    """
    g [N, 8, 14] のうち where ([N, 8, 14] の bool) のセルの近傍を [M, K] で返す (M = where の数)。
    pad_mode='edge' は記録の端を最も近いセルで埋め、'nan' は NaN (近傍なし) にする。
    """
    # np.pad は小さな配列では遅い (リアルタイム処理ではサンプルごとに呼ばれる) ので、直接埋める
    N, R, C = g.shape
    gp = np.full((N, R + 2, C + 2), np.nan)
    gp[:, 1:-1, 1:-1] = g
    if pad_mode == 'edge':
        gp[:, 0, 1:-1] = g[:, 0]
        gp[:, -1, 1:-1] = g[:, -1]
        gp[:, :, 0] = gp[:, :, 1]
        gp[:, :, -1] = gp[:, :, -2]
    n, r, c = np.nonzero(where)
    return np.stack([gp[n, r + 1 + di, c + 1 + dj] for di, dj in offsets], axis=-1)


_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_N8 = tuple((di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj)


def _window_median(x, before, after):
    """
    サンプル t について x[t-before : t] (after = 0) または x[t+1 : t+1+after] (before = 0) の中央値。
    範囲が記録の外に出る分は端の値で埋める。
    """
    N = len(x)
    if before:
        xp = np.concatenate([np.repeat(x[:1], before, axis=0), x], axis=0)
        w = np.lib.stride_tricks.sliding_window_view(xp[:N + before - 1], before, axis=0)
    else:
        xp = np.concatenate([x, np.repeat(x[-1:], after, axis=0)], axis=0)
        w = np.lib.stride_tricks.sliding_window_view(xp[1:], after, axis=0)
    return np.median(w, axis=-1)


def _beside(ap, skip, step):
    """
    内側の線 (1 〜 nl-2) それぞれの step 側 (±1) の隣の線 [N, nl-2, nc]。ap は線 [N, nl, nc] の前後に
    NaN の線を 1 本ずつ足したもの。隣の線が skip ([N, nl]) のサンプルでは 1 つ先の線を使う (行列の外なら NaN)。
    リアルタイム処理ではサンプルごとに呼ばれるので、線ごとのループにせずまとめて計算する。
    """
    nl = skip.shape[1]
    # ap の番号は元の線の番号 + 1
    near = ap[:, 2 + step:nl + step]                # 線 l + step (l = 1 .. nl-2)
    far = ap[:, 2 + 2 * step:nl + 2 * step]         # 線 l + 2 step (前後に足した NaN の線を含む)
    return np.where(skip[:, 1 + step:nl - 1 + step, None], far, near)


def _line_artifacts(load, ok, below, cfg):
    """
    線 (行または列) 単位のアーチファクト。load: [N, nl, nc] 荷重 (生の値 − 無負荷の値) を線ごとに並べたもの,
    ok: 同じ形の bool (他の検出で異常でないセル), below: 同じ形の bool (欠落 = 無負荷より低いと検出したセル)。
    戻り値 (欠落, 浮き) それぞれ [N, nl] の bool。
    行列の端の線は片側にしか隣が無く、本当に荷重が無い (足の縁) のと区別できないので判定しない。
      欠落: 両隣の同じ位置のセルがともに line_drop_support 以上の位置 (線の 1/4 以上必要) のうち、
            line_drop_frac 以上でセルが両隣の小さい方の line_drop_ratio 倍以下か、無負荷より低い
            (数セルだけ値が残る欠落も拾う)。
            隣の線も平均が line_drop_support 未満なら 1 つ先の線と比べる (1 本おきに欠落する列があるため)
      浮き: 線のセルの line_lift_frac 以上が、両隣の同じ位置のセルの大きい方の
            line_lift_ratio 倍 + line_lift_abs を超える。欠落した線は隣として使わず 1 つ先と比べる
    """
    N, nl, nc = load.shape
    Lm = np.where(ok, load, np.nan)
    Lp = np.full((N, nl + 2, nc), np.nan)             # 前後に NaN の線を足す
    Lp[:, 1:-1] = Lm
    cnt = ok.sum(axis=2)
    mean = np.where(cnt > 0, np.where(ok, load, 0.0).sum(axis=2) / np.maximum(cnt, 1), np.nan)
    drop = np.zeros((N, nl), dtype=bool)
    lift = np.zeros((N, nl), dtype=bool)
    v = Lm[:, 1:-1]                                   # 内側の線 [N, nl-2, nc]
    if cfg['line_drop_ratio'] > 0:
        low = ~(mean >= cfg['line_drop_support'])     # NaN (全セルが異常) も低い扱い
        need = max(2, int(np.ceil(nc / 4)))
        sup = np.minimum(_beside(Lp, low, -1), _beside(Lp, low, 1))   # 片側でも NaN なら判定しない
        bl = below[:, 1:-1]
        with np.errstate(invalid='ignore'):
            judged = (sup >= cfg['line_drop_support']) & (~np.isnan(v) | bl)   # 両隣に荷重がある位置
            gap = judged & (bl | (v <= cfg['line_drop_ratio'] * sup))
        nj = judged.sum(axis=2)
        drop[:, 1:-1] = (nj >= need) & (gap.sum(axis=2) >= cfg['line_drop_frac'] * nj)
    if cfg['line_lift_ratio'] > 0:
        gone = drop | (cnt == 0)
        nb = np.fmax(_beside(Lp, gone, -1), _beside(Lp, gone, 1))
        valid = ~np.isnan(v) & ~np.isnan(nb)
        with np.errstate(invalid='ignore'):
            up = valid & (v > cfg['line_lift_ratio'] * np.maximum(nb, 0.0) + cfg['line_lift_abs'])
        nv = valid.sum(axis=2)
        lift[:, 1:-1] = (nv * 2 >= nc) & (up.sum(axis=2) >= cfg['line_lift_frac'] * nv) & ~gone[:, 1:-1]
    return drop, lift


def stuck_cells(presses, cfg):
    """
    張り付いたセル (0 始まりの番号のリスト)。presses: 同じインソールの生の圧力 [N, 112] のリスト。
    靴の圧迫で常に振り切れているセル (FL の P6 など) は、周囲に荷重があると振り切れの判定 (周囲が低い) から
    漏れるため、被験者ごとに学習データから求めて常に異常とする。
    """
    presses = [np.asarray(p) for p in presses if len(p)]
    if not presses:
        return []
    x = np.concatenate(presses, axis=0)
    return [int(i) for i in np.flatnonzero((x >= cfg['sat_level']).mean(axis=0) >= cfg['stuck_ratio'])]


def detect(x, baseline, cfg, stuck=None):
    """
    x : [N, 112] 生の圧力, baseline : [112] 無負荷の値 (机置きデータ) または None,
    stuck : 張り付いたセルの番号 (stuck_cells) または None
    戻り値 : {'sat', 'floor', 'spike', 'frame'} それぞれ [N, 112] (frame は [N]) の bool と、まとめた invalid [N, 112]
    """
    N = len(x)
    g = x.reshape(N, ROWS, COLS)

    sat = g >= cfg['sat_level']
    if sat.any():
        nb_med = np.median(_neighbors_at(g, sat, _N8), axis=-1)
        sat[sat] = nb_med < cfg['sat_isolated_ratio'] * cfg['sat_level']
    sat = sat.reshape(N, NUM_CELLS)
    if stuck:
        sat[:, list(stuck)] = True

    floor = np.zeros((N, NUM_CELLS), dtype=bool)
    if baseline is not None:
        b = np.asarray(baseline, dtype=np.float64)
        use = b >= cfg['min_baseline']
        if use.any():
            floor[:, use] = x[:, use] < cfg['floor_ratio'] * b[use]

    ref_p = _window_median(x, cfg['spike_past'], 0)
    ref_f = _window_median(x, 0, cfg['spike_future'])
    thr = np.maximum(cfg['spike_abs'], cfg['spike_rel'] * np.minimum(ref_p, ref_f))
    dp, df = x - ref_p, x - ref_f
    spike = ((dp > thr) & (df > thr)) | ((dp < -thr) & (df < -thr))

    invalid = sat | floor | spike
    # 行列全体の乱れはセル単位の検出だけで判定する (欠落した線が多いだけのサンプルを丸ごと捨てないため)
    frame = invalid.mean(axis=1) > cfg['frame_ratio']

    line_drop = np.zeros((N, ROWS, COLS), dtype=bool)
    line_lift = np.zeros((N, ROWS, COLS), dtype=bool)
    if cfg['line_drop_ratio'] > 0 or cfg['line_lift_ratio'] > 0:
        load = (x - (0.0 if baseline is None else np.asarray(baseline, dtype=np.float64))).reshape(N, ROWS, COLS)
        ok = ~invalid.reshape(N, ROWS, COLS)
        below = floor.reshape(N, ROWS, COLS)
        d, u = _line_artifacts(load, ok, below, cfg)                                  # 行 (14 セル)
        line_drop |= d[:, :, None]
        line_lift |= u[:, :, None]
        d, u = _line_artifacts(*(a.transpose(0, 2, 1) for a in (load, ok, below)), cfg)   # 列 (8 セル)
        line_drop |= d[:, None, :]
        line_lift |= u[:, None, :]
    line_drop = line_drop.reshape(N, NUM_CELLS)
    line_lift = line_lift.reshape(N, NUM_CELLS)

    invalid = invalid | line_drop | line_lift
    invalid[frame] = True
    return {'sat': sat, 'floor': floor, 'spike': spike, 'frame': frame,
            'line_drop': line_drop, 'line_lift': line_lift, 'invalid': invalid}


# ----------------------------------------------------------------------
# 補間
# ----------------------------------------------------------------------
def _hold(xv, limit):
    """xv (異常は NaN) の各サンプルについて、直前 limit サンプル以内で最も新しい正常な値 (無ければ NaN)。"""
    prev = np.vstack([np.full((1, xv.shape[1]), np.nan), xv[:-1]])
    return pd.DataFrame(prev).ffill(limit=limit - 1).to_numpy() if limit > 1 else prev


def _spatial(xv, todo):
    """todo のセルについて、正常な近傍 (上下左右 → 8 近傍) の平均 (無ければ NaN)。戻り値は [N, 112]。"""
    N = len(xv)
    g = xv.reshape(N, ROWS, COLS)
    out = np.full(g.shape, np.nan)
    for offs in (_N4, _N8):
        where = todo.reshape(N, ROWS, COLS) & np.isnan(out)
        if not where.any():
            break
        nb = _neighbors_at(g, where, offs, pad_mode='nan')
        ok = ~np.isnan(nb)
        cnt = ok.sum(axis=-1)
        s = np.where(ok, nb, 0.0).sum(axis=-1)
        vals = np.full(len(nb), np.nan)
        vals[cnt > 0] = s[cnt > 0] / cnt[cnt > 0]
        out[where] = vals
    return out.reshape(N, NUM_CELLS)


def clean(x, baseline, cfg, stuck=None):
    """
    x : [N, 112] 生の圧力 (センサーのサンプル単位), baseline / stuck : detect() と同じ
    戻り値 : (cleaned [N, 112], mask [N, 112] (補間したセル = 1.0), info (検出の集計))
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x.copy(), np.zeros_like(x), {}
    det = detect(x, baseline, cfg, stuck)
    inv = det['invalid']
    out = x.copy()
    if inv.any():
        xv = np.where(inv, np.nan, x)
        fill = np.full(x.shape, np.nan)
        cands = (lambda todo: _hold(xv, cfg['hold_short']), lambda todo: _spatial(xv, todo),
                 lambda todo: _hold(xv, cfg['hold_long']))
        for make in cands:
            todo = inv & np.isnan(fill)
            if not todo.any():
                break
            c = make(todo)
            fill[todo] = c[todo]
        todo = inv & np.isnan(fill)
        if todo.any():
            b = (np.zeros(NUM_CELLS) if baseline is None
                 else np.where(np.asarray(baseline) >= cfg['min_baseline'], baseline, 0.0))
            fill[todo] = np.broadcast_to(b, x.shape)[todo]
        out[inv] = fill[inv]
    info = {
        'samples': int(len(x)),
        'invalid_ratio': round(float(inv.mean()), 5),
        'saturated_ratio': round(float(det['sat'].mean()), 5),
        'dropout_ratio': round(float(det['floor'].mean()), 5),
        'spike_ratio': round(float(det['spike'].mean()), 5),
        'line_drop_ratio': round(float(det['line_drop'].mean()), 5),
        'line_lift_ratio': round(float(det['line_lift'].mean()), 5),
        'bad_frames': int(det['frame'].sum()),
        # 収録の半分以上で異常だったセル (P 番号)。張り付き・欠落し続けているセル
        'persistent_cells': [int(i) + 1 for i in np.flatnonzero(inv.mean(axis=0) > 0.5)],
    }
    return out, inv.astype(np.float64), info


class StreamCleaner:
    """
    リアルタイム処理用。サンプルを 1 つずつ受け取り、spike_future サンプル遅れで clean() と同じ値を返す。
    受け取ったサンプルに付いている任意のデータ (時刻・IMU など) も一緒に遅らせて返す。
    各サンプルの検出は前後 spike_past / spike_future サンプルだけで決まるので、サンプルごとに 1 回だけ行い、
    補間に使う過去のサンプル (異常は NaN) を hold_long サンプル分ためておく
    (受け取るたびにバッファ全体を clean() し直すと、線の判定を加えたときリアルタイムに間に合わなかった)。
    """
    def __init__(self, baseline, cfg, stuck=None):
        self.cfg = cfg
        self.baseline = baseline
        self.stuck = stuck
        self.sp, self.fu = cfg['spike_past'], cfg['spike_future']
        self.raw = collections.deque(maxlen=self.sp + 1 + self.fu)      # [(payload, press [112])]
        self.hist = collections.deque(maxlen=max(cfg['hold_long'], cfg['hold_short']))  # 出力済みの xv
        self.n_in = 0        # 受け取ったサンプル数
        b = np.zeros(NUM_CELLS) if baseline is None else np.asarray(baseline, dtype=np.float64)
        self.fill_base = b if baseline is None else np.where(b >= cfg['min_baseline'], b, 0.0)

    @staticmethod
    def _last_valid(hist, limit):
        """hist [n, 112] の最後の limit サンプルのうち、セルごとに最も新しい正常な値 (無ければ NaN)。"""
        h = hist[-limit:]
        if len(h) == 0:
            return np.full(NUM_CELLS, np.nan)
        valid = ~np.isnan(h)
        last = len(h) - 1 - np.argmax(valid[::-1], axis=0)
        return np.where(valid.any(axis=0), h[last, np.arange(NUM_CELLS)], np.nan)

    def push(self, payload, press):
        """戻り値: 出力できるようになったサンプルのリスト [(payload, cleaned [112], mask [112])]。"""
        self.raw.append((payload, np.asarray(press, dtype=np.float64)))
        self.n_in += 1
        j = self.n_in - 1 - self.fu          # 直後 spike_future サンプルがそろったサンプルの通し番号
        if j < 0:
            return []
        # サンプル j の前後 (記録の先頭では先頭から)。clean() と同じく範囲外は端の値で埋まる
        items = list(self.raw)[-(min(j, self.sp) + 1 + self.fu):]
        i = len(items) - 1 - self.fu
        w = np.stack([it[1] for it in items])
        inv = detect(w, self.baseline, self.cfg, self.stuck)['invalid'][i]
        x = w[i]
        xv = np.where(inv, np.nan, x)
        out = x.copy()
        if inv.any():
            # clean() と同じ順番 (直前の値 (短) → 近傍 → 直前の値 (長) → 無負荷の値)
            hist = np.array(self.hist) if self.hist else np.empty((0, NUM_CELLS))
            fill = np.full(NUM_CELLS, np.nan)
            cands = (lambda todo: self._last_valid(hist, self.cfg['hold_short']),
                     lambda todo: _spatial(xv[None], todo[None])[0],
                     lambda todo: self._last_valid(hist, self.cfg['hold_long']))
            for make in cands:
                todo = inv & np.isnan(fill)
                if not todo.any():
                    break
                fill[todo] = make(todo)[todo]
            todo = inv & np.isnan(fill)
            fill[todo] = self.fill_base[todo]
            out[inv] = fill[inv]
        self.hist.append(xv)
        return [(items[i][0], out, inv.astype(np.float64))]


# ----------------------------------------------------------------------
# 学習時のデータ拡張
# ----------------------------------------------------------------------
def augment_pressure(p, mask, cfg, fps, rng):
    """
    正規化した後の 1 チャンク・1 足の圧力にアーチファクトを加える (その場で書き換える)。
    p : [T, 112] (正規化済み), mask : [T, 112] or None, rng : np.random.Generator
    """
    ac = cfg['augment']
    if rng.random() >= ac['prob']:
        return
    T = len(p)
    g = p.reshape(T, ROWS, COLS)
    lo, hi = float(np.percentile(p, 1)), float(p.max())
    hi = max(hi, lo + 1e-3)

    # 行または列の欠落 → 補間した扱い (上下 / 左右の平均で埋めて mask = 1)
    n_lo = max(1, int(ac['line_drop_sec'][0] * fps))
    n = int(rng.integers(n_lo, max(n_lo, int(ac['line_drop_sec'][1] * fps)) + 1))
    t0 = int(rng.integers(0, max(1, T - n)))
    sl = slice(t0, min(T, t0 + n))
    m = mask.reshape(T, ROWS, COLS) if mask is not None else None
    if rng.random() < 0.7:
        r = int(rng.integers(0, ROWS))
        nb = [i for i in (r - 1, r + 1) if 0 <= i < ROWS]
        g[sl, r, :] = g[sl][:, nb, :].mean(axis=1)
        if m is not None:
            m[sl, r, :] = 1.0
    else:
        c = int(rng.integers(0, COLS))
        nb = [j for j in (c - 1, c + 1) if 0 <= j < COLS]
        g[sl, :, c] = g[sl][:, :, nb].mean(axis=2)
        if m is not None:
            m[sl, :, c] = 1.0

    # 検出されなかった線状のノイズ (mask は 0 のまま)
    for t in np.flatnonzero(rng.random(T) < ac['stripe_prob']):
        k = int(rng.integers(1, 3))
        amp = rng.uniform(0.2, 1.0) * (hi - lo)
        if rng.random() < 0.5:
            g[t:t + k, int(rng.integers(0, ROWS)), :] += amp
        else:
            g[t:t + k, :, int(rng.integers(0, COLS))] += amp
    # 単独のセルの振り切れ (mask は 0 のまま)
    for t in np.flatnonzero(rng.random(T) < ac['spike_prob']):
        g[t, int(rng.integers(0, ROWS)), int(rng.integers(0, COLS))] = hi
    np.minimum(g, hi, out=g)
