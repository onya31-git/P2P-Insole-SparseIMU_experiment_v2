"""
学習時の時間方向のデータ拡張 (config.yaml の time_augment) と、検証用のブロックの切り出し (training.validation)。

time_augment
    チャンクの開始位置をランダムにずらし (random_offset)、確率 speed_prob で再生速度を speed 倍
    (対数一様) に変えて切り出す。被験者ごとの動作の速さの違い (D4S3T1 のジョグは他の被験者の約 2 倍) に
    強くするため。センサーの値は再生速度に合わせて変える:
      ジャイロ           : 倍率 f を掛ける (角速度は動作の速さに比例)
      加速度             : 重力 (1 秒の移動平均) はそのまま、それ以外の成分に f^2 を掛ける
      圧力・正解の姿勢など : 時刻をずらして線形補間するだけ (衝撃で増える圧力は再現しない)
    imu_features の重力・線形加速度、pressure_features とは併用できない (値の変換が未対応)。

validation
    学習の収録を block_sec 秒のブロックに分け、every 個に 1 個を検証に回す (収録ごとに位置をずらす)。
    検証ブロックの前後 margin_sec 秒は学習にも使わない (隣のフレームはほぼ同じ姿勢のため)。
"""
import numpy as np

DEFAULTS = {
    'enabled': False,
    'random_offset': True,     # チャンクの開始位置を ±seq_len/2 の範囲でランダムにずらす
    'speed_prob': 0.5,         # 再生速度を変える確率
    'speed': [0.8, 1.25],      # 再生速度の倍率の範囲 (対数一様)
}

VAL_DEFAULTS = {
    'enabled': False,
    'block_sec': 30.0,
    'every': 8,
    'margin_sec': 1.0,
}

ACC_LP_SEC = 1.0   # 加速度の重力成分とみなす移動平均の窓 [s]


def merge_config(cfg):
    c = dict(DEFAULTS)
    c.update(cfg or {})
    return c


def merge_val_config(cfg):
    c = dict(VAL_DEFAULTS)
    c.update(cfg or {})
    return c


def holdout_masks(n, rec_index, cfg, fps):
    """
    収録 (n フレーム) の検証ブロックのマスクと、学習から除くマスク (検証ブロック + 前後の余白) を返す。
    rec_index: 収録の通し番号 (ブロックの位置を収録ごとにずらす)
    """
    block = max(1, int(round(cfg['block_sec'] * fps)))
    every = int(cfg['every'])
    k = np.arange(n) // block
    val = (k + 3 * rec_index + every // 2) % every == 0
    m = int(round(cfg['margin_sec'] * fps))
    drop = val.copy()
    if m > 0 and val.any():
        # 検証ブロックの前後 m フレームも学習から除く (累積和で膨張)
        c = np.concatenate([[0], np.cumsum(val.astype(int))])
        lo = np.clip(np.arange(n) - m, 0, n)
        hi = np.clip(np.arange(n) + m + 1, 0, n)
        drop = (c[hi] - c[lo]) > 0
    return val, drop


def moving_average(x, win):
    """時間方向 (axis 0) の中心の移動平均 (端は窓を縮める)。"""
    n = len(x)
    c = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x, axis=0)], axis=0)
    h = win // 2
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) + h + 1, 0, n)
    shape = (-1,) + (1,) * (x.ndim - 1)
    return (c[hi] - c[lo]) / (hi - lo).reshape(shape)


def sample_positions(seg_start, seg_end, nominal, seq_len, cfg, rng):
    """
    切り出すフレームの位置 (小数) [seq_len] と再生速度 f を返す。
    [seg_start, seg_end) は使ってよい連続区間、nominal はチャンクの本来の開始位置。
    """
    f = 1.0
    if rng.random() < float(cfg['speed_prob']):
        lo, hi = cfg['speed']
        f = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    for _ in range(2):
        span = (seq_len - 1) * f
        last = seg_end - 1 - span            # 開始位置の上限
        jit = seq_len // 2 if cfg['random_offset'] else 0
        a, b = max(seg_start, nominal - jit), min(last, nominal + jit)
        if b >= a:
            break
        f = 1.0                              # 区間が短く収まらないときは等速
    else:
        return np.arange(seq_len, dtype=np.float64) + nominal, 1.0
    if f == 1.0:
        start = int(rng.integers(int(np.ceil(a)), int(np.floor(b)) + 1))
    else:
        start = rng.uniform(a, b)
    return start + np.arange(seq_len) * f, f


def resample(x, pos, nearest=False):
    """x [N, ...] を小数のフレーム位置 pos [T] で線形補間 (nearest なら最も近いフレーム) する。"""
    if nearest:
        return x[np.clip(np.rint(pos).astype(int), 0, len(x) - 1)]
    i0 = np.clip(np.floor(pos).astype(int), 0, len(x) - 1)
    i1 = np.clip(i0 + 1, 0, len(x) - 1)
    w = (pos - i0).reshape((-1,) + (1,) * (x.ndim - 1))
    if np.all(w == 0):
        return x[i0]
    return x[i0] * (1 - w) + x[i1] * w


def scale_imu(imu, acc_lp, f):
    """
    再生速度 f に合わせて IMU (正規化前, [T, 5, F], Gyro 0:3, Acc 3:6) を変える (コピーを返す)。
    acc_lp: 同じフレームの加速度の移動平均 [T, 5, 3] (重力成分)
    """
    out = imu.astype(np.float64, copy=True)
    if f == 1.0:
        return out
    out[..., 0:3] *= f
    out[..., 3:6] = acc_lp + (out[..., 3:6] - acc_lp) * f * f
    return out
