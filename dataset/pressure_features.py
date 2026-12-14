"""
圧力の物理特徴量 (config.yaml の pressure_features)。

キャリブレーション後 (机置きデータのゼロ点を引き、T ポーズの左右の合計が 100 になるようにスケールした値。
calibration.pressure_scale: total) の圧力 [T, 112] を WEIGHT_UNIT で割って体重比 (両足で立つと左右の合計 ≒ 1)
にし、フレームごとの特徴量を作る (pressure_scale が total 以外のときは単位が体重比にならない)。グリッドは 8 行 x 14 列で、
14 セルの行が足の長さ方向 (dataset/pressure_clean.py)。左右のインソールのセルの並びは解剖学的に
そろっている (outputs/exp_feat/axes.txt: 左右の平均の圧力分布は反転なしで最も相関が高い) ので、
左右で同じ座標を使う。

片足ごと (13):
  F      荷重の合計 (体重比)
  cop_l  足圧中心の長さ方向の位置 (-1〜1)。荷重が小さいときは 0 に寄せる (Σ x p / (F + eps))
  cop_w  足圧中心の幅方向の位置 (-1〜1)。同上
  area   荷重のあるセルの割合
  region 長さ方向 4 区間 x 幅方向 2 区間の荷重 (体重比, 8)
  dF     荷重の変化率 [体重比 / s] (後ろ向きの差分。因果的)
両足 (2):
  F_sum  左右の合計
  F_ratio 左の割合 F_L / (F_L + F_R)
並び: [左 13, 右 13, 両足 2] = 28。モデルには左足に [左 13, 両足 2]、右足に [右 13, 両足 2] を渡す。
"""
import numpy as np

ROWS, COLS = 8, 14
WEIGHT_UNIT = 100.0     # calibration の pressure_scale: total で T ポーズの左右の合計をこの値にしている
PER_FOOT = 13
BILATERAL = 2
NUM_FEATURES = 2 * PER_FOOT + BILATERAL

DEFAULTS = {
    'enabled': False,
    'cop_eps': 0.02,        # 足圧中心の分母に足す値 (体重比)。荷重が小さいと足圧中心を 0 に寄せる
    'area_thresh': 0.25,    # 荷重があるとみなすセルの値 (T ポーズのセルの平均 1 / 224 に対する比)
}

# 区間の境界 (長さ方向 14 列を 4 つ, 幅方向 8 行を 2 つ)
_LEN_BINS = [(0, 4), (4, 7), (7, 11), (11, 14)]
_WID_BINS = [(0, 4), (4, 8)]


def merge_config(cfg):
    out = dict(DEFAULTS, **(cfg or {}))
    out['enabled'] = bool(out['enabled'])
    out['cop_eps'] = float(out['cop_eps'])
    out['area_thresh'] = float(out['area_thresh'])
    return out


def num_per_foot(cfg):
    """モデルの片足の入力に加えるチャネル数 (無効なら 0)。"""
    return PER_FOOT + BILATERAL if cfg['enabled'] else 0


def config_flags(cfg):
    if not cfg['enabled']:
        return 'disabled'
    return f"eps={cfg['cop_eps']:g},area={cfg['area_thresh']:g}"


def _foot(p, cfg, fps):
    T = len(p)
    g = np.clip(p, 0.0, None).reshape(T, ROWS, COLS) / WEIGHT_UNIT
    F = g.sum(axis=(1, 2))
    xl = np.linspace(-1, 1, COLS)[None, None, :]
    xw = np.linspace(-1, 1, ROWS)[None, :, None]
    den = F + cfg['cop_eps']
    cop_l = (g * xl).sum(axis=(1, 2)) / den
    cop_w = (g * xw).sum(axis=(1, 2)) / den
    area = (g > cfg['area_thresh'] / (2 * ROWS * COLS)).mean(axis=(1, 2))
    regions = [g[:, r0:r1, c0:c1].sum(axis=(1, 2)) for c0, c1 in _LEN_BINS for r0, r1 in _WID_BINS]
    dF = np.concatenate([[0.0], np.diff(F)]) * fps
    return np.stack([F, cop_l, cop_w, area, *regions, dF], axis=1)


def compute(lp, rp, cfg, fps):
    """lp, rp [T, 112] (キャリブレーション後) → [T, 28]。"""
    fl, fr = _foot(lp, cfg, fps), _foot(rp, cfg, fps)
    s = fl[:, 0] + fr[:, 0]
    ratio = fl[:, 0] / np.maximum(s, 1e-3)
    return np.concatenate([fl, fr, s[:, None], ratio[:, None]], axis=1)


def split(feat):
    """[..., 28] → 左足 [..., 15], 右足 [..., 15] (片足の 13 + 両足の 2)。torch / numpy の両方で使える。"""
    bi = feat[..., 2 * PER_FOOT:]
    left = feat[..., :PER_FOOT]
    right = feat[..., PER_FOOT:2 * PER_FOOT]
    if hasattr(feat, 'new_zeros'):
        import torch
        return torch.cat([left, bi], dim=-1), torch.cat([right, bi], dim=-1)
    return np.concatenate([left, bi], axis=-1), np.concatenate([right, bi], axis=-1)
