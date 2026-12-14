"""
センサーと mocap の時刻同期の細かい補正 (config.yaml の sync.refine)。

従来の同期 (dataset.sync_curves) は「ジャイロのノルム」と「関節の速さ」の相互相関なので、
歩行などの周期的な動作では山が鈍く、収録によっては 100〜250 ms ずれていた
(outputs/exp_feat/sync_residual.txt, sync_windows.txt。ずれは収録の中では一定で、時計のドリフトではない)。

ここでは SMPL の正解のグローバル回転から、センサーを付けた部位の角速度 ω_seg (部位の座標系) を求め、
ジャイロ ω_s (センサーの座標系) を lag だけずらして ω_seg ≈ M ω_s (M: 取り付け回転) を
Wahba 問題として当てはめたときの R^2 を lag の関数として求める。3 軸の向きまで使うので山が鋭い。

  - 窓 (window_sec) ごとに M を当てはめる (バンドのずれなどで取り付けが変わっても影響が小さい)
  - R^2 の最大値が min_r2 以上の窓 (部位が十分に動いている窓) だけを使い、それらの R^2 の平均が
    最大になる lag を採用する。そのような窓が min_windows 未満なら検証できない (unverified)
  - 背中 (BC) は SMPL の脊椎・骨盤のどの部位とも角速度が合わない (R^2 < 0) ため使わない

同期のまとまり (sync.groups) ごとに、まとまりのセンサーの R^2 を平均して 1 つの lag を求める。
"""
import numpy as np
import torch

from utils.rotation import rot6d_to_matrix
from utils.smpl import PARENTS

# センサーを付けた部位を動かす SMPL の関節 (腕のセンサーは前腕 = 肘の関節, インソールは足 = 足首の関節)
SEGMENT_JOINT = {'AL': 18, 'AR': 19, 'FL': 7, 'FR': 8}

DEFAULTS = {
    'enabled': False,
    'max_lag_sec': 1.0,       # 従来の同期の結果からの探索範囲 ±秒
    'window_sec': 30.0,       # 取り付け回転を当てはめる窓の長さ
    'min_r2': 0.3,            # この R^2 に届く窓 (部位が十分に動いている窓) だけを使う
    'min_windows': 2,         # 使える窓がこれ未満なら検証できない
    'subject_fallback_sec': 0.1,  # 検証できない収録の時計の補正が、同じ被験者の検証できた収録の
                                  # 中央値からこれ以上離れていたら中央値に置き換える (0 で無効)
}


def merge_config(cfg):
    out = dict(DEFAULTS, **(cfg or {}))
    out['enabled'] = bool(out['enabled'])
    for k in ('max_lag_sec', 'window_sec', 'min_r2', 'subject_fallback_sec'):
        out[k] = float(out[k])
    out['min_windows'] = int(out['min_windows'])
    return out


def global_rotations(pose6d, joints):
    """pose6d [T, 24, 6] (局所回転) → {joint: グローバル回転 [T, 3, 3]} (joints とその祖先だけ計算)。"""
    R = rot6d_to_matrix(torch.as_tensor(np.asarray(pose6d), dtype=torch.float64)).numpy()
    need = set()
    for j in joints:
        while j >= 0:
            need.add(j)
            j = PARENTS[j]
    G = {}
    for j in sorted(need):
        G[j] = R[:, j] if PARENTS[j] < 0 else G[PARENTS[j]] @ R[:, j]
    return {j: G[j] for j in joints}


def segment_angvel(G, fps):
    """G [T, 3, 3] (グローバル回転) → 部位の座標系での角速度 [T, 3] (rad/s, 中心差分)。"""
    rel = np.einsum('tji,tjk->tik', G[:-2], G[2:])                    # G_{t-1}^T G_{t+1}
    # 回転行列 → 回転ベクトル (角度は小さいので反対称成分から求める)
    v = np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]], -1) / 2
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    c = (np.trace(rel, axis1=1, axis2=2) - 1) / 2
    ang = np.arctan2(s, c[:, None])
    w = v / np.maximum(s, 1e-12) * ang * fps / 2
    return np.concatenate([w[:1], w, w[-1:]])


def _r2_curve(a, b_ext, K):
    """a [W, 3], b_ext [W + 2K, 3] → lag -K..K の R^2 (b_ext[K + L : K + L + W] を a に対応させる)。"""
    W = len(a)
    saa = (a ** 2).sum()
    out = np.empty(2 * K + 1)
    for i, L in enumerate(range(-K, K + 1)):
        bb = b_ext[K + L:K + L + W]
        U, sv, Vt = np.linalg.svd(a.T @ bb)
        tr = sv[0] + sv[1] + np.sign(np.linalg.det(U @ Vt)) * sv[2]
        out[i] = 1 - (saa + (bb ** 2).sum() - 2 * tr) / saa
    return out


def refine_group(skel_t, seg_w, sens_t, gyro_deg, offset, usable, cfg, fps):
    """
    1 つの同期のまとまりの lag を求める。

    skel_t   : [T] スケルトン時刻 (fps で等間隔)
    seg_w    : {part: [T, 3]} 部位の角速度 [rad/s] (まとまりのうち SMPL の部位があるセンサー)
    sens_t   : {part: [N]} センサー時刻 [s], gyro_deg : {part: [N, 3]} [deg/s]
    offset   : 従来の同期によるこのまとまりのオフセット (センサー時刻 = スケルトン時刻 + offset)
    usable   : [T] bool 使ってよいフレーム (exclude_segments の区間を除く)
    戻り値   : dict(status, lag_sec, n_windows, spread_sec, r2)
               status: 'refined' / 'unverified' / 'no_segment'
               lag_sec > 0 はセンサーが遅れている (オフセットに足す)
    """
    if not seg_w:
        return {'status': 'no_segment', 'lag_sec': 0.0, 'n_windows': 0}
    K = int(round(cfg['max_lag_sec'] * fps))
    W = int(round(cfg['window_sec'] * fps))
    T = len(skel_t)
    t_ext = skel_t[0] + offset + (np.arange(-K, T + K)) / fps
    b_ext, inside = {}, np.ones(T + 2 * K, dtype=bool)
    for p in seg_w:
        g = np.radians(np.asarray(gyro_deg[p], dtype=np.float64))
        b_ext[p] = np.stack([np.interp(t_ext, sens_t[p], g[:, c]) for c in range(3)], -1)
        inside &= (t_ext >= sens_t[p][0]) & (t_ext <= sens_t[p][-1])
    curves, best = [], []
    for i0 in range(0, T - W + 1, W):
        if not usable[i0:i0 + W].all() or not inside[i0:i0 + W + 2 * K].all():
            continue
        r = np.mean([_r2_curve(seg_w[p][i0:i0 + W], b_ext[p][i0:i0 + W + 2 * K], K) for p in seg_w], axis=0)
        if r.max() >= cfg['min_r2']:
            curves.append(r)
            best.append(int(np.argmax(r)) - K)
    if len(curves) < cfg['min_windows']:
        return {'status': 'unverified', 'lag_sec': 0.0, 'n_windows': len(curves)}
    r = np.mean(curves, axis=0)
    k = int(np.argmax(r))
    return {'status': 'refined', 'lag_sec': (k - K) / fps, 'n_windows': len(curves),
            'spread_sec': float(np.std(best)) / fps, 'r2': float(r[k]),
            'r2_before': float(r[K])}
