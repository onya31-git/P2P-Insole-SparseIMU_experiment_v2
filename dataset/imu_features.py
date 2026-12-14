"""
IMU の特徴量エンジニアリング (config.yaml の imu_features)。

生のジャイロ・加速度 (センサー座標系) に、次のチャネルを加える。地磁気 (Mag) は使わない。

  gravity    : センサー座標系での重力の向き (単位ベクトル, 上向き = 静止時の加速度の向き)。
               ジャイロで向きを追い、加速度の向きでゆっくり補正する相補フィルタ (時定数 tau_sec)。
               加速度の大きさが重力から acc_gate (比) 以上離れているフレームは補正に使わない。
               傾き (2 自由度) は観測できるのでドリフトしない。因果的 (過去の値だけを使う)。
  linear_acc : 加速度から重力を引いたもの (acc - |g| * gravity)。|g| は収録・センサーごとの |acc| の中央値。
  mirror_right : 右の手首 (AR)・右足 (FR) の IMU の値を、左のセンサーで測った鏡像の動きの値に変換する。
               左右で同じエンコーダーを共有しているため、左右で符号の向きをそろえる。
               加速度などの極性ベクトルは a' = T a、角速度 (軸性ベクトル) は w' = -T w
               (T は det = -1 の変換。outputs/exp_feat/analyze_mirror.py で取り付けから推定した)。

並び: imu_data [T, 5, F] の F = Gyro 3 + Acc 3 (+ gravity 3) (+ linear_acc 3)。
取り付け向きの拡張 (imu_augment) は 3 チャネルずつ同じ回転をかける (どれもセンサー座標系のベクトル)。
"""
import numpy as np

IMU_ORDER = ('AL', 'AR', 'FL', 'FR', 'BC')

DEFAULTS = {
    'gravity': False,
    'linear_acc': False,
    'tau_sec': 1.0,          # 相補フィルタの時定数 [s] (加速度の向きへ寄せる速さ)
    'acc_gate': 0.3,         # |acc| / |g| が 1 ± acc_gate の外のフレームは補正に使わない (徐々に弱める)
    'mirror_right': False,
    # 右 → 左の鏡像の変換 T (極性ベクトル用)。センサーの取り付けの設計で決まる
    'mirror_wrist': [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
    'mirror_foot': [[-1, 0, 0], [0, 1, 0], [0, 0, 1]],
}


def merge_config(cfg):
    out = dict(DEFAULTS, **(cfg or {}))
    for k in ('gravity', 'linear_acc', 'mirror_right'):
        out[k] = bool(out[k])
    out['tau_sec'] = float(out['tau_sec'])
    out['acc_gate'] = float(out['acc_gate'])
    for k in ('mirror_wrist', 'mirror_foot'):
        T = np.asarray(out[k], dtype=np.float64)
        if T.shape != (3, 3) or not np.allclose(T @ T.T, np.eye(3), atol=1e-6) or np.linalg.det(T) > 0:
            raise ValueError(f"imu_features.{k} は det = -1 の直交行列 (鏡像) にしてください: {out[k]}")
        out[k] = T.tolist()
    return out


def enabled(cfg):
    return cfg['gravity'] or cfg['linear_acc'] or cfg['mirror_right']


def num_features(cfg):
    """モデルの IMU 入力のチャネル数。"""
    return 6 + 3 * cfg['gravity'] + 3 * cfg['linear_acc']


def config_flags(cfg):
    """学習時とテスト時の設定の照合に使う文字列。"""
    if not enabled(cfg):
        return 'disabled'
    parts = []
    if cfg['gravity'] or cfg['linear_acc']:
        parts.append(f"gravity={cfg['gravity']},linear_acc={cfg['linear_acc']},"
                     f"tau={cfg['tau_sec']:g},gate={cfg['acc_gate']:g}")
    if cfg['mirror_right']:
        parts.append(f"mirror wrist={cfg['mirror_wrist']} foot={cfg['mirror_foot']}")
    return ';'.join(parts)


def mirror_right(imu, cfg):
    """imu [T, 5, 6] (Gyro, Acc) の右の手首・足をその場で鏡像に変換する。"""
    for part, key in (('AR', 'mirror_wrist'), ('FR', 'mirror_foot')):
        i = IMU_ORDER.index(part)
        T = np.asarray(cfg[key])
        imu[:, i, 0:3] = -imu[:, i, 0:3] @ T.T
        imu[:, i, 3:6] = imu[:, i, 3:6] @ T.T
    return imu


def track_gravity(gyro_deg, acc, fps, tau_sec, acc_gate, g_mag=None):
    """
    相補フィルタでセンサー座標系の重力の向きを求める (因果的)。

    gyro_deg : [T, S, 3] 角速度 [deg/s], acc : [T, S, 3] 加速度 (任意の単位)
    g_mag    : [S] 重力の大きさ (None なら |acc| の中央値)
    戻り値   : gravity [T, S, 3] (単位ベクトル), g_mag [S]
    """
    T, S, _ = acc.shape
    dt = 1.0 / fps
    w = np.radians(np.asarray(gyro_deg, dtype=np.float64))
    acc = np.asarray(acc, dtype=np.float64)
    an = np.linalg.norm(acc, axis=-1)                                   # [T, S]
    if g_mag is None:
        g_mag = np.median(an, axis=0)
    g_mag = np.asarray(g_mag, dtype=np.float64)
    a_dir = acc / np.maximum(an, 1e-9)[..., None]
    dev = np.abs(an / g_mag - 1.0)
    k = np.clip(1.0 - dev / acc_gate, 0.0, 1.0) * min(1.0, dt / tau_sec)  # [T, S] 補正の強さ
    n0 = max(1, min(T, int(0.5 * fps)))
    g = a_dir[:n0].mean(axis=0)
    g /= np.linalg.norm(g, axis=-1, keepdims=True)
    out = np.empty_like(acc)
    for t in range(T):
        # 世界に固定されたベクトルはセンサー座標系では dg/dt = -ω × g で動く
        wt = w[t]
        g = g - dt * np.cross(wt, g)
        g = g + k[t, :, None] * (a_dir[t] - g)
        g /= np.linalg.norm(g, axis=-1, keepdims=True)
        out[t] = g
    return out, g_mag


def add_features(imu, cfg, fps):
    """
    imu [T, 5, 6] (Gyro, Acc; キャリブレーション後) → [T, 5, num_features(cfg)]。
    mirror_right はここでは行わない (mirror_right() を先に呼ぶ)。
    """
    if not (cfg['gravity'] or cfg['linear_acc']):
        return imu
    grav, g_mag = track_gravity(imu[..., 0:3], imu[..., 3:6], fps, cfg['tau_sec'], cfg['acc_gate'])
    chans = [imu]
    if cfg['gravity']:
        chans.append(grav)
    if cfg['linear_acc']:
        chans.append(imu[..., 3:6] - g_mag[None, :, None] * grav)
    return np.concatenate(chans, axis=-1)
