"""
IMU の取り付け向きのデータ拡張 (学習時のみ)。

バンドのずれ・付け直しで、センサーの部位に対する向きは収録ごとに数十度変わる
(D5S4 では T1 の左足が学習データと 15〜30° 違い、A3 の途中では 100° 近く回った)。
T ポーズの補正 (calibration.imu_align) は重力方向の 2 自由度しか直せないため、
重力 (縦の軸) まわりの回転は残る。これに強くするため、チャンクごと・センサーごとに
一定の回転 R をかけたデータで学習する。取り付けの回転なので、ジャイロと加速度の両方に
同じ R をかける (a' = R a, w' = R w)。

  twist_deg : 縦の軸 (統計量の平均の加速度の向き ≒ 立位での重力) まわりに ±twist_deg の一様乱数。
              バンドが脚や腕のまわりで回るずれ、imu_align で直せない成分に相当する。
  tilt_deg  : ランダムな軸のまわりに 0〜tilt_deg の一様乱数 (傾きも含む全方向の小さなずれ)。

回す順は tilt → twist (R = R_twist @ R_tilt)。統計量 (正規化) は拡張する前のデータで計算する。
"""
import numpy as np

PARTS = ('AL', 'AR', 'FL', 'FR', 'BC')   # imu_data の並び

DEFAULTS = {
    'enabled': False,
    'prob': 0.5,            # チャンク・センサーごとに回転をかける確率
    'twist_deg': 30.0,      # 縦の軸まわりの回転の最大 [deg]
    'tilt_deg': 10.0,       # ランダムな軸まわりの回転の最大 [deg]
    'parts': list(PARTS),   # 対象のセンサー
}


def merge_config(cfg):
    """config.yaml の imu_augment セクションに既定値を補う (None / 未指定なら無効)。"""
    out = dict(DEFAULTS, **(cfg or {}))
    out['parts'] = [str(p).upper() for p in out['parts']]
    bad = [p for p in out['parts'] if p not in PARTS]
    if bad:
        raise ValueError(f"imu_augment.parts は {PARTS} から選んでください: {bad}")
    for k in ('prob', 'twist_deg', 'tilt_deg'):
        out[k] = float(out[k])
    out['enabled'] = bool(out['enabled']) and out['prob'] > 0 and (out['twist_deg'] > 0 or out['tilt_deg'] > 0)
    return out


def axis_angle(axis, angle):
    """単位ベクトル axis まわりに angle [rad] 回す回転行列 (Rodrigues)。"""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def random_rotation(up, cfg, rng):
    """1 センサー分の回転行列。up は縦の軸 (センサー座標の重力の向き)。"""
    R = np.eye(3)
    if cfg['tilt_deg'] > 0:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R = axis_angle(axis, np.radians(rng.uniform(0, cfg['tilt_deg'])))
    if cfg['twist_deg'] > 0:
        R = axis_angle(up, np.radians(rng.uniform(-cfg['twist_deg'], cfg['twist_deg']))) @ R
    return R


def augment_imu(imu, acc_mean, cfg, rng):
    """
    imu: [T, 5, F] (正規化前, Gyro 0:3, Acc 3:6, 以降も 3 チャネルずつセンサー座標系のベクトル) をその場で回す。
    acc_mean: [5, 3] 統計量の平均の加速度 (縦の軸に使う)。
    """
    for i, p in enumerate(PARTS):
        if p not in cfg['parts'] or rng.random() >= cfg['prob']:
            continue
        up = np.asarray(acc_mean[i], dtype=np.float64)
        n = np.linalg.norm(up)
        up = up / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        R = random_rotation(up, cfg, rng)
        for c in range(0, imu.shape[-1], 3):
            imu[:, i, c:c + 3] = imu[:, i, c:c + 3] @ R.T
    return imu
