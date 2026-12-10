"""
身長・体重・ウエストから SMPL の体型 β を推定する (scripts/fit_betas.py から使う)。

SMPL のレストポーズ (T ポーズ) のメッシュで次の値を測り、実測値に合うよう β を最適化する
(SHAPY [Choutas+ CVPR 2022] の virtual measurements と同じ考え方):
    身長     : 頂点の y の最大 (頭頂) − 最小 (かかと) [cm]
    体重     : 閉じたメッシュの体積 × 密度 (既定 985 kg/m^3) [kg]
    ウエスト : 水平面で胴体を切った断面の凸包の周長 [cm] (巻尺は凹みをまたぐため凸包)
               高さ (level) は navel = へその高さ (日本の特定健診の腹囲と同じ。頂点 3501) /
               min = 骨盤〜胸 (spine3) の間で最も細い高さ (ISO 8559 の natural waist)

最適化の目的関数 (β ~ N(0, I) を事前分布とした MAP 推定):
    Σ_i ((測った値_i − 実測値_i) / σ_i)^2 + ||β||^2
測定は 3 つ、β は 10 次元なので、実測値で決まらない成分は事前分布 (平均体型) に寄る。
"""
import numpy as np
import torch

from utils.smpl import SMPL, NUM_BETAS

NAVEL_VERTEX = 3501                 # へそ (SMPL の頂点番号。男女とも同じトポロジー)
TORSO_JOINTS = (0, 1, 2, 3, 6, 9)   # ウエストの断面に使う頂点 (スキニングの重みが最大の関節がこれ)
PELVIS, SPINE3 = 0, 9
DEFAULT_DENSITY = 985.0             # 人体の平均密度 [kg/m^3] (SHAPY と同じ)

MEASUREMENTS = ('height_cm', 'weight_kg', 'waist_cm')


class BodyMeasurer:
    """SMPL (1 つの性別) のレストポーズのメッシュで身長・体重・ウエストを測る (β について微分可能)。"""

    def __init__(self, smpl: SMPL, density=DEFAULT_DENSITY, waist_level='navel'):
        if waist_level not in ('navel', 'min'):
            raise ValueError(f'waist_level は navel / min のいずれかです: {waist_level}')
        self.smpl = smpl
        # 最適化は float64 で行う (float32 だと収束値が実行ごとに 1e-3 程度ぶれる)
        self.v_template = smpl.v_template.double()
        self.shapedirs = smpl.shapedirs.double()
        self.J_regressor = smpl.J_regressor.double()
        self.density = float(density)
        self.waist_level = waist_level
        faces = smpl.faces.long()
        self.faces = faces
        # 胴体の辺 (両端の頂点が胴体の関節に属する)。腕・脚の断面を拾わないようにする
        dom = smpl.weights.argmax(1)
        torso = torch.zeros_like(dom, dtype=torch.bool)
        for j in TORSO_JOINTS:
            torso |= dom == j
        e = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        e = torch.unique(torch.sort(e, 1).values, dim=0)
        self.torso_edges = e[torso[e[:, 0]] & torso[e[:, 1]]]

    # ------------------------------------------------------------------
    def height(self, v):
        """v [6890, 3] (m) -> 身長 [m]"""
        return v[:, 1].max() - v[:, 1].min()

    def volume(self, v):
        """閉じたメッシュの体積 [m^3] (符号付き四面体の和)"""
        t = v[self.faces]
        return (t[:, 0] * torch.cross(t[:, 1], t[:, 2], dim=1)).sum() / 6.0

    def circumference_at(self, v, y):
        """高さ y [m] の水平面で胴体を切った断面の凸包の周長 [m]"""
        a, b = v[self.torso_edges[:, 0]], v[self.torso_edges[:, 1]]
        cross = (a[:, 1] - y) * (b[:, 1] - y) < 0
        a, b = a[cross], b[cross]
        if a.shape[0] < 3:
            raise ValueError(f'高さ {float(y):.3f} m で胴体の断面が得られません')
        w = ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
        p = (a + w * (b - a))[:, [0, 2]]                         # 交点の (x, z)
        hull = _convex_hull(p.detach().cpu().numpy())
        q = p[torch.as_tensor(hull, device=p.device)]
        return (q - q.roll(1, 0)).norm(dim=1).sum()

    def waist(self, v, J):
        """ウエスト [m] と、測った高さ y [m]"""
        if self.waist_level == 'navel':
            y = v[NAVEL_VERTEX, 1]
            return self.circumference_at(v, y), y
        # min: 骨盤〜spine3 の間を 5 mm 間隔で探し、最も細い高さで測る (高さの選択は微分しない)
        lo, hi = float(J[PELVIS, 1].detach()), float(J[SPINE3, 1].detach())
        ys = np.arange(lo + 0.01, hi, 0.005)
        with torch.no_grad():
            c = [float(self.circumference_at(v, float(y))) for y in ys]
        y = float(ys[int(np.argmin(c))])
        return self.circumference_at(v, y), torch.tensor(y)

    def measure(self, betas):
        """betas [10] -> {height_cm, weight_kg, waist_cm} (torch のスカラー) と waist_y [m]"""
        v = self.v_template + torch.einsum('vck,k->vc', self.shapedirs, betas.reshape(NUM_BETAS).double())
        J = self.J_regressor @ v
        waist, wy = self.waist(v, J)
        return {
            'height_cm': self.height(v) * 100.0,
            'weight_kg': self.volume(v) * self.density,
            'waist_cm': waist * 100.0,
        }, float(torch.as_tensor(wy).detach())


def fit_betas(measurer: BodyMeasurer, targets, sigma, prior_weight=1.0, iters=200):
    """
    targets : {height_cm, weight_kg, waist_cm} の実測値 (None の項目は使わない)
    sigma   : 同じキーの許容誤差 (目的関数での単位。小さいほど実測値に強く合わせる)
    戻り値  : β [10] (numpy), 推定した β での測定値 {key: float}
    """
    dev = measurer.v_template.device
    keys = [k for k in MEASUREMENTS if targets.get(k) is not None]
    if not keys:
        raise ValueError('身長・体重・ウエストのいずれも指定されていません')
    betas = torch.zeros(NUM_BETAS, device=dev, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([betas], lr=1.0, max_iter=iters, tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        m, _ = measurer.measure(betas)
        loss = sum(((m[k] - float(targets[k])) / float(sigma[k])) ** 2 for k in keys)
        loss = loss + prior_weight * (betas ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        m, wy = measurer.measure(betas)
    out = {k: float(v) for k, v in m.items()}
    out['waist_y_m'] = wy
    return betas.detach().cpu().numpy(), out


def _convex_hull(pts):
    """2 次元の凸包 (Andrew の monotone chain)。pts [N, 2] -> 凸包の頂点の番号 (反時計回り)"""
    order = np.lexsort((pts[:, 1], pts[:, 0]))

    def half(idx):
        h = []
        for i in idx:
            while len(h) >= 2:
                o, a = pts[h[-2]], pts[h[-1]]
                if (a[0] - o[0]) * (pts[i][1] - o[1]) - (a[1] - o[1]) * (pts[i][0] - o[0]) <= 0:
                    h.pop()
                else:
                    break
            h.append(i)
        return h

    lower, upper = half(order), half(order[::-1])
    return np.array(lower[:-1] + upper[:-1], dtype=np.int64)
