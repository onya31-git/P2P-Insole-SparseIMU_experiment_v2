import torch
import torch.nn as nn

FUSION_MODES = ('attn', 'concat')


class FootFusion(nn.Module):
    """
    足の圧力の特徴と足首の IMU の特徴を融合する (左右で重みを共有)。

    mode:
        attn   : 圧力を query, 足首の IMU を key / value とするクロスアテンション (従来の方式)。
                 位置エンコーディングもマスクも無いため、圧力の各フレームが窓 (seq_len フレーム) 全体の IMU を
                 時刻を区別せずに参照する (同じ時刻の IMU を選ぶ手がかりは前段の GRU の出力に残る位置情報だけ)
        concat : 同じ時刻の圧力と足首の IMU の特徴を結合して MLP に通す。時間方向の文脈は前段の GRU と
                 後段の LowerBodyNet (Transformer) が受け持つ
    どちらも出力は fusion_mlp([圧力, IMU 側の特徴]) で、attn のときの IMU 側はアテンションの出力。
    ※ mode によって state_dict が変わる (concat は cross_attn を持たない)。学習時と同じ設定で読むこと
    """
    def __init__(self, embed_dim=128, num_heads=4, mode='attn'):
        super(FootFusion, self).__init__()
        if mode not in FUSION_MODES:
            raise ValueError(f"model.foot_fusion.mode は {FUSION_MODES} のどれかです: {mode}")
        self.mode = mode
        if mode == 'attn':
            self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

        # Feature fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, left_pressure_feat, right_pressure_feat, left_ankle_feat, right_ankle_feat):
        """
        Inputs: [B, T, D] where D is embed_dim
        Outputs:
        left_foot_feat: [B, T, D]
        right_foot_feat: [B, T, D]
        """
        # 左右は同じ重みなので、バッチ方向にまとめて 1 回で通す
        B = left_pressure_feat.shape[0]
        press = torch.cat([left_pressure_feat, right_pressure_feat], dim=0)    # [2B, T, D]
        ankle = torch.cat([left_ankle_feat, right_ankle_feat], dim=0)
        if self.mode == 'attn':
            ankle, _ = self.cross_attn(query=press, key=ankle, value=ankle, need_weights=False)
        fused = self.fusion_mlp(torch.cat([press, ankle], dim=-1))             # [2B, T, D]
        return fused[:B], fused[B:]


if __name__ == '__main__':
    B, T, D = 2, 10, 128
    for mode in FUSION_MODES:
        model = FootFusion(embed_dim=D, mode=mode)
        lp, rp, la, ra = (torch.randn(B, T, D) for _ in range(4))
        lf, rf = model(lp, rp, la, ra)
        print(f"FootFusion ({mode}) outputs (Left Foot shape):", lf.shape)
