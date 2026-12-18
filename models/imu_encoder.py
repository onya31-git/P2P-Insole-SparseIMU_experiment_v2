import torch
import torch.nn as nn

class TemporalIMUEncoder(nn.Module):
    """
    Encodes temporal sequences for a single IMU.
    """
    def __init__(self, in_features, hidden_dim=128, num_layers=2):
        super(TemporalIMUEncoder, self).__init__()
        self.gru = nn.GRU(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)
        
    def forward(self, x):
        # x: [B, T, F]
        out, _ = self.gru(x)
        out = self.fc(out) # [B, T, hidden_dim]
        return out

class IMUEncoder(nn.Module):
    """
    Main IMU Encoder Module processing 5 IMUs:
    LeftWrist, RightWrist, LeftAnkle, RightAnkle, Pelvis.
    """
    def __init__(self, in_features=9, hidden_dim=128):
        # in_features: 3 (Mag) + 3 (Gyro) + 3 (Acc) = 9
        super(IMUEncoder, self).__init__()
        
        # Shared encoder for limbs
        self.limb_encoder = TemporalIMUEncoder(in_features, hidden_dim)
        
        # Specific encoder for pelvis
        self.pelvis_encoder = TemporalIMUEncoder(in_features, hidden_dim)
        
    def forward(self, imu_data):
        """
        imu_data: [B, T, 5, F]
        Assume order: 0:LeftWrist, 1:RightWrist, 2:LeftAnkle, 3:RightAnkle, 4:Pelvis
        """
        B, T, _, F = imu_data.shape
        # 手首・足首の 4 つは同じエンコーダーを共有するので、バッチ方向にまとめて 1 回で通す
        # (4 回に分けて呼ぶのと同じ計算。GRU の逐次処理の回数が減るため速い)
        limbs = imu_data[:, :, :4, :].permute(2, 0, 1, 3).reshape(4 * B, T, F)   # [4B, T, F]
        lw_feat, rw_feat, la_feat, ra_feat = self.limb_encoder(limbs).view(4, B, T, -1).unbind(0)

        # Encode pelvis
        pelvis_feat = self.pelvis_encoder(imu_data[:, :, 4, :])

        return lw_feat, rw_feat, la_feat, ra_feat, pelvis_feat

if __name__ == '__main__':
    B, T, F = 2, 10, 10
    model = IMUEncoder(in_features=F)
    imu_data = torch.randn(B, T, 5, F)
    lw, rw, la, ra, p = model(imu_data)
    print("IMUEncoder outputs (LeftWrist, Pelvis shape):", lw.shape, p.shape)
