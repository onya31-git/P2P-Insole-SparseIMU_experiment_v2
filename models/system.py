"""
モデル全体 (KinematicFusionSystem)。

入力  : 左右インソール圧力 + 5 部位の IMU (+ 体型パラメータ)
出力  : (dataset.target = 'skeleton') 18 関節の位置 / 回転 / 接地 (logits), body_latent
        (dataset.target = 'smpl')     SMPL の並進 / 24 関節の局所回転 (6D) / 接地 (logits), body_latent

    PressureEncoder ─┐
                     ├─ FootFusion ─ LowerBodyNet ─┐
    IMUEncoder ──────┤                             ├─ KinematicFusion ─ PoseDecoder
                     └──────────── UpperBodyNet ───┘

※ 属性名 (pressure_encoder など) は学習済み重み (state_dict) のキーになるため変更しないこと。
"""
import torch.nn as nn

from dataset import pressure_clean as pclean
from dataset import imu_features as imufeat
from dataset import pressure_features as pfeat

from models.pressure_encoder import PressureEncoder
from models.imu_encoder import IMUEncoder
from models.foot_fusion import FootFusion
from models.lower_body_net import LowerBodyNet
from models.upper_body_net import UpperBodyNet
from models.kinematic_fusion import KinematicFusion
from models.pose_decoder import PoseDecoder, SMPLPoseDecoder


class KinematicFusionSystem(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        # config の model セクションが無ければ各クラスのデフォルト値を使う
        mdl = (config or {}).get('model', {})

        # 圧力の入力のチャネル数は pressure_clean の設定で決まる (1: 圧力 / 2: 圧力 + 補間した mask)
        pe_cfg = dict(mdl.get('pressure_encoder', {}))
        pe_cfg['in_channels'] = pclean.input_channels(pclean.merge_config((config or {}).get('pressure_clean')))
        # 圧力の物理特徴量 (pressure_features) の片足あたりのチャネル数 (無効なら 0)
        self.press_feat_dim = pfeat.num_per_foot(pfeat.merge_config((config or {}).get('pressure_features')))
        pe_cfg['extra_dim'] = self.press_feat_dim
        self.pressure_encoder = PressureEncoder(**pe_cfg)
        # IMU の入力のチャネル数は imu_features の設定で決まる (6: Gyro + Acc / 9, 12: 重力の向き・線形加速度)
        ie_cfg = dict(mdl.get('imu_encoder', {}))
        ie_cfg['in_features'] = imufeat.num_features(imufeat.merge_config((config or {}).get('imu_features')))
        self.imu_encoder = IMUEncoder(**ie_cfg)
        self.foot_fusion = FootFusion(**mdl.get('foot_fusion', {}))
        self.lower_body_net = LowerBodyNet(**mdl.get('lower_body_net', {}))
        # 後段の入力次元は前段の出力次元から決める (config の値は使わない。大きさを変えても食い違わないように)
        ub_cfg = dict(mdl.get('upper_body_net', {}))
        ub_cfg['lower_latent_dim'] = self.lower_body_net.out_dim
        self.upper_body_net = UpperBodyNet(**ub_cfg)
        kf_cfg = dict(mdl.get('kinematic_fusion', {}))
        kf_cfg['upper_dim'] = self.upper_body_net.out_dim
        kf_cfg['lower_dim'] = self.lower_body_net.out_dim
        self.kinematic_fusion = KinematicFusion(**kf_cfg)
        # 正解の形式に合わせてデコーダーを切り替える (属性名はどちらも pose_decoder)
        self.target = ((config or {}).get('dataset') or {}).get('target', 'skeleton')
        dec_key = 'smpl_pose_decoder' if self.target == 'smpl' else 'pose_decoder'
        dec_cfg = dict(mdl.get(dec_key, {}))
        dec_cfg['in_features'] = self.kinematic_fusion.out_dim
        if self.target == 'smpl':
            self.pose_decoder = SMPLPoseDecoder(**dec_cfg)
        else:
            self.pose_decoder = PoseDecoder(**dec_cfg)

    def forward(self, left_pressure, right_pressure, imu_data, body_params, press_feat=None):
        # 1. Encoders
        #   press_feat [B, T, 28]: 圧力の物理特徴量 (pressure_features が有効なときだけ必要)
        extra = (None, None)
        if self.press_feat_dim:
            if press_feat is None:
                raise ValueError("このモデルは圧力の特徴量 (pressure_features) を使うため press_feat が必要です")
            extra = pfeat.split(press_feat)
        lp_feat, rp_feat = self.pressure_encoder(left_pressure, right_pressure, *extra)
        lw_feat, rw_feat, la_feat, ra_feat, pelvis_feat = self.imu_encoder(imu_data)

        # 2. Foot Fusion
        lf_feat, rf_feat = self.foot_fusion(lp_feat, rp_feat, la_feat, ra_feat)

        # 3. Lower Body
        lower_latent = self.lower_body_net(lf_feat, rf_feat, pelvis_feat, body_params)

        # 4. Upper Body
        upper_latent = self.upper_body_net(lw_feat, rw_feat, pelvis_feat, lower_latent, body_params)

        # 5. Kinematic Fusion
        body_latent = self.kinematic_fusion(upper_latent, lower_latent)

        # 6. Pose Decoder
        #   skeleton: (関節位置, 回転, 接地) / smpl: (並進, 局所回転 6D, 接地)
        pos, rot, contact = self.pose_decoder(body_latent)

        return pos, rot, contact, body_latent
