"""
モデルを学習する。

使い方:
    uv run train.py [--config config.yaml] [--ids D2S1A1 D2S1A2 ...]

学習に使う収録は ID で指定できる (ワイルドカード可, 例 --ids "D2S1A*")。
優先順位: --ids > config.yaml の dataset.train_ids > data/sensor/train/ にある収録すべて

config.yaml の dataset.target で正解の形式を切り替える:
    skeleton : mocap の 18 関節の位置・回転を直接推定 (PoseLoss)
    smpl     : SMPL のパラメータ (並進 + 局所回転) を推定し、SMPL の順運動学で関節位置を求めて
               損失を計算する (SMPLPoseLoss)。正解は data/smpl/ (scripts/fit_smpl.py で作成)

出力:
    outputs/checkpoints/model.pth   学習済み重み (エポックごとに上書き保存。training.validation が有効なら
                                    検証の MPJPE が最も小さいエポックの重み)
    outputs/checkpoints/model_last.pth  最後のエポックの重み (training.validation が有効なとき)
    outputs/checkpoints/val_history.json エポックごとの検証の MPJPE (training.validation が有効なとき)
    outputs/checkpoints/epoch_XXX.pth   training.save_every エポックごとの重み (比較実験用。
                                    training.ema が有効なら EMA の重み epoch_XXX_ema.pth も)
    outputs/checkpoints/model_raw.pth   EMA を使わない重み (training.ema が有効なとき。model.pth は EMA の重み)
    outputs/checkpoints/stats.json  正規化統計量 (test.py で使用)
    outputs/checkpoints/data_ids.json 学習に使った収録 ID (test.py がテストとの重複を確認する)
    outputs/sync/train.json         学習データの時刻同期結果
"""
import copy
import json
import math
import random
import argparse

import numpy as np
import torch

from dataset import get_dataloader
from dataset.dataset import KINEMATIC_TREE
from losses.pose_loss import PoseLoss
from losses.cycle_loss import CycleLoss
from losses.smpl_loss import SMPLPoseLoss
from models import KinematicFusionSystem
from utils.paths import load_config, get_paths, resolve_ids, DEFAULT_CONFIG
from utils.smpl import SMPLBank


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        return super().default(obj)



def train(config_path=DEFAULT_CONFIG, ids=None):
    config = load_config(config_path)
    paths = get_paths(config, makedirs=True)

    ds_cfg = config.get('dataset', {})
    tr_cfg = config.get('training', {})
    cy_cfg = config.get('cycle_loss', {})

    seed = tr_cfg.get('seed')
    if seed is not None:
        # 比較実験用。GPU の演算 (cuDNN の GRU など) は完全には再現しない
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"[train] 乱数シード: {seed}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    target = ds_cfg.get('target', 'skeleton')
    print(f"[train] 正解の形式: {target}")
    model = KinematicFusionSystem(config=config).to(device)
    if target == 'smpl':
        pose_loss_fn = SMPLPoseLoss(SMPLBank(config, device), lambdas=config.get('smpl_losses'))
    else:
        pose_loss_fn = PoseLoss(lambdas=config.get('losses')).to(device)
    imu_cycle_ch = cy_cfg.get('imu_channels', 6)
    cycle_loss_fn = CycleLoss(
        pose_dim=model.kinematic_fusion.out_dim,  # body_latent の次元 (kinematic_fusion.hidden_dim)
        pressure_nodes=cy_cfg.get('pressure_nodes', 112),
        imu_channels=imu_cycle_ch,
    ).to(device)

    # CycleLoss のデコーダーも学習対象に含める
    params = list(model.parameters()) + list(cycle_loss_fn.parameters())
    lr, wd = tr_cfg.get('learning_rate', 1e-4), float(tr_cfg.get('weight_decay', 0.0) or 0.0)
    if wd > 0:
        # 重みの減衰 (AdamW, 勾配とは切り離して lr * wd の割合で毎ステップ縮める)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        print(f"[train] AdamW (weight_decay {wd})")
    else:
        optimizer = torch.optim.Adam(params, lr=lr)

    dataloader = get_dataloader(
        str(paths.data_dir),
        batch_size=tr_cfg.get('batch_size', 32),
        seq_len=ds_cfg.get('seq_len', 200),
        mode='train',
        num_workers=ds_cfg.get('num_workers', 0),
        sync_cfg=config.get('sync'),
        target=target,
        smpl_cfg=config.get('smpl'),
        calib_cfg=config.get('calibration'),
        contact_source=ds_cfg.get('contact_source', 'pressure'),
        canonical_heading=ds_cfg.get('canonical_heading', True),
        floor_normalize=ds_cfg.get('floor_normalize', True),
        pressure_clean_cfg=config.get('pressure_clean'),
        exclude_segments=ds_cfg.get('exclude_segments'),
        imu_augment_cfg=config.get('imu_augment'),
        imu_features_cfg=config.get('imu_features'),
        pressure_features_cfg=config.get('pressure_features'),
        holdout_cfg=tr_cfg.get('validation'),
        time_augment_cfg=config.get('time_augment'),
        ids=resolve_ids(config, 'train', ids),
    )
    val_loader = None
    if dataloader.dataset.holdout_on:
        val_loader = torch.utils.data.DataLoader(dataloader.dataset.split_val(),
                                                 batch_size=tr_cfg.get('batch_size', 32), shuffle=False)

    with open(paths.data_ids, 'w', encoding='utf-8') as f:
        json.dump({'train': dataloader.dataset.data_ids}, f, indent=2)
    print(f"[train] 学習に使った収録 ID を {paths.data_ids} に保存しました: {dataloader.dataset.data_ids}")
    with open(paths.sync_train, 'w', encoding='utf-8') as f:
        json.dump(dataloader.dataset.sync_info, f, indent=2, ensure_ascii=False)
    print(f"[train] 同期結果を {paths.sync_train} に保存しました")
    with open(paths.calib_train, 'w', encoding='utf-8') as f:
        json.dump(dataloader.dataset.calib_info, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"[train] キャリブレーション結果を {paths.calib_train} に保存しました")
    with open(paths.stats, 'w') as f:
        json.dump(dataloader.dataset.id_stats, f, cls=NumpyEncoder)
    print(f"[train] 統計量を {paths.stats} に保存しました (keys: {list(dataloader.dataset.id_stats.keys())})")

    cycle_w = tr_cfg.get('cycle_loss_weight', 0.1)
    num_epochs = tr_cfg.get('num_epochs', 50)
    scheduler = make_scheduler(optimizer, tr_cfg.get('lr_schedule'), num_epochs, len(dataloader))
    save_every = int(tr_cfg.get('save_every', 0) or 0)
    ckpt_dir = paths.weights.parent
    best, history = float('inf'), []
    ema = ModelEMA.from_config(model, tr_cfg.get('ema'))
    # テスト・リアルタイム処理で使う重み (EMA が有効なら EMA の重み)
    deployed = ema.model if ema is not None else model

    for epoch in range(num_epochs):
        model.train()
        cycle_loss_fn.train()
        for batch_idx, batch in enumerate(dataloader):
            lp = batch['left_pressure'].to(device)
            rp = batch['right_pressure'].to(device)
            imu = batch['imu_data'].to(device)
            bp = batch['body_params'].to(device)
            gt_pos = batch['gt_joint_pos'].to(device)
            gt_rot = batch['gt_joint_rot'].to(device)
            gt_contact = batch['gt_contact'].to(device)
            pos_mean = batch['pos_mean'].to(device)
            pos_std = batch['pos_std'].to(device)

            optimizer.zero_grad()
            pf = batch['press_feat'].to(device) if 'press_feat' in batch else None
            pred_pos, pred_rot, pred_contact, body_latent = model(lp, rp, imu, bp, pf)

            if target == 'smpl':
                # pred_pos = SMPL の並進, pred_rot = 局所回転 (6D)
                sb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                loss_pose, info, _ = pose_loss_fn(pred_pos, pred_rot, pred_contact, sb)
            else:
                loss_pose, info = pose_loss_fn(pred_pos, gt_pos, pred_rot, gt_rot, pred_contact,
                                               gt_contact, kinematic_tree=KINEMATIC_TREE,
                                               pos_mean=pos_mean, pos_std=pos_std)
            # 圧力の値のチャネルだけを再構成する (2 チャネル目は補間した mask)
            # IMU の取り付け向きの拡張をしたときは、回す前の IMU を循環損失の正解にする
            # imu_features で加えたチャネル (重力の向きなど) は再構成しない (先頭の Gyro, Acc だけ)
            imu_target = (batch['imu_clean'].to(device) if 'imu_clean' in batch else imu)[..., :imu_cycle_ch]
            loss_cycle, _ = cycle_loss_fn(body_latent, lp[..., :1], rp[..., :1], imu_target)
            loss = loss_pose + cycle_w * loss_cycle

            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if ema is not None:
                ema.update(model)

            if batch_idx % 10 == 0:
                extra = (f", MPJPE {info['mpjpe_mm']:.1f} mm, Rot {info['rot_deg']:.1f} deg"
                         if 'mpjpe_mm' in info else '')
                print(f"Epoch [{epoch+1}/{num_epochs}], Step [{batch_idx}], Loss: {loss.item():.4f}{extra}")
        if scheduler is not None:
            print(f"Epoch [{epoch+1}/{num_epochs}] 学習率 {optimizer.param_groups[0]['lr']:.2e}")

        if save_every and (epoch + 1) % save_every == 0:
            torch.save(model.state_dict(), ckpt_dir / f'epoch_{epoch + 1:03d}.pth')
            if ema is not None:
                torch.save(ema.model.state_dict(), ckpt_dir / f'epoch_{epoch + 1:03d}_ema.pth')
        if ema is not None:
            # EMA を使わない重み (比較用)
            torch.save(model.state_dict(), ckpt_dir / 'model_raw.pth')
        if val_loader is None:
            torch.save(deployed.state_dict(), paths.weights)
            print(f"Epoch [{epoch+1}/{num_epochs}] 終了: {'EMA の' if ema is not None else ''}"
                  f"重みを '{paths.weights}' に保存しました。")
            continue
        val = validate(deployed, val_loader, pose_loss_fn, target, device)
        history.append({'epoch': epoch + 1, **val})
        torch.save(deployed.state_dict(), ckpt_dir / 'model_last.pth')
        mark = ''
        if val['mpjpe_mm'] < best:
            best = val['mpjpe_mm']
            torch.save(deployed.state_dict(), paths.weights)
            mark = f" → 最良のため '{paths.weights}' に保存"
        print(f"Epoch [{epoch+1}/{num_epochs}] 終了: 検証 MPJPE {val['mpjpe_mm']:.2f} mm, "
              f"Rot {val['rot_deg']:.2f} deg{mark}")
        with open(ckpt_dir / 'val_history.json', 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=1)


class ModelEMA:
    """
    重みの指数移動平均 (EMA)。学習率一定の学習では最後のエポックの重みがステップごとの揺れを含むため、
    直近の重みを平均した重みを使う (training.ema)。更新は optimizer.step() のたび:
        ema ← d · ema + (1 − d) · 重み,  d = min(decay, (1 + n) / (10 + n))   (n: 更新の回数)
    学習の初期は d を小さくして、初期値 (ランダムな重み) が残らないようにする。
    """
    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = float(decay), 0

    @classmethod
    def from_config(cls, model, cfg):
        cfg = cfg or {}
        if not cfg.get('enabled', False):
            return None
        ema = cls(model, cfg.get('decay', 0.999))
        print(f"[train] 重みの EMA: decay {ema.decay} (model.pth は EMA の重み, model_raw.pth は EMA なし)")
        return ema

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        src = model.state_dict()
        for k, v in self.model.state_dict().items():
            if v.dtype.is_floating_point:
                v.lerp_(src[k], 1.0 - d)
            else:
                v.copy_(src[k])


def make_scheduler(optimizer, cfg, num_epochs, steps_per_epoch):
    """training.lr_schedule から学習率のスケジューラーを作る (ステップごとに更新)。type: none なら None。
    cosine: warmup_epochs の間は 0 から線形に上げ、その後 cosine で learning_rate × min_lr_ratio まで下げる。"""
    cfg = cfg or {}
    kind = str(cfg.get('type', 'none') or 'none').lower()
    if kind == 'none':
        return None
    if kind != 'cosine':
        raise ValueError(f"training.lr_schedule.type は none / cosine です: {kind}")
    total = max(1, num_epochs * steps_per_epoch)
    warm = int(round(float(cfg.get('warmup_epochs', 0) or 0) * steps_per_epoch))
    min_ratio = float(cfg.get('min_lr_ratio', 0.01))

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total - warm))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))

    print(f"[train] 学習率のスケジュール: cosine (warmup {warm} ステップ, 最後は × {min_ratio}, 全 {total} ステップ)")
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def validate(model, loader, pose_loss_fn, target, device):
    """検証用のブロックの MPJPE [mm] と回転誤差 [deg] (チャンク数で重み付けした平均)。"""
    if target != 'smpl':
        raise NotImplementedError("training.validation は target: smpl のときだけ使えます")
    model.eval()
    tot = {'mpjpe_mm': 0.0, 'rot_deg': 0.0}
    n = 0
    with torch.no_grad():
        for batch in loader:
            lp, rp = batch['left_pressure'].to(device), batch['right_pressure'].to(device)
            imu, bp = batch['imu_data'].to(device), batch['body_params'].to(device)
            pf = batch['press_feat'].to(device) if 'press_feat' in batch else None
            pred_pos, pred_rot, pred_contact, _ = model(lp, rp, imu, bp, pf)
            sb = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            _, info, _ = pose_loss_fn(pred_pos, pred_rot, pred_contact, sb)
            b = lp.shape[0]
            for k in tot:
                tot[k] += info[k] * b
            n += b
    return {k: v / max(n, 1) for k, v in tot.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--ids', nargs='+', default=None,
                        help='学習に使う収録 ID (ワイルドカード可)。config の dataset.train_ids より優先')
    args = parser.parse_args()
    train(args.config, args.ids)
