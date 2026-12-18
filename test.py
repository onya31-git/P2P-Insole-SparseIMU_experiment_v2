"""
学習済みモデルでテストデータを推論し、予測結果を書き出す。
入力の正規化・出力の逆正規化には学習時に保存した統計量 (stats.json) を使う。

使い方:
    uv run test.py [--config config.yaml] [--ids D2S1T1 ...]
    uv run evaluate.py      # 続けて評価指標を計算

テストに使う収録は ID で指定できる (ワイルドカード可)。
優先順位: --ids > config.yaml の dataset.test_ids > data/sensor/test/ にある収録すべて
学習に使った収録 (checkpoints/data_ids.json) と重なる場合は警告を出す。

入力:
    outputs/checkpoints/model.pth, outputs/checkpoints/stats.json
出力 (dataset.target = skeleton):
    outputs/results/predictions_pos.csv  関節位置 (予測 Pred_* / 正解 GT_*)
    outputs/results/predictions_rot.csv  関節回転 (予測 RotPred_* / 正解 RotGT_*)
    outputs/results/predictions_contact.csv  接地 (予測確率 Pred_L/R / 正解 GT_L/R)
    outputs/sync/test.json               テストデータの時刻同期結果
出力 (dataset.target = smpl):
    outputs/results/smpl_predictions.npz SMPL の予測と正解 (下記), 接地の CSV, 同期結果
        pred_poses / gt_poses   [N, 72]     局所回転 (軸角)  ※ AMASS と同じ形式
        pred_trans / gt_trans   [N, 3]      並進 [m] (水平 x, z はルート相対)
        pred_joints / gt_joints [N, 24, 3]  SMPL の関節位置 [m]
        pred_mocap / gt_fit_mocap [N, 24, 3] mocap の関節定義に合わせた位置 [m]
                                (SMPL 関節 + フィッティング時のオフセット。gt_fit_mocap は正解の SMPL から計算)
        gt_mocap_pos            [N, 18, 3]  mocap の関節位置 [mm] (元のスケルトン CSV)
        betas [N, 10], gender [N], subject [N], pred_contact / gt_contact [N, 2]
        recording [N], frame [N]   収録 ID と、収録の中のフレームの番号 (スライド窓推論と従来の分割の比較用)
    config の test.stride を指定すると、窓をずらしながら推論して重なりを平均する (スライド窓推論。test_smpl)
"""
import json
import argparse

import numpy as np
import torch

from dataset import get_dataloader
from models import KinematicFusionSystem
from utils.export_csv import export_predictions_to_csv, export_rotations_to_csv, export_contacts_to_csv
from utils.paths import load_config, get_paths, resolve_ids, DEFAULT_CONFIG
from utils.rotation import rot6d_to_matrix, matrix_to_axis_angle
from utils.smpl import SMPLBank, PARENTS


def test(config_path=DEFAULT_CONFIG, ids=None):
    config = load_config(config_path)
    paths = get_paths(config, makedirs=True)

    ds_cfg = config.get('dataset', {})
    te_cfg = config.get('test', {})
    target = ds_cfg.get('target', 'skeleton')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = KinematicFusionSystem(config=config).to(device)
    model.load_state_dict(torch.load(paths.weights, map_location=device))
    model.eval()

    with open(paths.stats, 'r') as f:
        id_stats = json.load(f)

    dataloader = get_dataloader(
        str(paths.data_dir),
        batch_size=te_cfg.get('batch_size', 1),
        seq_len=ds_cfg.get('seq_len', 200),
        mode='test',
        num_workers=ds_cfg.get('num_workers', 0),
        stats=id_stats,
        sync_cfg=config.get('sync'),
        target=target,
        smpl_cfg=config.get('smpl'),
        calib_cfg=config.get('calibration'),
        contact_source=ds_cfg.get('contact_source', 'pressure'),
        canonical_heading=ds_cfg.get('canonical_heading', True),
        floor_normalize=ds_cfg.get('floor_normalize', True),
        pressure_clean_cfg=config.get('pressure_clean'),
        exclude_segments=ds_cfg.get('exclude_segments'),
        imu_features_cfg=config.get('imu_features'),
        pressure_features_cfg=config.get('pressure_features'),
        ids=resolve_ids(config, 'test', ids),
    )
    check_overlap(paths, dataloader.dataset.data_ids)
    with open(paths.sync_test, 'w', encoding='utf-8') as f:
        json.dump(dataloader.dataset.sync_info, f, indent=2, ensure_ascii=False)
    print(f"[test] 同期結果を {paths.sync_test} に保存しました")
    with open(paths.calib_test, 'w', encoding='utf-8') as f:
        json.dump(dataloader.dataset.calib_info, f, indent=2, ensure_ascii=False, default=float)
    print(f"[test] キャリブレーション結果を {paths.calib_test} に保存しました")

    if target == 'smpl':
        return test_smpl(config, paths, model, dataloader, device)

    all_pred_pos, all_gt_pos, all_pred_rot, all_gt_rot = [], [], [], []
    all_pred_contact, all_gt_contact = [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            lp = batch['left_pressure'].to(device)
            rp = batch['right_pressure'].to(device)
            imu = batch['imu_data'].to(device)
            bp = batch['body_params'].to(device)
            gt_pos = batch['gt_joint_pos'].to(device)
            gt_rot = batch['gt_joint_rot'].to(device)

            pred_pos, pred_rot, pred_contact, _ = model(lp, rp, imu, bp, batch['press_feat'].to(device) if 'press_feat' in batch else None)
            all_pred_contact.append(torch.sigmoid(pred_contact).cpu().numpy())
            all_gt_contact.append(batch['gt_contact'].numpy())

            # データセットが実際に使った統計量で mm に戻す
            pos_mean = batch['pos_mean'].to(device).unsqueeze(1)   # [B, 1, J, 3]
            pos_std = batch['pos_std'].to(device).unsqueeze(1)
            pred_pos_denorm = pred_pos * pos_std + pos_mean
            gt_pos_denorm = gt_pos * pos_std + pos_mean

            all_pred_pos.append(pred_pos_denorm.cpu().numpy().tolist())
            all_gt_pos.append(gt_pos_denorm.cpu().numpy().tolist())
            all_pred_rot.append(pred_rot.cpu().numpy().tolist())
            all_gt_rot.append(gt_rot.cpu().numpy().tolist())

            if batch_idx % 10 == 0:
                print(f"Test Step [{batch_idx}] processed")

    print("============\nTest Complete. Processing finished.\n============")
    export_predictions_to_csv(all_pred_pos, all_gt_pos, paths.pred_pos)
    export_rotations_to_csv(all_pred_rot, all_gt_rot, paths.pred_rot)
    export_contacts_to_csv(all_pred_contact, all_gt_contact, paths.pred_contact)


def check_overlap(paths, test_ids):
    """学習に使った収録とテストの収録が重なっていれば警告する (重なると評価が甘くなる)。"""
    print(f"[test] テストに使う収録 ID: {test_ids}")
    if not paths.data_ids.exists():
        print(f"[test] 注意: {paths.data_ids} が無いため、学習データとの重複は確認できません")
        return
    with open(paths.data_ids, encoding='utf-8') as f:
        train_ids = json.load(f).get('train', [])
    overlap = sorted(set(train_ids) & set(test_ids))
    if overlap:
        print(f"[test] 警告: 学習にも使った収録がテストに含まれています: {overlap} "
              f"(学習に使った収録: {train_ids})")


BLENDS = ('center', 'hann')
BLEND_EPS = 1e-3   # 窓の重みの下限 (どの窓でも重みが小さい区間 = 収録の端でも予測が残るように)


def window_starts(a, b, W, stride):
    """
    区間 [a, b) から長さ W の窓の開始位置を返す。
    stride None: 従来の分割 (重ならない W フレームごと。区間の最後の W フレーム以下は使わない)。
    stride 指定: stride フレームごとにずらし、最後の窓を区間の終わりにそろえて最後のフレームまで推論する。
    """
    if stride is None:
        return list(range(a, b - W, W))
    if b - a < W:
        return []
    starts = list(range(a, b - W + 1, stride))
    if starts[-1] != b - W:
        starts.append(b - W)
    return starts


def window_weight(W, stride, blend):
    """
    窓の中の位置ごとの重み [W]。重なった窓の予測はこの重みで平均する。
    center: 窓の中央の stride フレームだけを使う (両側に文脈がある部分) / hann: 中央ほど大きい重み (なめらかにつなぐ)
    """
    if blend not in BLENDS:
        raise ValueError(f"test.blend は {BLENDS} のどれかです: {blend}")
    w = np.full(W, BLEND_EPS, dtype=np.float64)
    if stride is None or stride >= W:
        w[:] = 1.0
    elif blend == 'center':
        a = (W - stride) // 2
        w[a:a + stride] = 1.0
    else:
        w += np.sin(np.pi * (np.arange(W) + 0.5) / W) ** 2
    return w


def predict_sessions(model, dataset, device, stride=None, blend='center', batch_size=32, log=print):
    """
    収録ごとに長さ seq_len の窓をずらしながら推論し、重なった窓の予測を重み付き平均でつなぐ。
    戻り値: [(収録の番号, 推論したフレームの番号 [N], 並進 [N, 3], 局所回転 6D [N, 24, 6], 接地 logits [N, 2]), ...]
    回転は 6D 表現のまま平均する (順運動学の rot6d_to_matrix で正規直交化される)。
    """
    W = dataset.seq_len
    w = torch.as_tensor(window_weight(W, stride, blend), dtype=torch.float32, device=device)
    results, n_win = [], 0
    for si, s in enumerate(dataset.sessions):
        n = len(s['valid'])
        acc_t = torch.zeros(n, 3, device=device)
        acc_r = torch.zeros(n, 24, 6, device=device)
        acc_c = torch.zeros(n, 2, device=device)
        acc_w = torch.zeros(n, device=device)
        starts = [i for a, b in dataset.segments(si) for i in window_starts(a, b, W, stride)]
        for k in range(0, len(starts), batch_size):
            group = starts[k:k + batch_size]
            items = [dataset.window(si, i, i + W) for i in group]
            batch = {key: torch.stack([it[key] for it in items]).to(device)
                     for key in ('left_pressure', 'right_pressure', 'imu_data', 'body_params', 'press_feat')
                     if key in items[0]}
            with torch.no_grad():
                trans, pose6d, contact, _ = model(batch['left_pressure'], batch['right_pressure'],
                                                  batch['imu_data'], batch['body_params'],
                                                  batch.get('press_feat'))
            for b, i in enumerate(group):
                acc_t[i:i + W] += w[:, None] * trans[b]
                acc_r[i:i + W] += w[:, None, None] * pose6d[b]
                acc_c[i:i + W] += w[:, None] * contact[b]
                acc_w[i:i + W] += w
        n_win += len(starts)
        frames = torch.nonzero(acc_w > 0)[:, 0]
        if len(frames) == 0:
            continue
        ww = acc_w[frames]
        results.append((si, frames.cpu().numpy(), acc_t[frames] / ww[:, None],
                        acc_r[frames] / ww[:, None, None], acc_c[frames] / ww[:, None]))
    mode = '従来の分割 (重なり無し)' if stride is None else f'スライド窓 (stride {stride}, {blend})'
    log(f"[test] {mode}: 窓 {n_win} 個, {sum(len(r[1]) for r in results)} フレーム")
    return results


def test_smpl(config, paths, model, dataloader, device):
    """
    SMPL のパラメータを推定し、関節位置・mocap 相当の関節位置とあわせて npz に保存する。
    config の test.stride を指定すると、窓を stride フレームずつずらして推論し、重なりを test.blend の重みで
    平均する (スライド窓推論。窓の端の片側にしか文脈が無いフレームの誤差と、窓の境目の不連続を減らす)。
    null なら従来どおり重ならない seq_len フレームごとに推論する。
    """
    te_cfg = config.get('test') or {}
    stride = te_cfg.get('stride')
    stride = int(stride) if stride else None
    blend = te_cfg.get('blend', 'center')
    dataset = dataloader.dataset
    bank = SMPLBank(config, device)
    smpl_info = dataset.smpl_info
    parent_frame = [0 if p < 0 else p for p in PARENTS]

    keys = ['pred_poses', 'gt_poses', 'pred_trans', 'gt_trans', 'pred_joints', 'gt_joints',
            'pred_mocap', 'gt_fit_mocap', 'gt_mocap_pos', 'betas', 'gender', 'subject',
            'recording', 'frame', 'pred_contact', 'gt_contact']
    out = {k: [] for k in keys}

    model.eval()
    preds = predict_sessions(model, dataset, device, stride, blend,
                             batch_size=int(te_cfg.get('infer_batch_size', 32)))
    fk_chunk = 2048
    with torch.no_grad():
        for si, frames, pred_trans, pred_6d, pred_contact in preds:
            s = dataset.sessions[si]
            key, gender = s['key'], smpl_info[s['key']]['gender']
            betas = torch.as_tensor(np.asarray(s['betas']), dtype=torch.float32, device=device)[None]
            J_rest = bank.rest_joints(betas, [gender])                            # [1, 24, 3]
            offsets = torch.as_tensor(smpl_info[key]['offsets'], dtype=torch.float32, device=device)[None]

            def run(trans, pose_6d):
                R = rot6d_to_matrix(pose_6d)                                      # [n, 24, 3, 3]
                G, J = bank.forward_kinematics(R, J_rest)
                J = J + trans[:, None]
                mocap = J + (G[:, parent_frame] @ offsets[..., None])[..., 0]
                return matrix_to_axis_angle(R).reshape(len(R), -1), J, mocap

            for c in range(0, len(frames), fk_chunk):
                f = frames[c:c + fk_chunk]
                n = len(f)
                gt = lambda x: torch.as_tensor(np.asarray(x[f]), dtype=torch.float32, device=device)  # noqa: E731
                p_trans, p_6d = pred_trans[c:c + fk_chunk], pred_6d[c:c + fk_chunk]
                p_aa, p_J, p_mocap = run(p_trans, p_6d)
                g_trans = gt(s['smpl']['trans'])
                g_aa, _, g_mocap = run(g_trans, gt(s['smpl']['pose6d']))
                np_ = lambda x: x.cpu().numpy()  # noqa: E731
                out['pred_poses'].append(np_(p_aa))
                out['gt_poses'].append(np_(g_aa))
                out['pred_trans'].append(np_(p_trans))
                out['gt_trans'].append(np_(g_trans))
                out['pred_joints'].append(np_(p_J))
                out['gt_joints'].append(np.asarray(s['smpl']['joints'][f]))
                out['pred_mocap'].append(np_(p_mocap))
                out['gt_fit_mocap'].append(np_(g_mocap))
                out['gt_mocap_pos'].append(np.asarray(s['pos'][f]))              # mocap の関節位置 [mm]
                out['betas'].append(np.repeat(np_(betas), n, axis=0))
                out['gender'].append(np.repeat(np.array([gender]), n))
                out['subject'].append(np.repeat(np.array([key]), n))
                out['recording'].append(np.repeat(np.array([s['data_id']]), n))
                out['frame'].append(f.astype(np.int64))
                out['pred_contact'].append(np_(torch.sigmoid(pred_contact[c:c + fk_chunk])))
                out['gt_contact'].append(np.asarray(s['contact'][f]))

    print("============\nTest Complete. Processing finished.\n============")
    res = {k: (np.concatenate(v) if k in ('gender', 'subject', 'recording', 'frame')
               else np.concatenate(v).astype(np.float32))
           for k, v in out.items()}
    res['mocap_framerate'] = np.array(100.0)
    np.savez_compressed(paths.smpl_pred, **res)
    print(f"Saved SMPL predictions to {paths.smpl_pred} ({len(res['pred_poses'])} frames)")
    export_contacts_to_csv([res['pred_contact']], [res['gt_contact']], paths.pred_contact)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--ids', nargs='+', default=None,
                        help='テストに使う収録 ID (ワイルドカード可)。config の dataset.test_ids より優先')
    args = parser.parse_args()
    test(args.config, args.ids)
