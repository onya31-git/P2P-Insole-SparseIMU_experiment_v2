"""
被験者の身長・体重・ウエストから SMPL の体型 β を推定し、config.yaml の smpl.subjects.<D?S?>.betas に書き込む。

入力:
    config.yaml の smpl.subjects.<D?S?>
        gender      male / female / neutral (この性別の SMPL で推定する)
        height_cm   身長 [cm] (裸足)
        weight_kg   体重 [kg]
        waist_cm    ウエスト [cm] (測った高さは smpl.body_shape.waist_level に合わせる)
    config.yaml の smpl.body_shape (推定の設定)
出力:
    config.yaml の smpl.subjects.<D?S?>.betas (行を書き換える。コメントなど他の行はそのまま)
    data/smpl/betas_report.txt  推定した β と、その β の SMPL で測った値 (実測値との差)

測り方・目的関数は utils/body_shape.py を参照。値が null の項目は使わない (残りの項目と平均体型で決まる)。
身長・体重・ウエストがすべて null の被験者はスキップする (β は変えない)。

β を変えたら SMPL のフィッティングと学習をやり直す必要がある:
    uv run scripts/fit_smpl.py --overwrite   (データセットの読み込み時に npz と config の β の一致を確認している)

使い方:
    uv run scripts/fit_betas.py                    # 実測値のある全被験者を推定して config.yaml に書き込む
    uv run scripts/fit_betas.py --dry-run          # 推定結果を表示するだけ (config.yaml を変えない)
    uv run scripts/fit_betas.py --subjects D4S3    # 指定した被験者だけ
"""
import re
import sys
import argparse
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.body_shape import BodyMeasurer, fit_betas, MEASUREMENTS, DEFAULT_DENSITY   # noqa: E402
from utils.paths import load_config, resolve, DEFAULT_CONFIG                         # noqa: E402
from utils.smpl import SMPL                                                          # noqa: E402

DEFAULT_SIGMA = {'height_cm': 0.5, 'weight_kg': 0.5, 'waist_cm': 1.0}
UNITS = {'height_cm': 'cm', 'weight_kg': 'kg', 'waist_cm': 'cm'}
LABELS = {'height_cm': '身長', 'weight_kg': '体重', 'waist_cm': 'ウエスト'}
BETAS_COMMENT = '# scripts/fit_betas.py で推定 (身長・体重・ウエスト)'


def write_betas(config_path, updates):
    """
    config.yaml の smpl.subjects.<key>.betas の行を書き換える (他の行・コメントは変えない)。
    updates: {key: [10 個の float]}
    """
    path = Path(config_path)
    with open(path, encoding='utf-8', newline='') as f:     # 改行コード (CRLF / LF) を変えない
        lines = f.read().splitlines(keepends=True)

    def indent(s):
        return len(s) - len(s.lstrip(' '))

    # smpl: → subjects: の範囲を探す
    i_smpl = next((i for i, s in enumerate(lines) if re.match(r'^smpl:\s*(#.*)?$', s)), None)
    if i_smpl is None:
        raise ValueError(f'{path} に smpl: がありません')
    i_subj = next((i for i in range(i_smpl + 1, len(lines))
                   if re.match(r'^\s+subjects:\s*(#.*)?$', lines[i])), None)
    if i_subj is None:
        raise ValueError(f'{path} に smpl.subjects: がありません')
    ind_subj = indent(lines[i_subj])

    for key, betas in updates.items():
        # 行数が変わることがあるので、subjects: の範囲は毎回求め直す
        end = next((i for i in range(i_subj + 1, len(lines))
                    if lines[i].strip() and not lines[i].lstrip().startswith('#') and indent(lines[i]) <= ind_subj),
                   len(lines))
        i_key = next((i for i in range(i_subj + 1, end)
                      if re.match(rf'^\s+{re.escape(key)}:\s*(#.*)?$', lines[i], re.IGNORECASE)), None)
        if i_key is None:
            raise ValueError(f'{path} の smpl.subjects に {key} がありません')
        ind_key = indent(lines[i_key])
        i_b = None
        for i in range(i_key + 1, end):
            s = lines[i]
            if s.strip() and not s.lstrip().startswith('#') and indent(s) <= ind_key:
                break                                   # 次の被験者
            if re.match(r'^\s+betas:', s):
                i_b = i
                break
        if i_b is None:
            raise ValueError(f'{path} の smpl.subjects.{key} に betas: の行がありません')
        # リストが複数行に分かれていれば (フォーマッターが折り返した形)、"]" の行までをまとめて置き換える
        i_end = i_b
        if '[' in lines[i_b].split('#')[0] and ']' not in lines[i_b].split('#')[0]:
            i_end = next((i for i in range(i_b + 1, end) if ']' in lines[i].split('#')[0]), None)
            if i_end is None:
                raise ValueError(f'{path} の smpl.subjects.{key}.betas のリストが閉じていません')
        nl = lines[i_b][len(lines[i_b].rstrip('\r\n')):]
        vals = ', '.join(f'{b:.4f}' for b in betas)
        lines[i_b:i_end + 1] = [f'{" " * indent(lines[i_b])}betas: [{vals}] {BETAS_COMMENT}{nl}']
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(''.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--subjects', nargs='*', default=None, help='対象の被験者 (例 D4S3)')
    parser.add_argument('--dry-run', action='store_true', help='config.yaml に書き込まない')
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute() and not config_path.exists():
        config_path = ROOT / config_path
    config = load_config(config_path)
    scfg = config.get('smpl') or {}
    bcfg = scfg.get('body_shape') or {}
    sigma = {**DEFAULT_SIGMA, **(bcfg.get('sigma') or {})}
    density = float(bcfg.get('density', DEFAULT_DENSITY))
    waist_level = bcfg.get('waist_level', 'navel')
    prior = float(bcfg.get('prior_weight', 1.0))
    subjects = {k.upper(): (v or {}) for k, v in (scfg.get('subjects') or {}).items()}
    wanted = {s.upper() for s in args.subjects} if args.subjects else None
    if wanted and wanted - set(subjects):
        sys.exit(f'config.yaml の smpl.subjects にありません: {sorted(wanted - set(subjects))}')

    report = [f'設定: waist_level={waist_level}, density={density} kg/m^3, sigma={sigma}, prior_weight={prior}']
    print(report[0])
    measurers, updates = {}, {}
    for key, s in subjects.items():
        if wanted and key not in wanted:
            continue
        targets = {k: s.get(k) for k in MEASUREMENTS}
        if all(v is None for v in targets.values()):
            print(f'{key}: 身長・体重・ウエストが未入力のためスキップ')
            continue
        gender = s.get('gender', 'neutral')
        if gender not in measurers:
            measurers[gender] = BodyMeasurer(SMPL.from_config(config, gender), density, waist_level)
        betas, got = fit_betas(measurers[gender], targets, sigma, prior_weight=prior)

        lines = [f'\n===== {key} ({gender}) =====']
        for k in MEASUREMENTS:
            t = targets[k]
            tt = '未入力' if t is None else f'{float(t):.1f}'
            diff = '' if t is None else f'  (差 {got[k] - float(t):+.2f})'
            lines.append(f'  {LABELS[k]:　<4} 実測 {tt:>6}  SMPL {got[k]:6.1f} {UNITS[k]}{diff}')
        lines.append(f'  ウエストを測った高さ: y = {got["waist_y_m"]:.3f} m (レストポーズ, 骨盤付近が原点)')
        lines.append(f'  β = [{", ".join(f"{b:.3f}" for b in betas)}]')
        if np.max(np.abs(betas)) > 3.0:
            lines.append('  警告: |β| が 3 を超えています (SMPL の学習データの範囲外の体型)。実測値と性別を確認してください')
        old = np.zeros(len(betas))
        b_old = list(s.get('betas') or [])[:len(betas)]
        old[:len(b_old)] = b_old
        betas = np.round(betas, 4)          # config.yaml に書く値 (小数 4 桁)
        if np.max(np.abs(old - betas)) < 1e-3:
            lines.append('  (config.yaml の β と同じ)')
        else:
            updates[key] = betas.tolist()
        for line in lines:
            print(line)
        report += lines

    if not updates:
        print('\nconfig.yaml の β は変わりません')
        return
    out = resolve(scfg.get('data_dir', 'data/smpl')) / 'betas_report.txt'
    if args.dry_run:
        print(f'\n--dry-run のため config.yaml は変更しません (変わる被験者: {", ".join(updates)})')
        return
    write_betas(config_path, updates)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(f'\n{config_path.name} の β を更新しました: {", ".join(updates)}  (レポート: {out})')
    print('β が変わった被験者は SMPL のフィッティングと学習をやり直してください: '
          'uv run scripts/fit_smpl.py --overwrite')


if __name__ == '__main__':
    main()
