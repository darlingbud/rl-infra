#!/usr/bin/env python3
"""把 outputs/gifs/*.gif 汇总成一个可浏览的 HTML 画廊（附检查表里的三个 rms）。

用法: python3 tools/server_management/dance30/make_gallery.py
输出: outputs/gifs/index.html
"""
from __future__ import annotations

import csv
import glob
import html
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
GIFS = os.path.join(ROOT, 'outputs/gifs')
TABLE = os.path.join(ROOT, 'outputs/batch/dance30_check_table.csv')


def table_rows() -> dict[str, dict]:
    if not os.path.exists(TABLE):
        return {}
    return {r['轨迹名']: r for r in csv.DictReader(open(TABLE))}


def cell(value: str, best: str = '') -> str:
    if not value:
        return '<td class="empty">—</td>'
    cls = ' class="best"' if best and value == best else ''
    return f'<td{cls}>{html.escape(value)}</td>'


def main() -> int:
    rows = table_rows()
    gifs = sorted(glob.glob(os.path.join(GIFS, '*.gif')))
    if not gifs:
        print('没有 GIF，先跑 make_gifs.sh')
        return 1

    def column_min(key: str) -> str:
        vals = [float(r[key]) for r in rows.values() if r.get(key)]
        return f'{min(vals):.4f}' if vals else ''

    best = {k: column_min(k) for k in ('训练关节rms', 'SDK检查rms', '实机rms')}

    cards = []
    for path in gifs:
        motion = os.path.basename(path)[:-4]
        row = rows.get(motion, {})
        index = row.get('序号', '')
        server = row.get('服务器', '')
        note = row.get('备注', '')
        cards.append(f'''  <figure class="card">
    <img src="{html.escape(motion)}.gif" alt="{html.escape(motion)}" loading="lazy">
    <figcaption>
      <div class="title"><span class="idx">{html.escape(str(index))}</span>{html.escape(motion)}<span class="srv">{html.escape(server)}</span></div>
      <table class="nums">
        <tr><th>训练</th>{cell(row.get('训练关节rms', ''), best['训练关节rms'])}</tr>
        <tr><th>SDK</th>{cell(row.get('SDK检查rms', ''), best['SDK检查rms'])}</tr>
        <tr><th>实机</th>{cell(row.get('实机rms', ''), best['实机rms'])}</tr>
      </table>
      {f'<div class="note">{html.escape(note)}</div>' if note else ''}
    </figcaption>
  </figure>''')

    page = f'''<!doctype html>
<html lang="zh">
<meta charset="utf-8">
<title>dance30 参考回放 GIF</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ margin: 0; padding: 24px 28px 48px; font: 14px/1.5 -apple-system, "Segoe UI", "PingFang SC", sans-serif;
         background: #0f1216; color: #e6e9ef; }}
  h1 {{ font-size: 20px; margin: 0 0 4px; }}
  p.lead {{ margin: 0 0 22px; color: #97a0ad; }}
  .grid {{ display: grid; gap: 18px; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); }}
  .card {{ margin: 0; background: #171b21; border: 1px solid #232932; border-radius: 10px; overflow: hidden; }}
  .card img {{ display: block; width: 100%; background: #0a0c0f; }}
  figcaption {{ padding: 10px 12px 12px; }}
  .title {{ display: flex; align-items: center; gap: 8px; font-weight: 600; margin-bottom: 8px; }}
  .idx {{ min-width: 22px; height: 22px; padding: 0 5px; border-radius: 6px; background: #2a313b;
          color: #cbd3de; font: 12px/22px ui-monospace, monospace; text-align: center; }}
  .srv {{ margin-left: auto; color: #7d8794; font-weight: 400; font-size: 12px; }}
  table.nums {{ width: 100%; border-collapse: collapse; font: 12px/1.4 ui-monospace, monospace; }}
  table.nums th {{ text-align: left; color: #8b95a2; font-weight: 400; padding: 1px 6px 1px 0; width: 34px; }}
  table.nums td {{ text-align: right; padding: 1px 0; }}
  td.empty {{ color: #5b6472; }}
  td.best {{ color: #4ade80; }}
  .note {{ margin-top: 6px; color: #d9a441; font-size: 11px; }}
</style>
<h1>dance30 参考回放 GIF</h1>
<p class="lead">每条轨迹是 MuJoCo 运动学回放（1 个循环，15 fps）。右列三个 rms 单位 rad，口径相同
（<code>sqrt(mean((measured_q - ref_q)^2))</code>）；绿色为该列最优。生成：<code>make_gifs.sh</code> + <code>make_gallery.py</code>。</p>
<div class="grid">
{chr(10).join(cards)}
</div>
'''

    out = os.path.join(GIFS, 'index.html')
    open(out, 'w').write(page)
    print(f'共 {len(gifs)} 条 GIF，已写入 {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
