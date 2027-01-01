"""Generate an offline HTML timeline from one experiment run."""
from pathlib import Path
import json,sys
from html import escape
p=Path(sys.argv[1])
rows=[json.loads(f.read_text()) for f in sorted(p.glob('day*.json'))]
assert len(rows)==6
html=['''<!doctype html><meta charset="utf-8"><title>EXP-035 · 30 天对话</title><style>body{max-width:920px;margin:auto;padding:32px;background:#f5f6f2;color:#182f39;font:16px/1.65 system-ui}article{padding:18px 26px;background:white;margin:20px 0;border-radius:12px}a,b{color:#00695c}pre{white-space:pre-wrap;overflow-wrap:anywhere}i{display:block;background:#168477;height:9px}summary{cursor:pointer}small{color:#486570}</style><small>EXP-035　/　Smalltalk-KG　/　Qwen3.5:4B　/　seed 17</small><h1>六次会话中的咖啡与茶</h1><p>单人，模拟 30 天。横条表示当天完整 RDF 快照的四元组总量，包含派生视图。下方按请求中的排序列出话题和事件数。预期信息仅用于核对。</p>''']
for d,goal in zip(rows,['喜欢咖啡','早晨喝浓缩咖啡','近期入睡困难、夜间醒来','怀疑咖啡因影响睡眠，尝试暂时避开','近期改喝无咖啡因花草茶','结合近期选择推荐热饮']):
    tag=f"day{d['day']:02}"
    kg=d['kg']
    assert json.JSONDecoder().raw_decode(d['payload']['messages'][1]['content'].split('Structured knowledge graph facts (JSON):\n')[1])[0]==kg
    topics='　'.join(f"{t['cluster_id']} × {t['episode_count']}" for t in kg['topics'])
    html.append(f"""<article><h2>第 {d['day']} 天 · {goal}</h2><i style="width:{100*d['quads']/max(x['quads'] for x in rows)}%"></i>
<p>{d['quads']} 条四元组　新增 {len(d['added'])} / 移除 {len(d['removed'])}</p>
<p><b>用户</b>　{escape(d['text'])}</p><p><b>机器人</b>　{escape(d['reply'])}</p>
<p>当轮话题 <b>{d['debug']['candidate']['topic']['name']}</b>　稳定事实 {len(kg['stable_facts'])} 条<br>{topics}</p>
<details><summary>查看实际送入模型的图谱</summary><pre>{escape(json.dumps(kg,indent=2))}</pre></details>
<a href="{tag}.nq">RDF 快照</a>　<a href="{tag}.json">候选、请求、回复及图谱增删明细</a></article>""")
(p/'timeline.html').write_text(''.join(html))
