"""Run with python analyse.py run_folder. Counts refer to RDF terms, not user memories."""
import json,sys,csv,re,statistics as st
from pathlib import Path
import rdflib as rdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from collections import Counter
p=Path(sys.argv[1])
def read(k):return [json.loads(l) for l in (p/(k+'.jsonl')).read_text().splitlines()]
def csvout(k,rows):
    with (p/(k+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
design=json.loads((p/'design.json').read_text())
main=read('main'); probes=read('probes')
assert [r['text'] for r in main]==design['turns'][:len(main)]
assert len({r['debug']['candidate']['episode_id'] for r in main})==len(main)
points=[n for n in design['points'] if sum(r['n']==n for r in probes)==10]
times=['write_ms','maintenance_ms','retrieve_ms','model_ms','total_ms']
def row(r):
    a=r['raw']
    return dict(n=r['n'],topic=r['debug']['candidate']['topic']['name'],topics=len(r['kg']['topics']),stable=len(r['kg']['stable_facts']),input_tokens=a['prompt_eval_count'],output_tokens=a['eval_count'],cached=a.get('prompt_eval_cached_count',0),stop=a['done_reason'],**{k:r[k] for k in times})
rows=list(map(row,main))
csvout('turns',rows)
grades=[]
for r in probes:
    key=r['debug']['key']
    pattern={'detective':r'detective|whoduni[t]+|crime fiction','swimming':'swim|pool','oatmeal':'oat|porridge','pottery':'pott|ceramic|clay','rooibos':'rooibos|red bush|redbush','olives':'olive'}.get(key,key)
    match=lambda s:bool(re.search(pattern,s,re.I))
    grades.append(dict(n=r['n'],question=r['text'],target=key,reply=r['reply'],in_context=match(json.dumps(r['kg'])),hit=int(match(r['reply'])),tokens=r['raw']['prompt_eval_count'],total_ms=r['total_ms']))
csvout('answers',grades)
summary=[]
for n in points:
    file=p/f'kg_{n}.nq'
    g=rdf.Dataset();g.parse(file,format='nquads')
    quads=list(g.quads((None,None,None,None)))
    nodes={x for s,_,o,_ in quads for x in (s,o) if isinstance(x,(rdf.URIRef,rdf.BNode))}
    edges=sum(not isinstance(o,rdf.Literal) for _,_,o,_ in quads)
    eps={s for s,_,_,_ in quads if str(s).startswith('urn:kg:episode:')}
    assert len(eps)==n,(n,len(eps))
    a=[x for x in grades if x['n']==n]
    assert [x['target'] for x in a]==[f[2] for f in design['facts']]
    b=rows[n-10:n]
    stats=dict(n=n,episodes=len(eps),nodes=len(nodes),resource_edges=edges,quads=len(quads),event_quads=sum(str(c).startswith('urn:kg:G_') for *_,c in quads),KiB=file.stat().st_size/1024,unique_topics=len({x['topic'] for x in rows[:n]}),correct=sum(x['hit'] for x in a),accuracy_pct=10*sum(x['hit'] for x in a),evidence_hits=sum(x['in_context'] for x in a))
    for k in times+['input_tokens','output_tokens','topics','stable']:
        vals=[x[k] for x in b]
        stats[k]=st.median(vals);stats[k+'_mean']=st.mean(vals);stats[k+'_max']=max(vals)
    summary.append(stats)
    print({k:round(v,2) for k,v in stats.items() if not k.endswith(('_mean','_max'))})
csvout('summary',summary)
print('topics',Counter(x['topic'] for x in rows),'finish',Counter(x['raw']['done_reason'] for x in main+probes),'hits',[(x['n'],x['target']) for x in grades if x['hit']])
fontManager.addfont('/System/Library/Fonts/STHeiti Light.ttc')
from matplotlib.font_manager import FontProperties
plt.rcParams.update({'font.family':FontProperties(fname='/System/Library/Fonts/STHeiti Light.ttc').get_name(),'axes.unicode_minus':False,'font.size':10,'text.color':'#19354a','axes.labelcolor':'#19354a'})
fig,axes=plt.subplots(3,2,figsize=(12,10))
fig.subplots_adjust(left=.085,right=.97,top=.86,bottom=.105,hspace=.61,wspace=.22)
fig.text(.065,.946,'500 轮对话中，记忆规模与个性化表现如何变化？',fontsize=20)
fig.text(.065,.903,'Smalltalk-KG   /   Qwen3.5-4B   /   单人模拟   /   5 次图谱快照   /   每次 10 道固定回忆题',fontsize=12,color='#42647b')
for ax,(title,lines) in zip(axes.flat,[
('图谱规模  ·  RDF 四元组',[('quads','全部'),('event_quads','事件图')]),
('快照文件  ·  KiB',[('KiB','N-Quads')]),
('图谱处理时间  ·  ms',[('write_ms','写入'),('maintenance_ms','视图维护'),('retrieve_ms','检索')]),
('每轮 Token 数',[('input_tokens','输入'),('output_tokens','输出')]),
('完整回复延迟  ·  ms',[('total_ms','端到端'),('model_ms','模型请求')]),
('个人事实回忆准确率  ·  %',[('accuracy_pct','答对比例')])]):
    ax.set_title(title,loc='left',pad=10)
    for (key,name),color in zip(lines,['#007f79','#d36429','#4e58bb']):
        vals=[x[key] for x in summary]
        ax.plot(points,vals,'o-',color=color,lw=2,label=name,ms=5)
        if len(lines)==1:
            for n,v in zip(points,vals):ax.annotate(f'{v:.0f}',(n,v),xytext=(0,8),textcoords='offset points',ha='center')
    ax.set_xticks(points);ax.set_xlim(-15,525)
    ax.set_ylim((-5,105) if key=='accuracy_pct' else (0,ax.get_ylim()[1]*1.18))
    ax.grid(axis='y',color='#dde6ed');ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=5)
    if len(lines)>1:ax.legend(frameon=False,loc='best',ncol=len(lines),fontsize=9)
fig.text(.065,.035,'横轴为累计轮数。时间与 Token 取截至该轮的最近 10 轮中位数。只读测试独立计分，不计入主对话耗时。',fontsize=11)
fig.savefig(p/'curves.png',dpi=180);fig.savefig(p/'curves.pdf')

