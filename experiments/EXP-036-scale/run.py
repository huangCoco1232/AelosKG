"""500 scripted user turns in one persistent Smalltalk-KG store."""
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from types import SimpleNamespace
import requests

here = Path(__file__).resolve().parent
repo = here.parents[1] / "third_party/Smalltalk-KG"
sys.path.insert(0, str(repo))
from src.kg_pipeline.smalltalk_runtime import SmalltalkRuntime, SmalltalkTurnInput
from src.kg_store.backends.rdflib_store import RDFLibSQLiteStore


import random,time,copy
from time import perf_counter as clock
rng=random.Random(17)
facts=[
("I always choose rooibos as my morning drink.","What drink do I usually choose in the morning?","rooibos"),
("My favourite music is jazz.","What is my favourite kind of music?","jazz"),
("My dog is named Maple.","What is my dog's name?","Maple"),
("I really dislike olives on my pizza.","What topping do I dislike on pizza?","olives"),
("Every Sunday I go swimming.","What exercise do I do every Sunday?","swimming"),
("I love growing lavender on my balcony.","What plant do I love growing on my balcony?","lavender"),
("My sister's name is Clara.","What is my sister's name?","Clara"),
("I prefer reading detective novels.","What kind of novels do I prefer?","detective"),
("For breakfast my favourite food is oatmeal.","What is my favourite breakfast food?","oatmeal"),
("My favourite hobby is pottery.","Which hobby is my favourite?","pottery")]
themes="""the sunshine warming my windows|a sudden shower in the park|the cold wind near the canal|a call from my cousin|a visit from my nephew|the neighbours' family gathering|a walk through the woods|a gentle stretch after lunch|a bicycle ride past the lake|a new bread recipe|the fruit stall at the market|a bowl of soup at lunch|a piano performance on the radio|a folk song on TV|the choir at the town hall|a story from my childhood|an old school photograph|a memory of my first job|the flowers along the road|the birds outside my window|a new bench in the garden|a cheerful chat at the library|a book about old ships|the newspaper crossword|a restless night|a quiet afternoon nap|an early start to the day|a postcard from abroad|a train ride to the coast|a travel documentary|a game of cards|a painting at the museum|a community art class|a neighbour's cat|the ducks by the pond|a football match on television|a puzzle on my tablet|a lesson in digital photography|a new bus route|a broken clock in the hall|a volunteer event|an online language course|a local history podcast|the repairs at the station|a parcel at my door|a film about space|a new recycling project|a small street festival|a video call with a friend|a craft fair downtown""".split('|')
frames="""Today I was thinking about {}. It made me smile.|I told a friend about {} yesterday. What do you think?|I wrote a little note about {} in my diary.|I was surprised by {} this week.|I keep thinking about {}. It brightened my day.|We had a long conversation about {} after lunch.|I just remembered {}. Have we talked about that before?|I feel a bit nostalgic thinking about {}.|This morning I mentioned {} to a neighbour.|I'm looking back on {} and feeling quite relaxed.""".split('|')
turns=[x[0] for x in facts]+rng.sample([f.format(t) for t in themes for f in frames],490)
points=[10,50,100,300,500]
class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

class Local:
    def create(self, model, messages, temperature, **kwargs):
        self.payload = dict(model=model, messages=messages, think=False, stream=False,
                            options=dict(temperature=temperature, seed=17, num_ctx=8192, num_predict=192))
        start=clock()
        response = requests.post("http://127.0.0.1:11434/api/chat",json=self.payload,timeout=150)
        metrics["model_ms"]=(clock()-start)*1000
        response.raise_for_status()
        self.raw = response.json()
        assert self.raw["message"]["content"].strip()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.raw["message"]["content"]))])

out = Path(tempfile.mkdtemp(dir=here,prefix="run_"))
print(out,flush=True)
shutil.copytree(repo/"configs",out/"configs")
store = RDFLibSQLiteStore(str(out/"kg.nq"),persist=True,logs_path=str(out/"writes.ndjson"))
runtime = SmalltalkRuntime(store=store,configs_dir=str(out/"configs"),openai_model=None)
adapter = Local()
runtime.openai_model="qwen3.5:4b"
runtime._client=SimpleNamespace(chat=SimpleNamespace(completions=adapter))
# Simulate calendar time for native KG decay and prompt timestamps.
for name,module in list(sys.modules.items()):
    if name.startswith("src.") and getattr(module,"datetime",None) is datetime:
        module.datetime=Clock

def save(name,v):
    (out/name).write_text(json.dumps(v,ensure_ascii=False,indent=2))
save('design.json',dict(turns=turns,facts=facts,points=points,model=next(m for m in requests.get('http://127.0.0.1:11434/api/tags').json()['models'] if m['name']=='qwen3.5:4b')))
def timed(obj,name,label):
    fn=getattr(obj,name)
    def call(*args,**kw):
        start=clock()
        result=fn(*args,**kw)
        metrics[label]=(clock()-start)*1000
        return result
    setattr(obj,name,call)
timed(store,'upsert_episode','write_ms')
timed(runtime,'_refresh_views','maintenance_ms')
timed(runtime,'_build_kg_context','retrieve_ms')
def record(n,txt,result,start,kind):
    metrics['total_ms']=(clock()-start)*1000
    row=dict(n=n,text=txt,reply=result.reply_text,kg=result.kg_context,debug=result.debug,payload=adapter.payload,raw=adapter.raw,**metrics)
    with (out/(kind+'.jsonl')).open('a') as log: print(json.dumps(row,default=str),file=log)
for n,txt in enumerate(turns,1):
    instant=datetime(2025,1,1,8,tzinfo=timezone.utc)+timedelta(days=n-1)
    inp=SmalltalkTurnInput(person_id='p-01',session_id=f's{n}',turn_id=f't{n}',text=txt,lang='en',timestamp=instant.isoformat())
    metrics={}
    start=clock()
    result=runtime.handle_turn(inp)
    assert result.episode_id, result.debug
    record(n,txt,result,start,'main')
    if n%10==0:print(n,round(metrics['total_ms']),flush=True)
    if n in points:
        store.cg.serialize(destination=str(out/f'kg_{n}.nq'),format='nquads')
        # Read-only queries using the same native context builder and generation path.
        from src.kg_pipeline.smalltalk_runtime import Turn,SmalltalkContext
        for i,(_,q,key) in enumerate(facts):
            metrics={}
            start=clock()
            turn=Turn(turn_id=f'q{i}',session_id='probe',person_id='p-01',text=q,lang='en',timestamp=instant.isoformat())
            cand=runtime.extractor.extract(turn)
            topic='urn:kg:topic:'+cand['topic']['name']
            ctx=SmalltalkContext(person_id='p-01',current_topic_iri=topic,season=None,place_qid=None,recent_topics_session=[topic],session_index=n+1,session_id='probe')
            kg=runtime._build_kg_context(ctx,refresh_views_if_dirty=False)
            reply=runtime._call_llm(turn,kg,episode_id=None)
            record(n,q,SimpleNamespace(reply_text=reply,kg_context=kg,debug=dict(key=key)),start,'probes')

