"""Six original user turns in one persistent Smalltalk-KG store."""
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

turns = {
    1: "You know, I really enjoy drinking coffee. I love the smell and taste of it, and having a nice cup of coffee always puts me in a good mood.",
    3: "I usually start my day with a shot of espresso. It's become part of my morning routine, and I feel like my day hasn't really started until I've had one.",
    10: "I've been having some trouble sleeping lately. Even when I feel tired, it takes me quite a while to fall asleep, and I sometimes wake up during the night.",
    15: "I've been thinking that caffeine might be affecting my sleep, so I'm trying to avoid it for a while and see if that makes any difference.",
    20: "I've actually switched from coffee to tea recently. I still enjoy having a warm drink in the morning, but I'm trying to stick to caffeine-free herbal teas these days.",
    30: "Good morning! I've just woken up and feel like having something warm to drink. What do you think I should have this morning?"
}
class Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        return instant.astimezone(tz) if tz else instant.replace(tzinfo=None)

class Local:
    def create(self, model, messages, temperature, **kwargs):
        self.payload = dict(model=model, messages=messages, think=False, stream=False,
                            options=dict(temperature=temperature, seed=17, num_ctx=8192, num_predict=192))
        response = requests.post("http://127.0.0.1:11434/api/chat",json=self.payload,timeout=150)
        response.raise_for_status()
        self.raw = response.json()
        assert self.raw["done_reason"]=="stop" and self.raw["message"]["content"].strip()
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
previous=set()
for day,text in turns.items():
    instant=datetime(2026,11,14,8,tzinfo=timezone.utc)+timedelta(days=day-1)
    tag=f"day{day:02}"
    inp=SmalltalkTurnInput(person_id="p-coffee",session_id=tag,turn_id=tag+"-turn",
                           text=text,lang="en",timestamp=instant.isoformat())
    result=runtime.handle_turn(inp)
    assert result.episode_id and result.kg_context["now"]==instant.isoformat()
    store.cg.serialize(destination=str(out/(tag+".nq")),format="nquads")
    graph=set((out/(tag+".nq")).read_text().splitlines())-{""}
    data=dict(day=day,text=text,debug=result.debug,profile=store.get_person_profile("p-coffee"),
              kg=result.kg_context,payload=adapter.payload,response=adapter.raw,reply=result.reply_text,
              quads=len(graph),added=sorted(graph-previous),removed=sorted(previous-graph))
    (out/(tag+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str))
    previous=graph
    print(day,result.debug["candidate"]["topic"],result.reply_text,flush=True)
