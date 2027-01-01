"""Run once in the copied Aelos project root after activating the environment."""
from pathlib import Path
import shutil
import sys
import subprocess
if not shutil.which("ffmpeg"):
    sys.exit("Install ffmpeg first")
launch=Path("dialogue/start_aelos.sh")
voice=Path("dialogue/local_conversation_kg.py")
s=launch.read_text()
v=voice.read_text()
for env in ("smalltalk-kg","aelos-qwen-asr"):
    s=s.replace("/opt/anaconda3/envs/"+env+"/bin/python",'"$(command -v python)"')
v=v.replace('"/opt/anaconda3/envs/aelos/bin/ffmpeg"','"ffmpeg"')
if "/opt/anaconda3/envs/" in s+v:
    sys.exit("Check unexpected absolute paths")
compile(v,str(voice),"exec")
subprocess.run(["bash","-n"],input=s,text=True,check=True)
launch.write_text(s)
voice.write_text(v)
