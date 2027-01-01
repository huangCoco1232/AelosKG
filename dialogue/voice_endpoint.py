"""Remote PulseAudio capture with a short pre-roll and an end-of-speech timeout."""

import shlex
import subprocess
import numpy as np

REMOTE = r"""
import collections,math,subprocess,sys,array
sources=[x.split()[1] for x in subprocess.check_output(['pactl','list','short','sources'],universal_newlines=True).splitlines()]
default=subprocess.check_output(['pactl','get-default-source'],universal_newlines=True).strip()
mic=next((x for x in sources if x=='bluez_input.48_01_7E_D8_2D_DB.0'),default)
if mic not in sources or mic.endswith('.monitor'):
    sys.exit('No physical microphone available')
opts=['--device='+mic,'--raw','--format=s16le','--rate=16000','--channels=1','--latency-msec=50']
p=subprocess.Popen(['timeout','17','parec']+opts,stdout=subprocess.PIPE)
pre=collections.deque(maxlen=10)
speech=[]
quiet=active=0
noise=0.002
try:
    for frame in range(300):
        b=p.stdout.read(1600)
        if len(b)!=1600:
            raise RuntimeError('Microphone stream interrupted')
        audio=array.array('h',b)
        level=math.sqrt(sum(v*v for v in audio)/800)/32768
        voiced=level>max(0.005,noise*3.0)
        if not speech:
            pre.append(b)
            if not voiced:
                noise=0.95*noise+0.05*level
            active=active+1 if voiced else 0
            if active>=3:
                speech.extend(pre)
            elif frame>=159:
                break
        else:
            speech.append(b)
            quiet=0 if voiced else quiet+1
            if quiet>=24:
                break
finally:
    p.terminate()
    p.wait(timeout=2)
sys.stdout.buffer.write(b''.join(speech))
"""


def capture(ssh):
    data = subprocess.run(
        ssh + ["python3 -c " + shlex.quote(REMOTE)],
        check=True,
        stdout=subprocess.PIPE,
        timeout=22,
    ).stdout
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
