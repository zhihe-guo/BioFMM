from __future__ import annotations
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,sys,time,subprocess,traceback,hashlib,os

class Run:
    def __init__(self,root,name,config):
        stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
        self.path=Path(root)/f'{name}_{stamp}';self.path.mkdir(parents=True,exist_ok=False)
        self.start=time.perf_counter();self.log=(self.path/'run.log').open('w',encoding='utf-8')
        self.config=config
        self.save('config.json',config)
        self.save('command.json',{'interpreter':sys.executable,'argv':sys.argv,
                                 'command':subprocess.list2cmdline([sys.executable]+sys.argv),
                                 'pid':os.getpid(),'working_directory':str(Path.cwd())})
        root=Path(__file__).resolve().parents[1]
        sources={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                 for folder in ['biofmm','scripts','tests'] for p in (root/folder).glob('*.py')}
        self.save('source_hashes.json',sources)
    def save(self,name,data):
        (self.path/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    def say(self,text):
        s=f'[{time.perf_counter()-self.start:.1f}s] {text}'
        print(s,flush=True);self.log.write(s+'\n');self.log.flush()
    def finish(self,result):
        result['wall_seconds']=time.perf_counter()-self.start
        self.save('summary.json',result);self.say('Completed '+str(self.path));self.log.close()
    def fail(self):
        self.log.write(traceback.format_exc());self.log.flush()
        self.save('failure.json',{'traceback':traceback.format_exc(),'wall_seconds':time.perf_counter()-self.start})
        self.log.close()
