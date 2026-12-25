"""Final readback of stage hashes, source identity, browser exercise and regression tests."""
from .audit import *
def main():
    test=ROOT/'tests/test_delay_dynamics.py'
    reader=SRC/'verify.cjs'
    inputs=[OUT/n/'manifest.json' for n in STAGES+['audit']]+[DEST/'manifest.json',test,reader]
    with stage('verification',['verification'],inputs) as out:
        for folder in [OUT/n for n in STAGES+['audit']]+[DEST]:
            manifest=verify(folder)
            for path in (folder/'sources').iterdir():
                if (SRC/path.name).exists():check(SRC/path.name,sha(path))
                elif path.name=='uv.lock':check(ROOT/path.name,sha(path))
                elif path.name=='review-notebook.js':check(ROOT/'.agents/skills/analysis-review-guide/assets'/path.name,sha(path))
                else:raise ValueError(path.name)
        env=os.environ.copy()
        env.setdefault('NODE_PATH',str(Path.home()/'.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules'))
        env['PYTHONUTF8']='1'
        def run(args,name):
            v=subprocess.run(args,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
            dump(out/(name+'.json'),dict(args=args,returncode=v.returncode,stdout=v.stdout,stderr=v.stderr))
            if v.returncode:print(v.stdout,v.stderr);v.check_returncode()
            return v.stdout
        run([sys.executable,'-B','-m','unittest','discover','-s','tests','-p',test.name,'-v'],'unittest')
        report=json.loads(run(['node',str(reader),str(DEST/'study.html')],'browser'))
        check(DEST/'study.html',report['sha256'])
        dump(out/'checked.json',dict(atlas=report,files={str(p):sha(p) for p in inputs},source_match=True))
if __name__=='__main__':main()
