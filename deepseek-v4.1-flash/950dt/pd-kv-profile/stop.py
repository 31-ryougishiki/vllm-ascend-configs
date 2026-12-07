import psutil,signal,time,os,pathlib,sys
w=pathlib.Path('/workspace/dsv41-kv-stages')
targets={}
for role in sys.argv[1:]:
 p=w/(role+'.pid')
 if not p.exists():continue
 try:
  root=psutil.Process(int(p.read_text()))
  if root.status()==psutil.STATUS_ZOMBIE:continue
  if pathlib.Path(root.cwd()).resolve()!=w or root.create_time()>p.stat().st_mtime+2:raise RuntimeError(f'unexpected pid for {role}')
  for proc in [root,*root.children(recursive=True)]: targets[proc.pid]=proc
 except psutil.NoSuchProcess:continue
for proc in targets.values():
 try:proc.terminate()
 except psutil.NoSuchProcess:pass
_,alive=psutil.wait_procs(list(targets.values()),timeout=8)
for proc in alive:
 if proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE:proc.kill()
print('Stopped experiment process trees',sys.argv[1:],flush=True)
