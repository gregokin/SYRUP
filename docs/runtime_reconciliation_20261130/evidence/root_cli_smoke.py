from pathlib import Path
import subprocess,sys,os,json
p=Path(__file__).resolve().parent;c=p/'candidate';rows=[]
for module in ('maple_syrup.legacy_driver','maple_syrup.legacy_gpu_driver'):
 cmd=[sys.executable,'-B','-m',module,'--help'];r=subprocess.run(cmd,cwd=c,capture_output=True,text=True,timeout=60);assert r.returncode==0,(module,r.stderr);assert all(flag in r.stdout for flag in ('--allow-pit-storage','--allow-flat-storage','--allow-masked-nodata'));rows.append({'command':cmd,'returncode':r.returncode,'new_flags_present':True})
for script in ('prepare_p1.py','prepare_companion.py','run_frozen_bed.py','extract_native_forcing.py'):
 cmd=[sys.executable,'-B',str(c/'benchmarks/additional_cases'/script),'--help'];r=subprocess.run(cmd,cwd=c,capture_output=True,text=True,timeout=60);assert r.returncode==0,(script,r.stderr);rows.append({'command':cmd,'returncode':r.returncode})
(p/'root_cli_smoke_result.json').write_text(json.dumps({'status':'PASS','checks':rows},indent=2)+'\n');print('PASS six real CLI help/flag checks')
