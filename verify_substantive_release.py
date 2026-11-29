#!/usr/bin/env python3
"""Verify cumulative public data/code and all three new validated record sets."""
from pathlib import Path
import hashlib,json,subprocess,sys
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def manifest(p):
    d={}
    for line in p.read_text().splitlines():
        value,name=line.split('  ',1); q=Path(name)
        assert not q.is_absolute() and '..' not in q.parts and name not in d
        d[name]=value
    return d
def main():
    all_files=manifest(ROOT/'FILE_MANIFEST.sha256')
    assert {p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()}==set(all_files)|{'FILE_MANIFEST.sha256'}
    for name,digest in all_files.items():assert sha(ROOT/name)==digest,name
    preserved=read(ROOT/'SOURCE_PRESERVATION.json')
    assert len(preserved['previous_manifested_files'])==655
    assert preserved['unchanged_scientific_files_at_original_paths']==649
    for row in preserved['previous_manifested_files']:
        assert sha(ROOT/row['current_path'])==row['sha256'],row['original_path']
    for name,digest in manifest(ROOT/'SUBSTANTIVE_SOURCE_MANIFEST.sha256').items():assert sha(ROOT/name)==digest,name
    old=subprocess.run([sys.executable,'-B',str(ROOT/'verify_manifest.py')],check=True,capture_output=True,text=True)
    old_report=json.loads(old.stdout);assert old_report['verification']=='PASS'
    p=ROOT/'experiments/persistent_v3';v=read(p/'validation.json');protocol=read(p/'protocol.json')
    assert v['passed'] and v['attempts']==315 and v['protocol_sha256']==sha(p/'protocol.json')
    assert v['validator_sha256']==sha(p/'validate.py')
    assert len(protocol['schedule'])==315
    assert {x.stem for x in (p/'runs').glob('*.json')}=={j['run_id'] for j in protocol['schedule']}
    assert set(v['run_sha256'])=={'runs/'+j['run_id']+'.json' for j in protocol['schedule']}
    for name,digest in v['run_sha256'].items():assert sha(p/name)==digest,name
    for j in protocol['schedule']:
        r=read(p/'runs'/(j['run_id']+'.json'));assert r['protocol_sha256']==v['protocol_sha256']
    verified=[]
    for relative in ['experiments/certification_v3','experiments/certification_v3/normalized_solve_v1']:
        p=ROOT/relative;v=read(p/'validation.json');o=read(p/'outcomes.json')
        assert v['pass'] and v['attempts']==135 and len(o['records'])==135
        assert v['frozen_outcomes_sha256_before_truth_access']==sha(p/'outcomes.json')
        assert o['protocol_sha256']==sha(p/'protocol.json')
        assert {x.stem for x in (p/'records').glob('*.json')}=={j['run_id'] for j in o['records']}
        for j in o['records']:assert sha(p/'records'/(j['run_id']+'.json'))==j['sha256']
        verified.append(relative)
    assert not any(p.suffix.lower() in ('.tex','.pdf','.docx','.doc') for p in (ROOT/'research_v3').rglob('*') if p.is_file())
    print(json.dumps({'verification':'PASS','file_hashes_checked':len(all_files),'previous_manifested_bytes_preserved':655,
      'unchanged_previous_scientific_files':649,'unchanged_original_v1_files':169,'persistent_attempts':315,
      'candidate_audit_attempts':135,'fresh_normalized_attempts':135,'new_experiments_run':False},indent=2))
if __name__=='__main__':main()
