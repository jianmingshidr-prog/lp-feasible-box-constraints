"""Create the v2 amendment folders exp_v2 (from exp) and exp_supp_v2 (from exp_supp).
Frozen folders are only read. Usage: python make_amendment.py CFG_JSON KMUL"""
import sys, json, shutil, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent
cfg, kmul = json.loads(sys.argv[1]), float(sys.argv[2])
for src, dst in (('exp', 'exp_v2'), ('exp_supp', 'exp_supp_v2')):
    S, D = ROOT/src, ROOT/dst
    D.mkdir(exist_ok=False)
    shutil.copy(S/'instance_manifest.json', D/'instance_manifest.json')
    c = (S/'common.py').read_text()
    c = c.replace("INST = HERE/'instances'", f"INST = ROOT/'{src}'/'instances'   # amendment: frozen instances, read only\nFROZEN_RUNS = ROOT/'{src}'/'runs'")
    c += f"""

# ---- v2 amendment (Dec 11 2026): final Block LP-Feasible v2 only; other methods are read from the frozen runs
V2_OPT = {cfg!r}
V2_KMUL = {kmul}
def methods(m):
    K = max(1, int(round(V2_KMUL*m)))
    return {{'blf2': ('blf2', K), 'dual2': ('dual2', K)}}
"""
    (D/'common.py').write_text(c)
    j = (S/'job.py').read_text()
    j = j.replace("import blocklpf as BL\n", "import blocklpf as BL\nsys.path.insert(0, str(ROOT/'blocklpf_v2'))\nimport blocklpf_v2 as BL2\nBL2.OPT.update(V2_OPT)\n")
    j = j.replace("if kind in ('blf', 'dual'):", "if kind in ('blf2', 'dual2'):\n    r = BL2.run(data, K=K, pricing='geometric' if kind == 'blf2' else 'dual', reuse=True, limit=LIMIT_S)\n    x = r.pop('x')\n    r.pop('gamma_trace', None)\n    row.update(r)\nelif kind in ('blf', 'dual'):")
    (D/'job.py').write_text(j)
    d = (S/'driver.py').read_text()
    d = re.sub(r"SOURCES = \[.*?\]\n", f"SOURCES = ['{dst}/common.py', '{dst}/job.py', '{dst}/driver.py', 'blocklpf_v2/blocklpf_v2.py', 'blocklpf/blocklpf.py',\n           'code_dec1/benchmark.py', 'code_dec1/supplementary_hybrid.py']\n", d, flags=re.S)
    d = d.replace("'study': '", "'study': 'AMENDMENT v2 (Dec 11 2026): final Block LP-Feasible v2 (blf2) and dual-guided v2 (dual2), options ' + json.dumps(V2_OPT) + ', K = round(' + str(V2_KMUL) + '*m); same instances, limit, accuracy, skip rules, workers as the frozen study, whose other runs are reused. Frozen study: '+'")
    (D/'driver.py').write_text(d)
    s = (S/'summarize.py').read_text()
    s = s.replace("recs = [json.loads(p.read_text()) for p in sorted(RUNS.glob('*.json'))]",
                  "recs = [json.loads(p.read_text()) for p in sorted(RUNS.glob('*.json'))] + \\\n       [json.loads(p.read_text()) for p in sorted(FROZEN_RUNS.glob('*.json'))]")
    s = s.replace("ORDER = ['blf_K1'", "ORDER = ['blf2', 'dual2', 'blf_K1'")
    s = s.replace("LABEL = {", f"LABEL = {{'blf2': 'BLF v2 $K{{=}}{kmul:g}m$', 'dual2': 'Dual v2 $K{{=}}{kmul:g}m$', ")
    s = s.replace("styles = {", "styles = {'blf2': ('C3', '-'), 'dual2': ('C4', '-'), ")
    (D/'summarize.py').write_text(s)
    print('created', D)
