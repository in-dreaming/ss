"""Carry tested rows only to an independently captured, byte-identical default-release mesh."""
import argparse,hashlib,json
from pathlib import Path
def rd(p):return json.loads(p.read_text(encoding='utf8'))
def sh(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('staged_capture',type=Path);p.add_argument('actual_capture',type=Path);p.add_argument('tested_report',type=Path);p.add_argument('out',type=Path);q=p.parse_args()
    s=rd(q.staged_capture/'meta.json');f=rd(q.actual_capture/'meta.json');r=rd(q.tested_report)
    assert all(s[k]==f[k] for k in set(s)|set(f) if k not in ('manifest','qaQuery')),'Different pose times/topology, skin data or calibration probes; rescan'
    assert s['manifest']==r['sourceSha256'] and sh(Path(__file__).parent/'absolute.py')==r['auditSha256']
    assert s['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']==f['manifest']['../../../body/metahuman_hanfu/hanfu-dancer.glb']
    for name in ('belt.bin','capture.bin'):assert sh(q.staged_capture/name)==sh(q.actual_capture/name),f'Changed {name}; rescan'
    assert r['captureSha256']==sh(q.actual_capture/'capture.bin')
    r['sourceSha256']=f['manifest'];r['validation']={'method':'Two independent browser runs, including actual production defaults. Time grid, topology, skin data, calibration probes, garment/rig bytes, and full belt bytes all match the fully measured staged cache.','measuredCaptureSha256':r['captureSha256'],'productionCaptureSha256':sh(q.actual_capture/'capture.bin'),'testedReportSha256':sh(q.tested_report),'beltSha256':sh(q.actual_capture/'belt.bin')}
    q.out.write_text(json.dumps(r,separators=(',',':')),encoding='utf8'); print(r['samples'],r['captureSha256'])
if __name__=='__main__':main()