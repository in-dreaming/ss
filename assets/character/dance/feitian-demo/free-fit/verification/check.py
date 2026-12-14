"""Verify that this report still describes the local assets and the complete dance."""
import argparse,hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('report',type=Path,nargs='?',default=base/'contact.json')
ap.add_argument('--expect-clear-turn',action='store_true',help='Regression test for contacts and 270-degree wrap warnings in the requested turn')
ap.add_argument('--source-overlay',type=Path,help='Use frozen source files for checking a historical publication, falling back to unchanged repository files.');a=ap.parse_args();r=json.loads(a.report.read_text(encoding='utf-8'));S=r['summary']
for file,old in r['sourceSha256'].items():
 p=base.parent/file
 if a.source_overlay and not file.startswith('..') and (a.source_overlay/file).is_file():p=a.source_overlay/file
 if hashlib.sha256(p.read_bytes()).hexdigest()!=old:raise SystemExit('Report is stale for '+file)
for name,old in r['auditSha256'].items():
 if hashlib.sha256((base/name).read_bytes()).hexdigest()!=old:raise SystemExit('Audit implementation changed since capture: '+name)
assert r['skinTriangles']==108820 and r['clipFrames']==745
assert len(r['frames'])==1513 and S['turn']['sampleCount']==46 and S['full']['sampleCount']==745 and S['midpoints']['sampleCount']==744
for k in ('ribbonArm','skirtThigh'):
 s=S['turn'][k]
 print(k,'turn',s['anyContactSamples'],'contacts,',s['maxDepthMm'],'mm at render vertices;',S['full'][k]['anyContactSamples'],'native poses with any contact')
 if a.expect_clear_turn and s['anyContactSamples']:raise SystemExit('Contact regression in turn: '+k)
if a.expect_clear_turn and S['turn']['ribbonArm']['samplesWrap270']:raise SystemExit('Close-wrap regression')
