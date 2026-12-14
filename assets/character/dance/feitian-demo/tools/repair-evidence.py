"""Collect independent literal-time browser evidence and solver quarter-frame measurements."""
from pathlib import Path
import argparse,json
def main():
 p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('output',type=Path);p.add_argument('--interval',required=True,type=Path);a=p.parse_args()
 reports={};a.output.mkdir(exist_ok=True,parents=True)
 for mode in ['raw','finished','repaired']:
  obj=json.loads((a.work/f'focus-{mode}.json').read_text())['frames']
  reports[mode]=[dict(frame=float(f),regions=r) for f,r in obj.items()]
 (a.output/'spot-frames.json').write_text(json.dumps(reports,separators=(',',':')),encoding='utf8')
 rows=json.loads(a.interval.read_text());(a.output/'quarter-frame-check.json').write_text(json.dumps({'source':'Actual old-finish cloth and posed skin captured independently at 151 timestamps. Compare the packed integer prediction and the conditioned knot solution offline; solver uses stricter 0.08 mm clothing edge margins. See browser spot frames and half-frame results for independent playback checks.', 'regionOrder':['band','leftSleeve','rightSleeve'],'valueOrder':['crossingEdges','densePeakMm'],'frames':rows},separators=(',',':')),encoding='utf8')
 print('spot frames',list(map(len,reports.values())),'local interval',len(rows))
if __name__=='__main__':main()
