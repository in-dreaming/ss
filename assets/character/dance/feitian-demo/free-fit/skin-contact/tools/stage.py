"""Pack a candidate for the regular player and write Playwright URL overrides for validation before publishing."""
import argparse,json,os
from pathlib import Path
from pack import run,root,here
def stage(src,capture,dest,player,scale,receipt):
 run(src,capture,dest,scale,receipt)
 files={'player.mjs':player,**{'skin-contact/'+n:dest/n for n in ['cache.json','displacements.bin']},'skin-contact/playback.mjs':here/'playback.mjs'}
 assert all(p.exists() for p in files.values());(dest/'routes.json').write_text(json.dumps({k:str(v.resolve()) for k,v in files.items()},indent=2),encoding='utf8')
if __name__=='__main__':
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('input',type=Path);a.add_argument('capture',type=Path);a.add_argument('dest',type=Path);a.add_argument('--player',type=Path,default=root/'player.mjs');a.add_argument('--scale',type=float,default=.0001);a.add_argument('--receipt',type=Path);q=a.parse_args();stage(q.input,q.capture,q.dest,q.player,q.scale,q.receipt)
