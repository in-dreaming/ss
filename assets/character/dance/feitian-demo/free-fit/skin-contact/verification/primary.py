"""Run the established thigh/arm, deformation, motion and belt checks on a calf repair."""
import argparse,json,hashlib,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('before',type=Path);p.add_argument('after',type=Path);p.add_argument('report',type=Path);p.add_argument('difference',type=Path);p.add_argument('--workers',type=int,default=8);p.add_argument('--verified-report',type=Path);q=p.parse_args()
    src=ROOT/'slit-repair/verification/delta.py';base=HERE.parent/'baseline/verification/contact.json'
    subprocess.run([sys.executable,'-B',str(src),str(q.before),str(q.after),str(base),str(q.report),str(q.difference),'--workers',str(q.workers)]+(['--verified-report',str(q.verified_report),'--verified-capture',str(q.after)] if q.verified_report else []),check=True)
    doc=json.loads(q.report.read_text(encoding='utf8'))
    for name in ('gather.cjs','primary.py'):doc['auditSha256']['../skin-contact/verification/'+name]=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    q.report.write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
if __name__=='__main__':main()