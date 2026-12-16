"""Export a completed rollout or restore it into an empty V8 run directory."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent/'v8'
SNAP=ROOT/'handoff'


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def export(step):
    training=ROOT/'training'
    model=training/f'step_{step}.zip'
    with ZipFile(model) as z:
        if json.loads(z.read('data'))['num_timesteps']!=step:
            raise ValueError('Wrong checkpoint')
    SNAP.mkdir(exist_ok=False)
    target=SNAP/'training'
    target.mkdir()
    failures=SNAP/'failures'
    failures.mkdir()
    for n in range(25000,step+1,25000):
        shutil.copy2(training/f'step_{n}.zip',target)
    with (training/'episodes.csv').open() as f:
        head,*rows=csv.reader(f)
    rows=[row for row in rows if row and int(row[0])<=step]
    with (target/'episodes.csv').open('w',newline='') as f:
        csv.writer(f).writerows([head,*rows])
    with (target/'history.jsonl').open('w') as f:
        for line in (training/'history.jsonl').read_text().splitlines():
            row=json.loads(line)
            if row['step']>step:
                break
            f.write(line+'\n')
            if 'failure' in row:
                for ext in ('.json','.npy'):
                    shutil.copy2(ROOT/'failures'/(row['failure']+ext),failures)
    files={p.relative_to(SNAP).as_posix():sha(p) for p in SNAP.rglob('*') if p.is_file()}
    (SNAP/'manifest.json').write_text(json.dumps(dict(step=step,files=files),indent=2))


def restore():
    info=json.loads((SNAP/'manifest.json').read_text())
    for name,digest in info['files'].items():
        if sha(SNAP/name)!=digest:
            raise ValueError('Snapshot checksum mismatch '+name)
    for name in ('training','failures','evaluation'):
        folder=ROOT/name
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit('Local V8 state already present. No files changed. Use Studio to resume.')
    if not (ROOT.parent/'meshes').is_dir():
        raise SystemExit('Extract the official CAD first. See CODEX_HANDOFF.md.')
    for name in ('training','failures'):
        shutil.copytree(SNAP/name,ROOT/name,dirs_exist_ok=True)
    run=ROOT/'training'
    step=info['step']
    shutil.copy2(run/f'step_{step}.zip',run/'latest.zip')
    with (run/'episodes.csv').open() as f:
        rows=list(csv.DictReader(f))
    status=dict(step=step,saved=step,total=500000,state='paused',episodes=len(rows),
                wins=sum(row['outcome']=='pass' for row in rows),time=0,mean_reward=0)
    (run/'status.json').write_text(json.dumps(status))
    print('Restored',step,'V8 steps. Open Studio and click Train V8 to continue.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--export',type=int)
    args=parser.parse_args()
    if args.export:
        export(args.export)
    else:
        restore()
