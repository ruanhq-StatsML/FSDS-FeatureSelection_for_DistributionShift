"""Capture atomic per-cell files and online SQLite backups without copying live WALs."""
import os,hashlib,sqlite3,json,sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
Z=Path(__file__).resolve().parent;here=Z.parent
dest=Path(sys.argv[1]).resolve()
manifest=[]
with TemporaryDirectory() as td,ZipFile(dest.with_suffix('.tmp'),'w',ZIP_DEFLATED,compresslevel=4) as out:
    for f in sorted(Z.rglob('*')):
        if not f.is_file() or f.name.endswith(('.lock','.tmp','.log','-shm','-wal')) or 'summaries' in f.parts or f.name in ('STOP','PAUSE'):continue
        orig=f
        if f.suffix in ('.sqlite3','.sqlite'):
            tgt=Path(td)/f.name
            with closing(sqlite3.connect('file:'+str(f)+'?mode=ro',uri=True,timeout=60)) as db,closing(sqlite3.connect(tgt)) as cp:
                db.backup(cp);assert cp.execute('PRAGMA quick_check').fetchone()[0]=='ok'
            orig=tgt
        if f.name not in ('collect30.py','freeze.py') and not f.name.endswith(('.json','.jsonl','.npz','.gz','.csv','.sqlite','.sqlite3')):continue
        raw=orig.read_bytes();arc=str(f.relative_to(here.parent))
        manifest.append(hashlib.sha256(raw).hexdigest()+'  '+arc)
        out.writestr(arc,raw)
    out.writestr('NIGHT_SHA256SUMS','\n'.join(manifest)+'\n')
dest.with_suffix('.tmp').replace(dest)
with ZipFile(dest) as z:assert z.testzip() is None
print('Saved',len(manifest),'files',dest.stat().st_size,flush=True)
