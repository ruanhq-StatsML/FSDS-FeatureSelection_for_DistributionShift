"""Unperturbed expert probabilities, columns text / vision / audio. No Y.

Source: Multimodal_Attribution_v1_Replay.zip, 2026-12-27 Beijing.
The source caches are test predictions. CH-SIMS test rows share some videos
with expert training. Group labels are recoded within panel. No expert refit.
"""
import io
import csv
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
MEMBERS = dict(MOSI='mosi', MOSEI='mosei_spread', CH_SIMS='sims', MELD='meld')
PANELS = tuple(MEMBERS)

def load(name, return_groups=False):
    """Return P (n,3), optionally paired with integer video/dialogue IDs."""
    if name not in MEMBERS:
        raise ValueError(f'Use one of {PANELS}')
    with np.load(HERE/'multimodal.npz', allow_pickle=False) as z:
        return (z[name],z[name+'_groups']) if return_groups else z[name]

def build(source):
    """Regenerate from the original archive without labels, ids or utterance text."""
    outputs,meta={},[]
    with ZipFile(source) as z:
        for name,stem in MEMBERS.items():
            member=f'Multimodal_Attribution_v1/core/data/{stem}.npz'
            with np.load(io.BytesIO(z.read(member)),allow_pickle=False) as d:
                x=d['P']
                groups=d['groups' if 'groups' in d.files else 'group']
            codes,labels=np.unique(groups,return_inverse=True)
            assert x.shape==(len(groups),3) and np.isfinite(x).all()
            assert x.min()>=0 and x.max()<=1
            outputs[name]=x
            outputs[name+'_groups']=labels.astype('int32')
            meta.append(dict(panel=name,rows=len(x),p=3,groups=len(codes),order='text, visual, audio',
                expert_target='negative sentiment' if name=='MELD' else 'positive sentiment',
                original_split='test',caveat='some videos shared with expert training' if name=='CH_SIMS' else '',
                preparation='unmodified P, no Y, groups recoded by sorted unique IDs',
                archive=Path(source).name,member=member,p_matrix_sha256=hashlib.sha256(x.tobytes()).hexdigest()))
    np.savez_compressed(HERE/'multimodal.npz',**outputs)
    with (HERE/'multimodal_sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=tuple(meta[0]))
        out.writeheader()
        out.writerows(meta)
    for k in MEMBERS:
        x,g=load(k,True)
        assert np.array_equal(x,outputs[k])
        assert np.array_equal(g,outputs[k+'_groups'])

if __name__=='__main__':
    import sys
    build(sys.argv[1] if len(sys.argv)>1 else HERE/'in'/'Multimodal_Attribution_v1_Replay.zip')
