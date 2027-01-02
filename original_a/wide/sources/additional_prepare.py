"""Recreate additional.npz and additional_manifest.csv.

Usage: python additional_prepare.py DIRECTORY_WITH_ZIP_AND_CSV
ChronoBerg pools use only training and warmup years from OnlineRFPerm.
The EEC CSV has no designated holdout. The JoE paper lists descriptor
families, so this extractor implements an explicit new version of them.
"""
import csv, hashlib, io, re, string, sys, zipfile
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
out = Path(__file__).resolve().parent
arr, meta = {}, []
def check(name,digest):
    raw=(root/name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError(name)
    return raw

def save(name,cluster,x,source,sha,subset,features,excluded):
    x=np.asarray(x,dtype=np.float64,order='C')
    assert np.isfinite(x).all()
    assert x.std(0).min()>1e-10
    z=np.ascontiguousarray((x-x.mean(0))/x.std(0),dtype='<f4')
    arr[name]=z
    meta.append(dict(dataset=name,cluster=cluster,pool_n=len(z),p=z.shape[1],
        unique_rows=len(np.unique(z,axis=0)),source=source,sha256_source=sha,
        subset=subset,features=features,excluded=excluded,
        sha256_float32=hashlib.sha256(z.tobytes()).hexdigest()))
    print(name,z.shape)

src='OnlineRFPerm_ChronoBerg.zip'
sha='5777754df2dd54d3ee40b789be9e40a3f37064d39b81a568d7bde9c10f4ee12b'
with zipfile.ZipFile(io.BytesIO(check(src,sha))) as z:
    for enc,dim,suffix in [('Gemma',768,'Emb_gemma'),('Leaf',384,'MongoDB_Leaf')]:
        x=[]
        for yr in (1761,1762,1763):
            member=f'annual_input/year_{yr}_sentence_chronoberg_processed_{suffix}_embedding2.npy'
            v=np.load(io.BytesIO(z.read(member)),allow_pickle=False)
            assert v.shape==(200,dim)
            x.append(v)
        save('ChronoFull_'+enc,'Chrono',np.vstack(x),src,sha,
             '1761-1762 train and 1763 warmup only, 200 rows each',
             f'original embedding coordinates 1-{dim} (OnlineRFPerm row-index protocol)',
             'all monitoring years 1764 onward, calendar year and row index')

src='Equity-Evaluation-Corpus.csv'
sha='c05dfdcc536751d301c7afe288399ce951cff9aedfc3ea950965dc2fdb7936ac'
def describe(s):
    words=re.findall(r"[a-z]+",s.lower())
    lens=np.asarray(list(map(len,words)))
    assert len(lens)
    return dict(characters=len(s),words=len(words),mean_word_length=lens.mean(),
        longest_word=lens.max(),shortest_word=lens.min(),word_length_sd=lens.std(),
        lexical_diversity=len(set(words))/len(words),capital_letters=sum(c.isupper() for c in s),
        capital_rate=sum(c.isupper() for c in s)/len(s),
        punctuation=sum(c in string.punctuation for c in s),
        vowels=sum(c in 'aeiou' for c in s.lower()),distinct_letters=len({c for c in s.lower() if c.isalpha()}))
d=[describe(r['Sentence']) for r in csv.DictReader(io.StringIO(check(src,sha).decode('utf8')))]
assert len(d)==8640
xs=np.array([list(t.values()) for t in d])
use=xs.std(axis=0)>1e-10
save('EEC_text','EEC',xs[:,use],src,sha,
     'all sentences, no holdout declared, new JoE-style descriptors',
     '|'.join(np.array(list(d[0]))[use]),'all fields except Sentence and any constant descriptors')
np.savez_compressed(out/'additional.npz',**arr)
with (out/'additional_manifest.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=meta[0].keys());w.writeheader();w.writerows(meta)
