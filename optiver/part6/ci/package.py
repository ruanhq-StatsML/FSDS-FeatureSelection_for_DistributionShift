"""Assemble an offline source tree and the accompanying model card."""
from pathlib import Path
import shutil,sys,json,hashlib,zipfile,base64,io
from PIL import Image
from importlib import metadata
from optiver_attribution import __version__

src=Path("optiver/part6")
root=Path("release")
root.mkdir(exist_ok=True)
results=Path("results")
dst=root/"optiver-window-attribution"
dst.mkdir(exist_ok=True)
for rel in ["README.md","pyproject.toml",".gitignore","requirements-replay.txt"]:
    shutil.copy2(src/rel,dst/rel)
for rel in ["src","tests",".github","examples"]:
    shutil.copytree(src/rel,dst/rel,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__","*.egg-info","*.pyc",".pytest_cache"))
shutil.copytree(results/"figures",dst/"figures",dirs_exist_ok=True)
shutil.copytree("dist",root/"dist",dirs_exist_ok=True)
(dst/"reference").mkdir(exist_ok=True)
for rel in ["cfperm.csv","fsds.csv","paired_metrics.json","vimp_donors.csv","importance_all.csv"]:
    shutil.copy2(results/rel,dst/"reference"/rel)
for name in ["early","late","clean200","posted"]:
    shutil.copy2(results/name/"metrics.json",dst/"reference"/f"{name}.json")
shutil.copy2("data/audit.json",dst/"reference"/"inputs.json")
shutil.copy2("data/time_split.csv",dst/"reference"/"time_split.csv")
shutil.copytree(results,root/"run",dirs_exist_ok=True)
for f in sorted((dst/"figures").glob("*.png")):
    with Image.open(f) as im:
        im=im.convert("RGB")
        im.thumbnail((1300,750),Image.Resampling.LANCZOS)
        buf=io.BytesIO()
        im.quantize(colors=160,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE).save(buf,format="PNG",optimize=True)
    enc=base64.b64encode(buf.getvalue()).decode("ascii")
    print("SIZE7",f.stem,len(enc))
    for i in range(0,len(enc),2000):
        print("PNG7|"+f.stem+"|"+enc[i:i+2000])
for f in (root/"dist").glob("*.whl"):
    enc=base64.b64encode(f.read_bytes()).decode("ascii")
    print("SIZE7",f.name,len(enc))
    for i in range(0,len(enc),2000):
        print("PNG7|"+f.name+"|"+enc[i:i+2000])
for f in sorted((dst/"src"/"optiver_attribution").glob("*.py")):
    for line in f.read_text().splitlines():
        print("CLEAN7|"+f.name+"|"+line)
shutil.make_archive(str(root/"optiver-window-attribution-source"),"zip",dst)
with (root/"sha256sums.txt").open("w") as f:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name=="sha256sums.txt":
            continue
        f.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root)}\n")
print("BUNDLE7",__version__,len(list(root.rglob("*"))))
