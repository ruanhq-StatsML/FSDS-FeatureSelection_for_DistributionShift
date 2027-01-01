"""Render the pressure figures from the study's summary tables."""
import base64
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

src=Path(sys.argv[1]) if len(sys.argv)>1 else Path("results")
dst=Path("figures")
dst.mkdir(exist_ok=True)
df = pd.read_csv(src/"contrasts.csv")
by_stock = pd.read_csv(src/"by_stock.csv")
fonts=sorted(Path("/usr/share/fonts").rglob("NotoSansCJK-Regular.ttc"))
if fonts:
    font_manager.fontManager.addfont(str(fonts[0]))
    family=font_manager.FontProperties(fname=str(fonts[0])).get_name()
else:
    family="Noto Sans CJK SC"
plt.rcParams.update({"font.family":family,"axes.unicode_minus":False,
    "font.size":14,"pdf.fonttype":42,"text.color":"#142E43",
    "axes.labelcolor":"#476074","xtick.color":"#476074","ytick.color":"#476074"})
navy,slate,grid,teal,orange,blue="#102D42","#4D6372","#D7E1E4","#00766F","#C85621","#35649C"
tint="#EFF6F6"
ends=[1,5,10,30,60]
labels=["第 1 秒","第 2–5 秒","第 6–10 秒","第 11–30 秒","第 31–60 秒"]
def series(mode,prefix,seq=ends):
    return df.loc[df["mode"]==mode].set_index("metric").loc[[prefix+str(k) for k in seq]]
def new(num,title,sub):
    f=plt.figure(figsize=(13.6,7.9),facecolor="white")
    f.add_artist(Rectangle((0,.98),1,.02,transform=f.transFigure,color=teal,lw=0))
    f.text(.047,.923,"OPTIVER     /     112 只股票      •      订单压力与后续波动",fontsize=12.5,color=teal,weight="bold")
    f.text(.955,.923,f"0{num}   /   03",fontsize=12.5,ha="right",color=slate)
    f.text(.045,.84,title,fontsize=23.3,weight="bold")
    f.text(.047,.785,sub,fontsize=13.2,color=slate)
    return f
def footer(fig,l1,l2):
    fig.add_artist(Rectangle((.045,.119),.91,.0016,transform=fig.transFigure,color=grid,lw=0))
    fig.text(.047,.075,l1,fontsize=11.55,color=slate)
    fig.text(.047,.033,l2,fontsize=11.55,color=slate)
def pairkey(f,x,y,col,t):
    f.text(x,y,"●",color=col,fontsize=14.5,va="center")
    f.text(x+.021,y,t,fontsize=12.8,color=navy,va="center")
def clean(ax):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0,labelsize=11.8,pad=7)
    ax.set_axisbelow(True)
def signed(v):
    return f"{v:+.3f}" if abs(v)>.0005 else "0.000"


def contrast():
    f=new(1,"高压力组多出的波动，主要集中在成交后前 5 秒",
          "38,898 对成交秒  ·  同股、同股数、同 time_id  ·  前 30 秒 WAP 波动率和前秒价差均相差不超过 5%")
    ax=f.add_axes([.207,.225,.51,.435])
    clean(ax)
    cur=series("strict","wap_rate")
    pooled=series("strict:pooled","wap_rate")
    pairkey(f,.048,.717,teal,"每只股票等权")
    pairkey(f,.234,.717,orange,"每对成交等权")
    f.text(.777,.717,"股票等权",fontsize=12.2,ha="center",color=teal)
    f.text(.898,.717,"成交对等权",fontsize=12.2,ha="center",color=orange)
    y=np.arange(5)[::-1]
    ax.set_ylim(-.5,4.5)
    for pos in [0,2,4]:
        ax.axhspan(pos-.46,pos+.46,facecolor="#F5F8F9",zorder=-5)
    ax.set_xlim(-.121,.321)
    ax.set_xticks([-.1,0,.1,.2,.3])
    ax.set_xticklabels(["−0.10","0","+0.10","+0.20","+0.30"])
    ax.grid(axis="x",lw=.8,color=grid)
    ax.axvline(0,color=slate,linewidth=1.3)
    for r,dy,col,colx in [(cur,.13,teal,.777),(pooled,-.13,orange,.898)]:
        v=r["diff"].to_numpy()
        ax.errorbar(v,y+dy,xerr=np.array([v-r.lo.to_numpy(),r.hi.to_numpy()-v]),
                    color=col,fmt="o",ms=7.5,elinewidth=2.25,capsize=4,capthick=1.5)
        for p,val in zip(y,v):
            f.text(colx,.225+.435*(p+.5)/5,signed(val),va="center",ha="center",
                   fontsize=14.5,weight="bold",color=col)
    ax.set_yticks(y,labels)
    ax.tick_params(axis="y",labelsize=13,pad=13)
    ax.set_xlabel("高压力 − 低压力   /   WAP 区间波动率按时长标准化（bp / √秒）",fontsize=12.1,labelpad=8)
    footer(f,"圆点是组间平均差，横线是按 time_id 聚类、对 5 个区间同时校正的 95% 置信区间。横线穿过零表示方向仍不确定。",
           "成交当秒不计入后续波动。每对成交等权时，可配对成交多的股票权重更大。两个估计回答的问题不同。")
    return f


def seconds():
    f=new(2,"逐秒看，前两秒的差异最清楚",
          "严格匹配  ·  每对成交等权  ·  高压力减低压力  ·  阴影和误差线为各自整条路径的 95% 同时置信区间")
    r=series("strict:pooled","wap_sec", range(1,61))
    s=series("strict:pooled","wap_five",range(5,61,5))
    f.text(.048,.703,"A    单秒 WAP 绝对收益差（bp）",fontsize=13.3,weight="bold")
    f.text(.546,.703,"B    每 5 秒单独计算波动差（bp / √秒）",fontsize=13.3,weight="bold")
    ax=f.add_axes([.099,.255,.36,.394])
    clean(ax)
    x=np.arange(1,61)
    ax.fill_between(x,r.lo.to_numpy(),r.hi.to_numpy(),color="#C4E7E1",lw=0,alpha=.88)
    ax.plot(x,r["diff"].to_numpy(),color=teal,lw=1.9)
    ax.scatter(x[:2],r["diff"].to_numpy()[:2],s=44,color=teal,zorder=4,ec="white",lw=.75)
    ax.annotate("第 1 秒  +0.080",xy=(1,.08025),xytext=(11,.098),fontsize=11.6,color=teal,
                arrowprops=dict(arrowstyle="-",color=teal,lw=1.0))
    ax.set_xlim(0,60.8)
    ax.set_ylim(-.085,.13)
    ax.set_xticks([1,10,20,30,40,50,60])
    ax.set_yticks([-.08,-.04,0,.04,.08,.12])
    ax.set_xlabel("成交后的秒数",labelpad=8)
    ax.axhline(0,color=slate,lw=1)
    ax.grid(axis="y",color=grid,lw=.75)
    ax=f.add_axes([.586,.255,.363,.394])
    clean(ax)
    x=np.arange(5,61,5)
    v=s["diff"].to_numpy()
    ax.bar(x,v,color=[orange]+["#A7BAC5"]*11,width=3.25,zorder=2)
    ax.errorbar(x,v,yerr=[v-s.lo.to_numpy(),s.hi.to_numpy()-v],fmt="none",ecolor=navy,elinewidth=1,capsize=3,zorder=3)
    ax.set_xlim(1.7,63.1)
    ax.set_xticks([5,10,20,30,40,50,60])
    ax.set_ylim(-.043,.078)
    ax.set_yticks([-.04,-.02,0,.02,.04,.06])
    ax.grid(axis="y",color=grid,lw=.75)
    ax.axhline(0,color=slate,lw=1)
    ax.text(10,.057,"第 1–5 秒   +0.046",color=orange,fontsize=12,weight="bold")
    ax.set_xlabel("五秒区间的结束秒数",labelpad=8)
    footer(f,"左图逐秒比较绝对收益，60 次比较一起校正，只有第 1、2 秒的区间下界高于零。",
          "右图采用互不重叠的 5 秒区间，12 次比较一起校正，只有第一段下界高于零。后续区间仍可能存在较小差异。")
    return f


def checks():
    f=new(3,"改变配对或价格口径，结论有多稳定？",
          "各时段的标准化波动差（高压力减低压力，bp / √秒）  ·  底色越深，点估计越大  ·  星号表示 95% 同时区间不含零")
    rows=[
        ("WAP  ·  成交对等权", "strict:pooled", "wap"),
        ("WAP  ·  两笔相隔至少 92 秒", "strict_apart:pooled", "wap"),
        ("中间价  ·  成交对等权", "strict:pooled", "mid"),
        ("WAP  ·  股票等权", "strict", "wap"),
        ("WAP  ·  每股至少 50 对", "strict:50","wap"),
        ("中间价  ·  股票等权", "strict","mid")]
    ax=f.add_axes([.045,.245,.91,.5])
    ax.set_xlim(0,100)
    ax.set_ylim(-.05,6.9)
    ax.axis("off")
    edge=40
    dx=(100-edge)/5
    ax.text(0,6.47,"对照口径",color=slate,fontsize=12)
    ax.text(37.5,6.47,"股票 / 对数",color=slate,ha="right",fontsize=12)
    for j,lab in enumerate(labels):
        ax.text(edge+dx*(j+.5),6.47,lab,fontsize=11.6,ha="center",color=slate)
    from matplotlib.colors import to_rgb
    for i,(title,mode,field) in enumerate(rows):
        s=series(mode,field+"_rate")
        y=5-i
        ax.text(0,y+.49,title,va="center",fontsize=12.6,color=navy,weight="bold" if not i else "normal")
        ax.text(37.5,y+.49,f"{s.stocks.iloc[0]} / {s.weight.iloc[0]:,}",va="center",ha="right",fontsize=11.3,color=slate)
        for j,(_,r) in enumerate(s.iterrows()):
            d=r["diff"]
            sat=min(abs(d)/.103,1)**.8
            color=np.array(to_rgb("#F1F5F6"))*(1-sat) + np.array(to_rgb(teal if d>0 else orange))*sat
            x=edge+dx*j
            ax.add_patch(Rectangle((x+.13,y+.025),dx-.26,.94,facecolor=color,lw=0))
            tag=" *" if r.lo>0 or r.hi<0 else ""
            ax.text(x+dx*.5,y+.49,signed(d)+tag,ha="center",va="center",fontsize=12.3,
                    weight="bold" if tag else "normal",color="white" if sat>.69 else navy)
    ax.plot([0,100],[3,3],color=slate,lw=1.15)
    f.text(.047,.18,"前 3 行按成交对等权，后 3 行按股票等权。相隔至少 92 秒的配对，前后观察区间所用的报价不重叠。",fontsize=12.1,color=slate)
    footer(f,"严格匹配均要求历史波动率和价差同档，且两个变量各自相差不超过 5%。各行分别对 5 个区间校正。",
           "相隔至少 92 秒的样本在第 11–30 秒仍有正差，但第 6–10 秒区间含零，无法据此断言差异连续维持 30 秒。")
    return f


def render():
    opts=[(contrast,"01_pressure"),(seconds,"02_path"),(checks,"03_checks")]
    with PdfPages(dst/"Optiver_pressure_112.pdf") as pp:
        for func,slug in opts:
            f=func()
            f.savefig(dst/(slug+".png"),dpi=150)
            pp.savefig(f)
            plt.close(f)
    if "--show" in sys.argv:
        import io
        from PIL import Image
        for _,slug in opts:
            with Image.open(dst/(slug+".png")) as im:
                im=im.convert("RGB")
                im.thumbnail((1500,900),Image.Resampling.LANCZOS)
                buf=io.BytesIO()
                im.quantize(colors=160,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE).save(buf,format="PNG",optimize=True)
            enc=base64.b64encode(buf.getvalue()).decode("ascii")
            print("IMAGE_LEN",slug,len(enc))
            for i in range(0,len(enc),2000):
                print("FIGURE|"+slug+"|"+enc[i:i+2000])
if __name__ == "__main__":
    render()
