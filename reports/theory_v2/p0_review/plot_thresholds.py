"""Plot the paired P2 interaction versus a prespecified clearance cutoff."""
import csv
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/theory_v2/p0_review"))
out = parser.parse_args().output_dir
out.mkdir(parents=True, exist_ok=True)
with (out/'p2_thresholds.csv').open() as f:
    rows=[r for r in csv.DictReader(f) if r['cutoff_L']!='arrival only']
def arr(key): return np.array([float(r[key]) for r in rows])
x=arr('cutoff_L')*100
y=arr('interaction_pp')
lo,hi=arr('lower'),arr('upper')
teal='#00665D'
ink='#12293B'
orange='#A14319'
muted='#496371'
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=8.7)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'pdf.fonttype':3})
fig,ax=plt.subplots(figsize=(6.82,1.52))
fig.subplots_adjust(left=.076,right=.985,top=.81,bottom=.25)
ax.spines[:].set_visible(False)
ax.set(xlim=(-.22,7.72),ylim=(-12,39),xticks=[0,1,2,2.5,3,4,5,6,7,7.5],yticks=[-10,0,10,20,30])
ax.set_xticklabels(['0','1','2','2.5','3','4','5','6','7','7.5'])
ax.tick_params(length=0,pad=3,colors=muted)
ax.set_axisbelow(True)
ax.grid(axis='y',color='#DBE5E8',lw=.55)
ax.axhline(0,color=muted,lw=.8)
ax.fill_between(x,lo,hi,color='#D6EFEB')
ax.plot(x,y,marker='o',markersize=3.9,linewidth=1.4,color=teal)
ax.axvline(2.5,linestyle=':',color=orange,lw=.85)
primary = y[np.isclose(x, 2.5)].item()
ax.scatter([2.5],[primary],color=orange,s=29,edgecolor='white',linewidths=.7,zorder=5)
ax.annotate(f'{primary:.2f}',xy=(2.5,primary),xytext=(-36,6),textcoords='offset points',color=orange,weight='bold',fontsize=8)
fig.text(.011,.889,'两种观测下的投影收益之差（百分点）',color=ink,fontproperties=font)
fig.text(.982,.889,'浅色区域为逐点 95% 探索性区间',ha='right',color=muted,fontproperties=font)
fig.text(.523,.015,'扫掠净空下界的判定阈值（占体长的百分比）',ha='center',color=ink,fontproperties=font)
fig.savefig(out/'p2_thresholds.pdf')
fig.savefig(out/'p2_thresholds.png',dpi=240)
