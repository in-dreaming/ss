"""Plot the reproduced upstream cape and the ss pipeline ablation."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
P=Path(__file__).resolve().parent
f=Path('C:/Windows/Fonts/msyh.ttc')
if f.exists():font_manager.fontManager.addfont(str(f));plt.rcParams['font.family']=font_manager.FontProperties(fname=f).get_name()
plt.rcParams['axes.unicode_minus']=False
read=lambda n:json.loads((P/n).read_text(encoding='utf-8-sig'))
fig,axes=plt.subplots(1,2,figsize=(12.3,4.5));fig.patch.set_facecolor('#f6f6f1')
for a in axes:
 a.set_facecolor('#f6f6f1');a.spines[['top','right']].set_visible(False);a.grid(axis='y',color='#dce3db',linewidth=.65);a.set_axisbelow(True)
j=read('official-cape-result.json');a=axes[0];t=np.arange(1,181)/60
for side,leg,col in [('left','左小腿','#16736e'),('right','右小腿','#97662a')]:
 y=[v['sides'][side]['visibleShinSurfaceGapEstimateMm'] for v in j['samples']];a.plot(t,y,color=col,label=leg,lw=2);ii=np.argmin(y);a.scatter(t[ii],y[ii],c=col,s=20,zorder=3);a.annotate(f'{y[ii]:.1f}',(t[ii],y[ii]),xytext=(4,6),textcoords='offset points',color=col)
a.set(xlabel='默认步态时间（秒）',ylabel='可见小腿至披风的最小间隙（毫米）',title='官方 Three.js 披风 · 全部显示三角面');a.set_ylim(bottom=0);a.legend(frameon=False)
a=axes[1];st=['guide','drive','gpu','afterRadial','afterLengths'];xx=np.arange(len(st))
for n,col,offset,label in [('stage-default.json','#16736e',-.16,'2 子步'),('stage-sub10.json','#ba7847',.16,'10 子步')]:
 r=next(r for r in read(n)['rows'] if r['f']==578);vals=[r['parts'][s]['l calf']['render']['surfaceMinMm'] for s in st];a.bar(xx+offset,vals,.3,color=col,label=label);a.text(2+offset,vals[2]+(1 if vals[2]>0 else -5),f'{vals[2]:.1f}',ha='center',fontsize=9,color=col)
a.axhline(0,color='#333',lw=.8);a.set_xticks(xx,['原导引','包覆导引','GPU 输出','CPU 包覆','长度修正']);a.set(ylabel='裙面至左侧碰撞胶囊的间距（毫米）',title='《飞天》第 579 帧 · 负值表示穿入');a.legend(frameon=False,loc='upper right',ncol=2)
fig.tight_layout(pad=1.5);fig.savefig(P/'comparison.png',dpi=160,bbox_inches='tight')
