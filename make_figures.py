from pathlib import Path
import json,shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent;F=ROOT/'figures';F.mkdir(exist_ok=True)
fonts=[f for f in font_manager.findSystemFonts() if 'SansCJK' in f]
print(fonts[:15])
font=font_manager.FontProperties(fname=fonts[0]) if fonts else font_manager.FontProperties()
plt.rcParams['axes.unicode_minus']=False
r=json.loads((ROOT/'results.json').read_text());sel=next(x for x in r['experiments'] if x['name']==r['selected'])
names=['雏菊','蒲公英','玫瑰','向日葵','郁金香']
def text(ax,x,y,s,**kwargs):ax.text(x,y,s,fontproperties=font,**kwargs)
# five-class examples
st=json.loads((ROOT/'system_tests.json').read_text())
fig,axes=plt.subplots(1,5,figsize=(12,3))
for ax,ex,name in zip(axes,st['examples'],names):
 ax.imshow(Image.open(ROOT/'examples'/ex['path']));ax.axis('off');ax.set_title(name,fontproperties=font,fontsize=14)
fig.tight_layout();fig.savefig(F/'samples.png',dpi=220);plt.close(fig)
# real learning curves
fig,axes=plt.subplots(1,2,figsize=(11,4))
for e in r['experiments']:
 h=e['history'];axes[0].plot([x['epoch'] for x in h],[x['val_accuracy'] for x in h],label=e['name']);axes[1].plot([x['epoch'] for x in h],[x['val_loss'] for x in h],label=e['name'])
for ax,ttl in zip(axes,['验证集准确率','验证集交叉熵损失']):
 ax.set_title(ttl,fontproperties=font);ax.set_xlabel('Epoch');ax.grid(alpha=.25);ax.legend(fontsize=9)
fig.tight_layout();fig.savefig(F/'curves.png',dpi=220);plt.close(fig)
# confusion
cm=np.array(sel['confusion_matrix']);fig,ax=plt.subplots(figsize=(6.8,5.2));ax.imshow(cm,cmap='Blues')
ax.set_xticks(range(5),names,fontproperties=font);ax.set_yticks(range(5),names,fontproperties=font);ax.set_xlabel('预测类别',fontproperties=font);ax.set_ylabel('真实类别',fontproperties=font)
for i in range(5):
 for j in range(5):text(ax,j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>65 else 'black',fontsize=13)
ax.set_title('C 组测试集混淆矩阵（551 张）',fontproperties=font);fig.tight_layout();fig.savefig(F/'confusion.png',dpi=220);plt.close(fig)
# errors chosen first high confidence not sorted to cherry pick
errors=[p for p in sel['test_predictions'] if p['true']!=p['predicted']][:6]
fig,axes=plt.subplots(2,3,figsize=(10,6))
for ax,p in zip(axes.flat,errors):
 ax.imshow(Image.open(ROOT/'data/flower_photos'/p['path']));ax.axis('off');ax.set_title(f"真实：{names[p['true']]} / 预测：{names[p['predicted']]}\n分数：{max(p['probabilities'])*100:.1f}%",fontproperties=font,fontsize=11)
fig.tight_layout();fig.savefig(F/'errors.png',dpi=200);plt.close(fig)
# factual engineering flow diagram
fig,ax=plt.subplots(figsize=(11,4));ax.set(xlim=(0,11),ylim=(0,4));ax.axis('off')
boxes=[(.2,2.5,2,'图片读取与检查'),(3,2.5,2,'RGB与统一预处理'),(6,2.5,2,'ResNet-18主干'),(8.8,2.5,2,'512维特征'),(8.8,.5,2,'五类分类头'),(5.7,.5,2.2,'Top-3与低分提示'),(2.2,.5,2.2,'界面展示与结果导出')]
for x,y,w,s in boxes:
 ax.add_patch(plt.Rectangle((x,y),w,.8,facecolor='#eef2f7',edgecolor='#293f58',linewidth=1.5));text(ax,x+w/2,y+.4,s,ha='center',va='center',fontsize=12)
for a,b in [((2.2,2.9),(3,2.9)),((5,2.9),(6,2.9)),((8,2.9),(8.8,2.9)),((9.8,2.5),(9.8,1.3)),((8.8,.9),(7.9,.9)),((5.7,.9),(4.4,.9))]:ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.8,color='#293f58'))
text(ax,5.4,1.85,'我冻结主干参数并缓存特征，仅训练分类头',ha='center',va='center',fontsize=12)
fig.tight_layout();fig.savefig(F/'architecture.png',dpi=220);plt.close(fig)
# residual block verified original equation
fig,ax=plt.subplots(figsize=(8.5,3.5));ax.set(xlim=(0,8.5),ylim=(0,3.5));ax.axis('off')
for x,s in [(1.7,'3×3卷积 + BN + ReLU'),(4.2,'3×3卷积 + BN')]:
 ax.add_patch(plt.Rectangle((x,1.3),2.1,.8,facecolor='#eef2f7',edgecolor='#293f58'));text(ax,x+1.05,1.7,s,ha='center',va='center',fontsize=10)
text(ax,.6,1.7,'输入 x',ha='center',va='center');text(ax,7.55,1.7,'ReLU\n输出',ha='center',va='center');text(ax,6.85,1.7,'+',ha='center',va='center',fontsize=20)
for a,b in [((.95,1.7),(1.7,1.7)),((3.8,1.7),(4.2,1.7)),((6.3,1.7),(6.65,1.7)),((7.05,1.7),(7.2,1.7))]:ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.7))
ax.plot([1.1,1.1,6.85,6.85],[1.7,2.9,2.9,2.05],color='#293f58',lw=1.6);ax.annotate('',xy=(6.85,1.9),xytext=(6.85,2.2),arrowprops=dict(arrowstyle='->',lw=1.6));text(ax,4,3.1,'恒等捷径；尺寸变化时使用投影对齐',ha='center',va='center',fontsize=12)
text(ax,4.1,.6,'输出为 ReLU(F(x) + S(x))，相同尺寸时 S(x) = x',ha='center',fontsize=12)
fig.tight_layout();fig.savefig(F/'residual.png',dpi=220);plt.close(fig)
print('figures ready')
