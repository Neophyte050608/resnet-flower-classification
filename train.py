from pathlib import Path
import json,time,random,hashlib,platform,copy,sys
import numpy as np
from PIL import Image,ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader,TensorDataset
from torchvision import models,transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
ROOT=Path(__file__).resolve().parent
CLASSES=['daisy','dandelion','roses','sunflowers','tulips']
ZH=['雏菊','蒲公英','玫瑰','向日葵','郁金香']
MEAN=[.485,.456,.406];STD=[.229,.224,.225]
TF=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
def seed(s=42):
 random.seed(s);np.random.seed(s);torch.manual_seed(s)
def backbone():
 m=models.resnet18(weights=None)
 m.load_state_dict(torch.load(ROOT/'imagenet_resnet18.pth',map_location='cpu',weights_only=True))
 m.fc=nn.Identity()
 m.eval()
 for p in m.parameters():p.requires_grad=False
 return m
class Images(Dataset):
 def __init__(self,items,flip=False):self.items=items;self.flip=flip
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  im=Image.open(ROOT/'data/flower_photos'/self.items[i]['path']).convert('RGB')
  if self.flip:im=ImageOps.mirror(im)
  return TF(im),self.items[i]['label']
def extract(m,items,flip=False):
 loader=DataLoader(Images(items,flip),batch_size=32,shuffle=False,num_workers=2)
 chunks=[];t=time.perf_counter()
 with torch.inference_mode():
  for k,(x,y) in enumerate(loader):
   chunks.append(m(x))
   if k%20==0:print('extract',flip,k,len(loader),round(time.perf_counter()-t,1),flush=True)
 return torch.cat(chunks)
def split_data():
 base=ROOT/'data/flower_photos';items=[];seen={};duplicates=[];invalid=[]
 for c,label in zip(CLASSES,range(5)):
  for f in sorted((base/c).glob('*.jpg')):
   try:
    with Image.open(f) as im:im.verify()
   except Exception as e:invalid.append(str(f));continue
   h=hashlib.sha256(f.read_bytes()).hexdigest()
   if h in seen:duplicates.append({'path':str(f.relative_to(base)),'same_as':seen[h]});continue
   rel=str(f.relative_to(base));seen[h]=rel
   items.append({'path':rel,'label':label,'sha256':h,'group':c+'/'+f.stem.split('_')[0]})
 groups=sorted(set(x['group'] for x in items)); labels=[CLASSES.index(g.split('/')[0]) for g in groups]
 tr,rest=train_test_split(groups,test_size=.30,random_state=42,stratify=labels)
 va,te=train_test_split(rest,test_size=.50,random_state=42,stratify=[CLASSES.index(g.split('/')[0]) for g in rest])
 mapping={g:'train' for g in tr}|{g:'val' for g in va}|{g:'test' for g in te}
 for x in items:x['split']=mapping[x['group']]
 manifest={'seed':42,'classes':CLASSES,'classes_zh':ZH,'items':items,'duplicates_removed':duplicates,'invalid':invalid,'group_rule':'class/Flickr filename first token; exact SHA256 dedup before split','counts':{s:[sum(x['split']==s and x['label']==i for x in items) for i in range(5)] for s in ['train','val','test']}}
 (ROOT/'split_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return manifest

def train_head(name,X,Y,Xv,Yv,kind='linear',lr=.001,epochs=50):
 seed();head=nn.Linear(512,5) if kind=='linear' else nn.Sequential(nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,5))
 opt=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.0001)
 loader=DataLoader(TensorDataset(X,Y),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42))
 crit=nn.CrossEntropyLoss();hist=[];best=(-1,float('inf'));state=None;bestep=0;t=time.perf_counter()
 for epoch in range(epochs):
  head.train();loss_sum=0;correct=0
  for x,y in loader:
   opt.zero_grad();z=head(x);loss=crit(z,y);loss.backward();opt.step()
   loss_sum+=loss.item()*len(y);correct+=(z.argmax(1)==y).sum().item()
  head.eval()
  with torch.inference_mode():
   zv=head(Xv);vl=crit(zv,Yv).item();acc=(zv.argmax(1)==Yv).float().mean().item()
  hist.append({'epoch':epoch+1,'train_loss':loss_sum/len(Y),'train_accuracy':correct/len(Y),'val_loss':vl,'val_accuracy':acc})
  if acc>best[0] or (abs(acc-best[0])<1e-8 and vl<best[1]):best=(acc,vl);state=copy.deepcopy(head.state_dict());bestep=epoch+1
 head.load_state_dict(state);head.eval()
 result={'name':name,'kind':kind,'lr':lr,'epochs':epochs,'best_epoch':bestep,'val_accuracy':best[0],'val_loss':best[1],'history':hist,'head_train_seconds':time.perf_counter()-t,'train_features':len(Y),'trainable_parameters':sum(p.numel() for p in head.parameters())}
 torch.save({'head_state':state,'kind':kind,'classes':CLASSES,'classes_zh':ZH},ROOT/f'{name}_head.pth')
 return head,result

def main():
 torch.set_num_threads(4);seed();start=time.perf_counter();manifest=split_data();items=manifest['items'];print(manifest['counts'],flush=True)
 m=backbone();feature_path=ROOT/'features.pt'
 if feature_path.exists():features=torch.load(feature_path,weights_only=True)
 else:
  features=extract(m,items);torch.save(features,feature_path)
 idx={s:[i for i,x in enumerate(items) if x['split']==s] for s in ['train','val','test']}
 X={s:features[idx[s]] for s in idx};Y={s:torch.tensor([items[i]['label'] for i in idx[s]]) for s in idx}
 flip_path=ROOT/'flip_features.pt'
 if flip_path.exists():flip=torch.load(flip_path,weights_only=True)
 else:
  flip=extract(m,[items[i] for i in idx['train']],True);torch.save(flip,flip_path)
 heads=[];results=[]
 for name,aug,kind in [('A_linear',False,'linear'),('B_flip_linear',True,'linear'),('C_flip_mlp',True,'mlp')]:
  xt=torch.cat([X['train'],flip]) if aug else X['train'];yt=Y['train'].repeat(2) if aug else Y['train']
  head,r=train_head(name,xt,yt,X['val'],Y['val'],kind=kind);r['augmentation']='center+horizontal_flip' if aug else 'center_only';heads.append(head);results.append(r)
 besti=max(range(3),key=lambda i:(results[i]['val_accuracy'],-results[i]['val_loss']))
 for head,r in zip(heads,results):
  with torch.inference_mode():z=head(X['test']);prob=z.softmax(1);pred=z.argmax(1)
  r['test_accuracy']=accuracy_score(Y['test'].numpy(),pred.numpy());r['confusion_matrix']=confusion_matrix(Y['test'].numpy(),pred.numpy(),labels=range(5)).tolist();r['classification_report']=classification_report(Y['test'].numpy(),pred.numpy(),target_names=CLASSES,output_dict=True,zero_division=0)
  r['test_predictions']=[{'path':items[i]['path'],'true':int(Y['test'][k]),'predicted':int(pred[k]),'probabilities':prob[k].tolist()} for k,i in enumerate(idx['test'])]
 selected=results[besti];head=heads[besti]
 torch.save({'backbone_state':m.state_dict(),'head_state':head.state_dict(),'kind':selected['kind'],'classes':CLASSES,'classes_zh':ZH,'selected_experiment':selected['name'],'mean':MEAN,'std':STD,'image_size':224},ROOT/'flower_model.pth')
 timings=[];sample=TF(Image.open(ROOT/'data/flower_photos'/items[idx['test'][0]]['path']).convert('RGB')).unsqueeze(0)
 with torch.inference_mode():
  for _ in range(5):head(m(sample))
  for _ in range(30):
   t=time.perf_counter();head(m(sample));timings.append((time.perf_counter()-t)*1000)
 report={'environment':{'python':sys.version.split()[0],'torch':torch.__version__,'torchvision':__import__('torchvision').__version__,'platform':platform.platform(),'device':'CPU','threads':4},'selection_rule':'validation accuracy descending, then validation loss ascending; test never used to select','selected':selected['name'],'counts':manifest['counts'],'total_images':len(items),'duplicates_removed':len(manifest['duplicates_removed']),'invalid_images':len(manifest['invalid']),'feature_extraction_and_training_seconds':time.perf_counter()-start,'inference_ms':{'median':float(np.median(timings)),'p95':float(np.percentile(timings,95)),'samples':30,'warmup':5,'includes':'backbone+head only, excludes decode/transform/network'},'experiments':results}
 (ROOT/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k!='experiments'},ensure_ascii=False),flush=True)
 print([(r['name'],r['val_accuracy'],r['test_accuracy']) for r in results],flush=True)
if __name__=='__main__':main()
