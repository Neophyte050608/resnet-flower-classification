from pathlib import Path
import io,json,time
from functools import lru_cache
from PIL import Image,ImageOps,UnidentifiedImageError
import torch
from torch import nn
from torchvision import models,transforms
ROOT=Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def load_model():
 torch.set_num_threads(4)
 checkpoint=torch.load(ROOT/'flower_model.pth',map_location='cpu',weights_only=True)
 backbone=models.resnet18(weights=None);backbone.fc=nn.Identity();backbone.load_state_dict(checkpoint['backbone_state']);backbone.eval()
 head=nn.Linear(512,5) if checkpoint['kind']=='linear' else nn.Sequential(nn.Linear(512,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,5))
 head.load_state_dict(checkpoint['head_state']);head.eval()
 tf=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),transforms.Normalize(checkpoint['mean'],checkpoint['std'])])
 return backbone,head,tf,checkpoint

def predict_bytes(data,threshold=.65):
 if len(data)>10*1024*1024:raise ValueError('图片超过 10 MB，请先压缩。')
 if not data:raise ValueError('图片内容为空。')
 try:
  with Image.open(io.BytesIO(data)) as source:
   if source.format not in {'JPEG','PNG','WEBP'}:raise ValueError('仅支持 JPG、PNG、WEBP 图片。')
   if source.width*source.height>20_000_000:raise ValueError('图片像素过大，请缩小后上传。')
   im=ImageOps.exif_transpose(source).convert('RGB')
 except (UnidentifiedImageError,OSError):raise ValueError('无法读取图片，请检查文件是否损坏。')
 model,head,tf,ckpt=load_model();x=tf(im).unsqueeze(0);t=time.perf_counter()
 with torch.inference_mode():prob=head(model(x)).softmax(1)[0]
 ms=(time.perf_counter()-t)*1000
 values,indices=torch.topk(prob,3);best=int(indices[0]);confidence=float(values[0])
 return {'category':ckpt['classes_zh'][best],'category_en':ckpt['classes'][best],'score':confidence,'status':'低置信度，请人工确认' if confidence<threshold else '候选分类结果','top3':[{'category':ckpt['classes_zh'][int(i)],'score':float(v)} for v,i in zip(values,indices)],'all_scores':{c:float(prob[i]) for i,c in enumerate(ckpt['classes_zh'])},'inference_ms':ms,'model':ckpt['selected_experiment']}
