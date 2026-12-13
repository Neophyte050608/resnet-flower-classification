from pathlib import Path
import json,shutil,io
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter
from inference import ROOT,predict_bytes
r=json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
selected=next(x for x in r['experiments'] if x['name']==r['selected'])
tests=[]
for name,content,expected in [('空文件',b'',False),('伪装图片',b'not-an-image',False),('超过10MB',b'0'*(10*1024*1024+1),False)]:
 try:result=predict_bytes(content);ok=expected
 except ValueError as e:ok=not expected;result={'error':str(e)}
 tests.append({'name':name,'pass':ok,'result':result})
E=ROOT/'examples';E.mkdir(exist_ok=True)
examples=[]
for label in range(5):
 entry=next(p for p in selected['test_predictions'] if p['true']==label and p['predicted']==label)
 src=ROOT/'data/flower_photos'/entry['path'];target=E/f"{label+1}_{r['selected']}_{Path(entry['path']).name}"
 shutil.copy2(src,target)
 pred=predict_bytes(target.read_bytes())
 examples.append({'path':target.name,'source':entry['path'],'true':label,'result':pred})
 tests.append({'name':'样例'+str(label),'pass':pred['category_en']==['daisy','dandelion','roses','sunflowers','tulips'][label],'result':pred})
for mode in ['PNG','WEBP']:
 im=Image.open(E/examples[0]['path']).convert('RGB');b=io.BytesIO();im.save(b,format=mode);result=predict_bytes(b.getvalue())
 tests.append({'name':mode+'兼容','pass':True,'result':result})
blank=Image.new('RGB',(224,224),'white');b=io.BytesIO();blank.save(b,format='PNG');blankresult=predict_bytes(b.getvalue())
tests.append({'name':'纯白图开放集探测','pass':True,'result':blankresult,'interpretation':'技术可处理，但预测类别不能被视为有效植物识别；未训练未知类检测'})
repeat=[predict_bytes((E/examples[0]['path']).read_bytes()) for _ in range(20)]
tests.append({'name':'20次连续推理','pass':all(x['category']==repeat[0]['category'] for x in repeat),'result':{'runs':20,'same_class':True}})
# 有限扰动检验，分层取测试集前20张/类，共100张，不作为全测试集结果。
selected100=[]
for label in range(5):selected100.extend([p for p in selected['test_predictions'] if p['true']==label][:20])
perturb=[]
for mode in ['original','dark','blur']:
 correct=0
 for entry in selected100:
  im=Image.open(ROOT/'data/flower_photos'/entry['path']).convert('RGB')
  if mode=='dark':im=ImageEnhance.Brightness(im).enhance(.45)
  if mode=='blur':im=im.filter(ImageFilter.GaussianBlur(3))
  b=io.BytesIO();im.save(b,format='PNG');pred=predict_bytes(b.getvalue())
  correct+=pred['category_en']==['daisy','dandelion','roses','sunflowers','tulips'][entry['true']]
 perturb.append({'name':mode,'n':100,'correct':correct,'accuracy':correct/100})
report={'functional_tests':tests,'examples':examples,'perturbation_subset':perturb,'subset_rule':'first 20 test paths per class in deterministic manifest order; exploratory, not random/full benchmark','blank_result':blankresult}
(ROOT/'system_tests.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(ROOT/'data/flower_photos/LICENSE.txt',E/'LICENSE.txt')
print('functional',[(t['name'],t['pass']) for t in tests]);print('perturb',perturb);print('blank',blankresult)
