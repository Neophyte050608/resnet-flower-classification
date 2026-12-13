from pathlib import Path
import urllib.request,tarfile
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data';DATA.mkdir(exist_ok=True)
def get(pair):
 url,path=pair
 if path.exists():return
 print('下载：',path.name,flush=True)
 urllib.request.urlretrieve(url,path)
if __name__=='__main__':
 pairs=[('https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz',DATA/'flower_photos.tgz'),('https://download.pytorch.org/models/resnet18-f37072fd.pth',ROOT/'imagenet_resnet18.pth')]
 with ThreadPoolExecutor(2) as pool:list(pool.map(get,pairs))
 with tarfile.open(DATA/'flower_photos.tgz') as archive:archive.extractall(DATA,filter='data')
 print('我的实验数据与预训练参数已准备。')
