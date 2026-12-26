"""附加对照。使用同一个 1024 解码器和 42000 笔，替换为第三阶段的全卷积预测器。"""
import json
import torch
import numpy as np
from PIL import Image
from hd_cases import OUT,ROOT,cases,render
from hd_infer import prepare_hd,compose_hd
from photo_model import PhotoJEPA
from train_photo import avg
from eval_hd import metrics

@torch.inference_mode()
def run():
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=PhotoJEPA()
    net.load_state_dict(torch.load(ROOT/'models/photo/photo.pt',map_location='cpu',weights_only=True)['weights'])
    net.to(device,memory_format=torch.channels_last).eval()
    out=OUT/'adapted'
    out.mkdir(exist_ok=True)
    rows=[]
    for r in cases():
        key=r['id']
        src=OUT/'inputs'/(key+'.png')
        rgb=prepare_hd(src)
        y=net(torch.from_numpy(1-rgb/255).permute(2,0,1)[None].to(device))
        assert y.shape==(1,12,1024,1024)
        # 第三阶段只有十二通道。额外四通道通过旧输出近似，未引入第四阶段权重。
        structure=avg((y[:,1:3]*2-1)*y[:,:1],7)/(.02+avg(y[:,:1],7))
        coherence=torch.linalg.vector_norm(structure,dim=1,keepdim=True).clamp(0,1)
        soft=(1-avg(y[:,11:12],5)).square()*(1-.7*coherence)
        fields=torch.cat([y,(structure+1)/2,coherence,soft],1)[0].cpu().numpy()
        doc=compose_hd(rgb,fields,42000)
        dst=out/(key+'.png')
        dst.write_bytes(render(doc))
        row=dict(id=key,**metrics(Image.open(src).convert('RGB'),Image.open(dst).convert('RGB')))
        print(row,flush=True)
        rows.append(row)
    summary={k:round(float(np.mean([r[k] for r in rows])),6) for k in rows[0] if k!='id'}
    print(summary)
    (OUT/'control.json').write_text(json.dumps(dict(mean=summary,images=rows),indent=2),'utf8')
if __name__=='__main__':run()
