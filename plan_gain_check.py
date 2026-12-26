"""检查单笔闭式收益，并在留出的真实重画误差上检验选笔决策。"""
import json
import torch
from PIL import Image
import numpy as np
from plan_model import GainJEPA,features,label_gain,kernels,K,ROOT
from hd_cases import cases,OUT as HD
OUT=ROOT/'results/plan'

@torch.inference_mode()
def check():
    torch.manual_seed(706)
    torch.set_num_threads(5)
    w=kernels('cpu')
    ref=torch.rand(1,3,15,15)
    old=torch.rand_like(ref)
    # 直接试画所有候选，与训练目标闭式解逐一核对。
    col=((ref-old+w*old)*w).sum((2,3),keepdim=True)/w.square().sum((2,3),keepdim=True)
    painted=(1-w)*old+w*col.clamp(0,1)
    error_delta=((ref-old).square()-(ref-painted).square()).sum((1,2,3))
    direct=torch.log1p(1000*error_delta.clamp_min(0)/3)
    deviation=float((label_gain(ref,old,w).flatten()-direct).abs().max())
    assert deviation<.001,deviation
    net=GainJEPA()
    state=torch.load(ROOT/'models/plan/plan.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(state['weights'])
    net.eval()
    ratios=[];random_gain=[]
    for r in cases():
        def load(p):
            return torch.from_numpy(np.asarray(Image.open(p/(r['id']+'.png')).convert('RGB'),dtype='float32')/255).permute(2,0,1)
        # 以第四阶段 5200 笔画面为起点。每张随机选 48 个窗口，不依赖第五阶段输出。
        xy=torch.randint(977,(48,2)).tolist()
        def crops(p):
            im=load(p)
            return torch.stack([im[:,y:y+48,x:x+48] for x,y in xy])
        ref,old=crops(HD/'inputs'),crops(OUT/'fourth/5200')
        truth=label_gain(ref,old,w).flatten(1).expm1()
        predicted=net(features(ref,old))[:,:,7:-7,7:-7].flatten(1)
        idx=predicted.argmax(1,keepdim=True)
        top=truth.amax(1)
        valid=top>.01
        ratios.extend((truth.gather(1,idx).flatten()[valid]/top[valid]).tolist())
        random_gain.extend((truth.mean(1)[valid]/top[valid]).tolist())
    result=dict(windows=384,valid=len(ratios),actions_per_window=K*34*34,
                closed_form_error=deviation,selected_fraction=float(np.mean(ratios)),
                uniform_expected_fraction=float(np.mean(random_gain)))
    (OUT/'gain.json').write_text(json.dumps(result,indent=2))
    print(result)
if __name__=='__main__':check()
