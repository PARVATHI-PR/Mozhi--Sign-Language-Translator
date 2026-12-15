"""Standalone local inference for the validation-selected checkpoint; no Mozhi integration."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from models import CNNBiGRUCTC
from metrics import greedy_decode,prefix_beam_decode

def resample(x,n=48):
 if len(x)==1:return np.repeat(x,n,axis=0).astype(np.float32)
 old=np.linspace(0,1,len(x));new=np.linspace(0,1,n)
 return np.stack([np.interp(new,old,x[:,j]) for j in range(x.shape[1])],axis=1).astype(np.float32)

def main():
 p=argparse.ArgumentParser();p.add_argument('--features',required=True,help='NumPy array [T,258] from the audited hand+pose extractor');p.add_argument('--checkpoint',default='checkpoints/best_validation_candidate.pt');a=p.parse_args()
 ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True);cfg=ck['config'];vocab=ck['vocab'];x=np.load(a.features,allow_pickle=False).astype(np.float32)
 if x.ndim!=2 or x.shape[1]<258 or not np.isfinite(x[:,:258]).all():raise ValueError('Expected finite [T,>=258] landmark features.')
 x=resample(x[:,:258]);model=CNNBiGRUCTC(len(vocab),input_dim=258,channels=cfg['conv_channels'],conv_depth=cfg['conv_depth'],kernel=cfg['kernel_size'],hidden=cfg['hidden_size'],layers=cfg['recurrent_layers'],dropout=cfg['dropout']);model.load_state_dict(ck['state_dict']);model.eval()
 with torch.no_grad():
  logits=model(torch.from_numpy(x).unsqueeze(0))[0];lp=logits.log_softmax(-1);id2={v:k for k,v in vocab.items()}
 result={'checkpoint':a.checkpoint,'candidate_status':'experimental; not signer-validated','greedy_glosses':[id2[i] for i in greedy_decode(logits,48)],'beam10_glosses':[id2[i] for i in prefix_beam_decode(lp,48,10)]}
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
