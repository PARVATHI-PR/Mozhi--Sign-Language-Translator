"""Greedy train-split metrics for selected checkpoints; no test data is loaded."""
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from models import CNNBiGRUCTC,SiddiquiLSTMCTC
from train import GlossDataset,collate,epoch

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data_v3');p.add_argument('--checkpoints',nargs='+',required=True);a=p.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()));root=Path(__file__).resolve().parents[1]
    for checkpoint in a.checkpoints:
        path=Path(checkpoint);ck=torch.load(path,map_location='cpu',weights_only=True);cfg=ck['config'];vocab=ck['vocab'];arch=cfg['architecture']
        if arch=='cnn_bigru_ctc': model=CNNBiGRUCTC(len(vocab),input_dim=cfg['input_dim'],channels=cfg['conv_channels'],conv_depth=cfg['conv_depth'],kernel=cfg['kernel_size'],hidden=cfg['hidden_size'],layers=cfg['recurrent_layers'],dropout=cfg['dropout'])
        else: model=SiddiquiLSTMCTC(len(vocab),input_dim=cfg['input_dim'],units=tuple(cfg['lstm_units']))
        model.load_state_dict(ck['state_dict']);ds=GlossDataset(a.data,'train',cfg['feature_column']);loader=DataLoader(ds,batch_size=int(cfg.get('batch_size',8)),shuffle=False,collate_fn=collate)
        loss,metrics=epoch(model,loader,None,torch.device('cpu'));result={'experiment_id':cfg['experiment_id'],'split':'train','samples':len(ds),'training_ctc_loss':loss,'greedy':metrics,'reference_status':'unvalidated candidate glosses; exploratory only'}
        out=root/'results'/f"{cfg['experiment_id']}_train.json";out.write_text(json.dumps(result,indent=2),encoding='utf-8');print(f"{cfg['experiment_id']}: train WER={metrics['wer']:.4f}; saved {out.name}",flush=True)
if __name__=='__main__':main()
