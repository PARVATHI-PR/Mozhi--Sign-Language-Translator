"""Isolated CTC architectures for optimization experiments."""
import torch
from torch import nn

class CNNBiGRUCTC(nn.Module):
    def __init__(self,vocab_size,input_dim=258,channels=256,conv_depth=2,kernel=5,hidden=256,layers=2,dropout=.25):
        super().__init__(); blocks=[]; width=input_dim
        for _ in range(conv_depth):
            blocks.extend([nn.Conv1d(width,channels,kernel_size=kernel,padding=kernel//2),nn.BatchNorm1d(channels),nn.ReLU()]); width=channels
        self.encoder=nn.Sequential(*blocks) if blocks else nn.Identity()
        self.temporal=nn.GRU(channels if conv_depth else input_dim,hidden,num_layers=layers,batch_first=True,bidirectional=True,dropout=dropout if layers>1 else 0.)
        self.classifier=nn.Linear(2*hidden,vocab_size)
    def forward(self,x,lengths=None):
        z=self.encoder(x.transpose(1,2)).transpose(1,2); z,_=self.temporal(z); return self.classifier(z)

class SiddiquiLSTMCTC(nn.Module):
    """Sequence-label CTC adaptation based on the paper's Phase 1 layer widths."""
    def __init__(self,vocab_size,input_dim=126,units=(64,128,64)):
        super().__init__(); self.lstm1=nn.LSTM(input_dim,units[0],batch_first=True); self.lstm2=nn.LSTM(units[0],units[1],batch_first=True); self.lstm3=nn.LSTM(units[1],units[2],batch_first=True)
        self.head=nn.Sequential(nn.Linear(units[2],64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,vocab_size))
    def forward(self,x,lengths=None):
        x,_=self.lstm1(x); x,_=self.lstm2(x); x,_=self.lstm3(x); return self.head(x)

def parameter_count(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)
