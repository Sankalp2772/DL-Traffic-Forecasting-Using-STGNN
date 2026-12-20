"""Traffic speed forecasting models. All outputs are in mph."""
import torch
from torch import nn
import torch.nn.functional as F

class SpeedModel(nn.Module):
    def __init__(self, mean=0., std=1.):
        super().__init__()
        self.register_buffer("speed_mean", torch.tensor(float(mean)))
        self.register_buffer("speed_std", torch.tensor(float(std)))
    def speed(self, z):
        return self.speed_mean + self.speed_std*z

class PersistenceBaseline(SpeedModel):
    """Last available value per sensor; train mean when the full history is absent."""
    def __init__(self, horizon=12, mean=0., std=1.):
        super().__init__(mean,std)
        self.horizon = horizon
    def forward(self,x,P_fwd=None,P_bwd=None):
        t = torch.arange(x.shape[1],device=x.device)[None,:,None]
        last = torch.where(x[...,1]>.5,t,-1).amax(dim=1,keepdim=True)
        z = x[...,0].gather(1,last.clamp_min(0))
        z = torch.where(last>=0,z,0.)
        return self.speed(z).expand(-1,self.horizon,-1)

class LSTMBaseline(SpeedModel):
    def __init__(self,in_features=6,hidden_dim=32,horizon=12,mean=0.,std=1.):
        super().__init__(mean,std)
        self.horizon=horizon
        self.lstm=nn.LSTM(in_features,hidden_dim,num_layers=2,batch_first=True,dropout=.1)
        self.fc=nn.Linear(hidden_dim,horizon)
    def forward(self,x,P_fwd=None,P_bwd=None):
        B,T,N,Fdim=x.shape
        o,_=self.lstm(x.permute(0,2,1,3).reshape(B*N,T,Fdim))
        return self.speed(self.fc(o[:,-1]).view(B,N,self.horizon).permute(0,2,1))

def aggregate(x,A):
    # (N,N) @ (B,T,N,C); batched GEMM avoids a B*T*N*N intermediate.
    return torch.matmul(A,x)

class DiffusionAdaptiveGCN(nn.Module):
    """First-order aggregation on self and selected graph supports."""
    def __init__(self,channels,dropout=.15,num_supports=3):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(num_supports+1,channels,channels))
        self.bias=nn.Parameter(torch.zeros(channels))
        self.dropout=nn.Dropout(dropout)
        bound=1/(channels*(num_supports+1))**.5
        nn.init.uniform_(self.weight,-bound,bound)
    def forward(self,x,supports):
        h=x.permute(0,2,3,1)
        # Equivalent to concat + linear but avoids a large concatenated activation.
        out=h @ self.weight[0] + self.bias
        for i,A in enumerate(supports,1):
            out=out + aggregate(h @ self.weight[i],A)
        return self.dropout(out).permute(0,3,1,2)

class STGCNBlock(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.t_conv1=nn.Conv2d(channels,channels,(3,1),padding=(1,0))
        self.g_conv=DiffusionAdaptiveGCN(channels,0.,2)
        self.t_conv2=nn.Conv2d(channels,channels,(3,1),padding=(1,0))
        self.norm=nn.LayerNorm(channels)
    def forward(self,x,p_fwd,p_bwd):
        h=F.relu(self.t_conv1(x))
        h=F.relu(self.g_conv(h,[p_fwd,p_bwd]))
        return self.norm((self.t_conv2(h)+x).permute(0,2,3,1)).permute(0,3,1,2)

class STGCNBaseline(SpeedModel):
    """Simplified STGCN-style baseline, not a reproduction of Yu et al."""
    def __init__(self,in_features=6,channels=32,seq_len=12,horizon=12,mean=0.,std=1.):
        super().__init__(mean,std)
        self.in_proj=nn.Conv2d(in_features,channels,1)
        self.blocks=nn.ModuleList([STGCNBlock(channels) for _ in range(2)])
        self.out_proj=nn.Linear(channels*seq_len,horizon)
    def forward(self,x,P_fwd,P_bwd):
        B,T,N,_=x.shape
        h=self.in_proj(x.permute(0,3,1,2))
        for block in self.blocks:
            h=block(h,P_fwd,P_bwd)
        return self.speed(self.out_proj(h.permute(0,3,1,2).reshape(B,N,-1)).permute(0,2,1))

class AeroFlowBlock(nn.Module):
    """Valid causal convolution: only time steps with complete receptive fields."""
    def __init__(self,channels,dilation=1,dropout=.15,num_supports=3):
        super().__init__()
        self.dilation=dilation
        self.filter_conv=nn.Conv2d(channels,channels,(2,1),dilation=(dilation,1))
        self.gate_conv=nn.Conv2d(channels,channels,(2,1),dilation=(dilation,1))
        self.gcn=DiffusionAdaptiveGCN(channels,dropout,num_supports)
        self.norm=nn.LayerNorm(channels)
    def forward(self,x,supports):
        h=torch.tanh(self.filter_conv(x))*torch.sigmoid(self.gate_conv(x))
        h=self.gcn(h,supports)
        return self.norm((x[:,:,self.dilation:,:]+h).permute(0,2,3,1)).permute(0,3,1,2)

class AeroFlowST(SpeedModel):
    """Four causal blocks with exact 12-observation receptive field."""
    def __init__(self,num_nodes=207,in_features=6,channels=32,horizon=12,dropout=.15,
                 quantiles=(.1,.5,.9),mean=0.,std=1.,adaptive=True,graph=True,probabilistic=True):
        super().__init__(mean,std)
        if probabilistic and tuple(quantiles)!=(.1,.5,.9):
            raise ValueError("Ordered head supports Q10/Q50/Q90")
        self.horizon=horizon
        self.probabilistic=probabilistic
        self.adaptive=adaptive and graph
        self.graph=graph
        self.in_proj=nn.Conv2d(in_features,channels,1)
        if self.adaptive:
            self.E1=nn.Parameter(torch.randn(num_nodes,10)*.1)
            self.E2=nn.Parameter(torch.randn(num_nodes,10)*.1)
        n_supports=(2+int(self.adaptive)) if graph else 0
        self.dilations=(1,2,4,4)
        self.receptive_field=1+sum(self.dilations)
        self.blocks=nn.ModuleList([AeroFlowBlock(channels,d,dropout,n_supports) for d in self.dilations])
        self.out_head=nn.Sequential(nn.ReLU(),nn.Conv2d(channels,channels,1),nn.ReLU(),
                                  nn.Conv2d(channels,horizon*(3 if probabilistic else 1),1))
    def get_adaptive_adj(self):
        if not self.adaptive:
            raise ValueError("Adaptive support disabled")
        return F.softmax(F.relu(self.E1 @ self.E2.T),dim=-1)
    def forward(self,x,P_fwd,P_bwd):
        B,T,N,_=x.shape
        if T!=self.receptive_field:
            raise ValueError(f"AeroFlow-ST expects {self.receptive_field} observations, got {T}")
        supports=[P_fwd,P_bwd] if self.graph else []
        if self.adaptive:
            supports.append(self.get_adaptive_adj())
        h=self.in_proj(x.permute(0,3,1,2))
        skip=0
        for block in self.blocks:
            h=block(h,supports)
            skip=skip+h[:,:,-1:,:]
        out=self.out_head(skip).squeeze(2)
        if not self.probabilistic:
            return self.speed(out)
        out=out.reshape(B,self.horizon,3,N).permute(0,1,3,2)
        median=self.speed(out[...,1])
        lo=median-self.speed_std*F.softplus(out[...,0])
        hi=median+self.speed_std*F.softplus(out[...,2])
        return torch.stack([lo,median,hi],dim=-1)

MODEL_NAMES=("persistence","lstm","stgcn","aeroflow","no_adaptive","no_graph","no_outage","point")

def make_model(name,cfg,mean,std):
    common=dict(in_features=cfg.in_features,horizon=cfg.horizon,mean=mean,std=std)
    if name=="persistence":
        return PersistenceBaseline(cfg.horizon,mean,std),False
    if name=="lstm":
        return LSTMBaseline(hidden_dim=cfg.channels,**common),False
    if name=="stgcn":
        return STGCNBaseline(channels=cfg.channels,seq_len=cfg.seq_len,**common),False
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {name}")
    probabilistic=name!="point"
    return AeroFlowST(num_nodes=cfg.num_nodes,channels=cfg.channels,dropout=cfg.dropout,
                      quantiles=cfg.quantiles,adaptive=name not in ("no_adaptive","no_graph"),
                      graph=name!="no_graph",probabilistic=probabilistic,**common),probabilistic
