import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PatchEmbed(nn.Module):
    """
    Patch Embedding that is implemented by a layer of conv. 
    Input: tensor in shape [B, C, H, W]
    Output: tensor in shape [B, C, H/stride, W/stride]
    """
    def __init__(self,in_chans=3, embed_dim=64, norm_layer=None):
        super().__init__()

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=1, 
                              stride=1, padding=0)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x
    
class Unet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(64,64,3,1,1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(64,128,3,1,1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2,2,0),
                ),
                nn.Sequential(
                    nn.Conv2d(128,128,3,1,1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(128,256,3,1,1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2,2,0),
                ),
                nn.Sequential(
                    nn.Conv2d(256,256,3,1,1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256,512,3,1,1),
                    nn.BatchNorm2d(512),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(2,2,0),
                ),
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(512,256,3,1,1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(256,256,3,1,1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(     
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(256,128,3,1,1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(128,128,3,1,1),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential( 
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    nn.Conv2d(128,64,3,1,1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(64,64,3,1,1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                ),
            ]
        )
    @staticmethod
    def _sinusoidal_time_embed(t, c, device):
        """
        t: (B,1,1) in [0,1]
        return: (B, C, 1, 1)
        """
        B = t.shape[0]
        t_flat = t.view(B).float().to(device)         # (B,)
        half = c // 2
        # 防止 half=0
        denom = max(half, 1)
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=device) / denom)  # (half,)
        args = t_flat[:, None] * freqs[None, :]      # (B, half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)  # (B, 2*half)
        if emb.shape[1] < c:                         # 若C为奇数，补齐
            emb = F.pad(emb, (0, c - emb.shape[1]))
        return emb[:, :, None, None]                 # (B,C,1,1)
    def forward(self,x,t):
        x1 = self.layers[0](x)+self._sinusoidal_time_embed(t, 128, x.device)  # (B,128,1,1)
        x2 = self.layers[1](x1)+self._sinusoidal_time_embed(t, 256, x.device)  # (B,256,1,1)
        x3 = self.layers[2](x2)+self._sinusoidal_time_embed(t, 512, x.device)  # (B,512,1,1)
        x4 = self.layers[3](x3)+self._sinusoidal_time_embed(t, 256, x.device)  # (B,256,1,1)
        x5 = self.layers[4](x4+x2)+self._sinusoidal_time_embed(t, 128, x.device)  # (B,128,1,1)
        x6 = self.layers[5](x5+x1)
        return x6 
class InterFlowMatching(nn.Module):
    def __init__(self,
        in_dim1,
        in_dim2, 
    ):
        super().__init__()

        self.PatchEmbed1 = PatchEmbed(in_dim1,64,nn.BatchNorm2d)
        self.PatchEmbed2 = PatchEmbed(in_dim2,64,nn.BatchNorm2d)
        self.flowmatching1 = Unet()
        self.flowmatching2 = Unet()
            
    def matching(self,tensor1,tensor2):
        B,C,W,H = tensor1.shape#target
        # sample t
        alpha = 1.5
        beta = 1.0
        beta_dist = torch.distributions.Beta(alpha, beta)
        #t = torch.rand(B, 1, 1, device=tensor.device)  # 每个样本一个t，范围[0,1]
        t = beta_dist.sample((B,1,1,1)).to(tensor1.device)  
        s = 0.999 
        t = (1 - s) + s * t

        tensor1 = self.PatchEmbed1(tensor1)
        tensor2 = self.PatchEmbed2(tensor2)

        #sample xt
        x_t =  t * tensor2 + (1-t) * tensor1
        #velocity
        flow1 = tensor2 - tensor1
        flow2 = tensor1 - tensor2

        #predict velocity
        flow1_pred = self.flowmatching1(x_t,t)
        flow2_pred = self.flowmatching2(x_t,1-t)
        loss = F.mse_loss(flow1_pred,flow1) + F.mse_loss(flow2_pred,flow2)
        return loss
    
    @torch.no_grad()
    def forward(self,tensor1,tensor2,steps = 5):
        B,_,_,_ = tensor1.shape
        tensor1 = self.PatchEmbed1(tensor1)
        tensor2 = self.PatchEmbed2(tensor2)
        for i in range(steps//4):
            t = torch.full((B, 1, 1), i*1.0 / steps, device=tensor1.device)
            flow1 = self.flowmatching1(tensor1,t)
            tensor1 = tensor1 + flow1 * (1.0 / steps)

            flow2 = self.flowmatching2(tensor2,t)
            tensor2 = tensor2 + flow2 * (1.0 / steps)

        return tensor1,tensor2 

if __name__ == '__main__':
    model = InterFlowMatching(in_dim1=144,in_dim2=1).cuda()
    in1 = torch.randn(1,144,32,32).cuda()
    in2 = torch.randn(1,1,32,32).cuda()
    hsi,lidar = model(in1,in2)
    print(hsi.shape,lidar.shape)
    loss = model.matching(in1,in2)
    print(loss)
