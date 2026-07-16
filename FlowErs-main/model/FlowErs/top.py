import torch
import torch.nn as nn
import torch.nn.functional as F
from model.FlowErs.flow import InterFlowMatching
#from flow import InterFlowMatching
class Pooling(nn.Module):
    def __init__(self, pool_size=3):
        super().__init__()
        self.pool = nn.AvgPool2d(
            pool_size, stride=1, padding=pool_size//2, count_include_pad=False)

    def forward(self, x):
        return self.pool(x) - x


class PatchEmbed(nn.Module):
    def __init__(self,in_chans=3, embed_dim=64, norm_layer=None):
        super().__init__()

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=1, 
                              stride=1, padding=0)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x


#feature encoder
class PoolFormerBlock(nn.Module):
    def __init__(self,embed_dim,hidden_dim,drop=0.1):
        super().__init__()
    
        self.mixer =nn.Sequential(
            nn.BatchNorm2d(embed_dim),
            Pooling()
        )

        self.mlp= nn.Sequential(
            nn.BatchNorm2d(embed_dim),
            nn.Conv2d(in_channels=embed_dim,out_channels=hidden_dim,kernel_size=1,stride=1,padding=0,bias = True),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv2d(in_channels=hidden_dim,out_channels=embed_dim,kernel_size=1,stride=1,padding=0,bias = True),
            nn.Dropout(drop)
        )

    def forward(self,tensor):
        tensor = self.mixer(tensor)+tensor
        tensor = self.mlp(tensor)+tensor
        return tensor

class Classifier(nn.Module):
    def __init__(self,in_dim,out_dim,hidden_dim,drop=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.drop = drop
        self.refine = self._make_layer(3,2*in_dim,in_dim)
        self.predict = self._make_layer(3,in_dim,out_dim)
    def _make_layer(self,layer_num,in_dim,embed_dim):
        layers=[PatchEmbed(in_dim,embed_dim,nn.BatchNorm2d)]
        for i in range(layer_num):
            layers.append(PoolFormerBlock(embed_dim,self.hidden_dim,self.drop))
        return nn.Sequential(*layers)
    def forward(self,tensor):
        tensor = self.refine(tensor)
        tensor = self.predict(tensor)
        return tensor

class FlowErs(nn.Module):
    def __init__(self,
        in_dim1,
        in_dim2,
        out_dim, 
        layers=[2,6,2],
        embed_dim=[64,128,256],
        hidden_dim=128,
        drop=0.1,
        path=None    
    ):
        super().__init__()
        
        assert layers != None and embed_dim != None 
        self.layers = layers
        self.hidden_dim = hidden_dim
        self.drop = drop

        
        #in1------------------------------------------------------------
        list1 = []
        dim1 = [in_dim1]
        dim1.extend(embed_dim)
        for i in range(len(layers)) :
            list1.append(self._make_layer(layers[i],dim1[i],dim1[i+1]))
        self.block_in1 = nn.ModuleList(list1)

        #in2------------------------------------------------------------   
        list2 = []
        dim2 = [in_dim2]
        dim2.extend(embed_dim)
        for i in range(len(layers)) :
            list2.append(self._make_layer(layers[i],dim2[i],dim2[i+1]))
        self.block_in2 = nn.ModuleList(list2)

        #fuse-----------------------------------------------------------
        self.proj1 = nn.ModuleList([PatchEmbed(64*(i+1),in_dim1,nn.BatchNorm2d) for i in range(len(layers)-1)])
        self.proj2 = nn.ModuleList([PatchEmbed(64*(i+1),in_dim2,nn.BatchNorm2d) for i in range(len(layers)-1)])
        self.rvproj1 = nn.ModuleList([PatchEmbed(64,64*(i+1),nn.BatchNorm2d) for i in range(len(layers)-1)])
        self.rvproj2 = nn.ModuleList([PatchEmbed(64,64*(i+1),nn.BatchNorm2d) for i in range(len(layers)-1)])
        self.flow = InterFlowMatching(in_dim1,in_dim2)
        if path != None:
            self._load_flow_weights(path)
        #classifier--------------------------------------------------------
        self.classifier = Classifier(embed_dim[-1],out_dim,self.hidden_dim,drop)
    def _load_flow_weights(self, path):
        self.flow.load_state_dict(torch.load(path,weights_only=True),False)
    def _make_layer(self,layer_num,in_dim,embed_dim):
        layers=[PatchEmbed(in_dim,embed_dim,nn.BatchNorm2d)]
        for i in range(layer_num):
            layers.append(PoolFormerBlock(embed_dim,self.hidden_dim,self.drop))
        return nn.Sequential(*layers)
    
    def forward(self,tensor1,tensor2):
        self.p1 = []
        self.p2 = []
        self.p3 = 0

        for i in range(len(self.layers)-1) :
            tensor1 = self.block_in1[i](tensor1)
            tensor2 = self.block_in2[i](tensor2)
            tensor1_f = self.proj1[i](tensor1)
            tensor2_f = self.proj2[i](tensor2)
            tensor1_f,tensor2_f = self.flow(tensor1_f,tensor2_f,6)
            tensor1_f = self.rvproj1[i](tensor1_f)
            tensor2_f = self.rvproj2[i](tensor2_f)
            tensor1 = tensor1_f + tensor1
            tensor2 = tensor2_f + tensor2

            #----------------------
            self.p1.append(tensor1)
            self.p2.append(tensor2)
            #----------------------

        tensor1 = self.block_in1[-1](tensor1)
        tensor2 = self.block_in2[-1](tensor2)
        #----------------------
        self.p1.append(tensor1)
        self.p2.append(tensor2)
        #----------------------
        tensor = tensor = torch.cat([tensor1,tensor2],dim=1)
        #----------------------
        self.p3 = tensor
        #----------------------
        tensor = self.classifier(tensor)
        
        return tensor



if __name__ == '__main__':
    model = FlowErs(144,1,64).cuda()
    in1 = torch.randn(1,144,32,32).cuda()
    in2 = torch.randn(1,1,32,32).cuda()
    out = model(in1,in2)
    print(out.shape)
