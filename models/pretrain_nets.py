
import torch.nn as nn
import torch.nn.functional as F

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.networks import VNet
from utils.resnet3d import resnet18 , resnet34, resnet50
# from utils.metrics import *
from models.swin_transformer_noBN import SwinTransformer
from models.networks import * 
import logging 
def load_net(args, cls, net_name='swin'):
    
    logging.info(f'>>>>>>>>>>>>> Load pretrained {net_name} model <<<<<<<<<<<<<<<<')
    
    if net_name == 'vnet':
        model = VNet(
        n_channels=1,
        n_classes=cls,
        n_filters=16,
        normalization="batchnorm",
    )
    elif net_name == 'resnet18':
        model = resnet18(pretrained=False, 
                        num_classes=cls)
    elif net_name == 'resnet34':
        model = resnet34(pretrained=False, 
                        num_classes=cls)
    elif net_name == 'resnet50':
        model = resnet50(pretrained=False, 
                        num_classes=cls)
    elif net_name == 'swin':
        model = SwinTransformer(img_size= [32,224,224],
                                patch_size= [2, 14, 14],
                                in_chans= 1,
                                num_classes= cls,
                                embed_dim= 128,
                                depths= [ 2, 2, 18, 2],     # T[ 2, 2, 6, 2],    S[ 2, 2, 18, 2],  B[ 2, 2, 18, 2 ],    L[ 2, 2, 18, 2]
                                # 96[3, 6, 12, 24],   96[4,8,16,32] ,  128[4,8,16,32] , 192[6,12,24,48]
                                window_size= [2,2,2],
                                mlp_ratio= 4.,
                                qkv_bias= True,
                                qk_scale= None,
                                drop_rate= 0.0,
                                drop_path_rate= 0.0,
                                ape= False,
                                K= 64,
                                patch_norm= True,
                                use_checkpoint=  False,
                                fused_window_process= False,
                                projector_embedding = 512
                                )
    elif net_name == 'mobile':
        model = MobileNet3D(num_classes=cls)
    elif net_name == 'mobile_v2':
        model = MobileNet3D_v2(num_classes=cls)
    
    return model