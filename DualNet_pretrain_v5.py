import torch, cv2
import torch.nn as nn
import torch.nn.functional as F
from DualNet_SS_missing import U_Res3D_enc
from utils.loss import *
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from utils.networks import VNet   
from models.pretrain_nets import load_net     

class EncoderBranch(nn.Module):
    def __init__(self, args,  norm_cfg, activation_cfg, feature_dim, weight_std):
        super().__init__()
        # if args.ct_net == 'vnet':
        # resnet18/resnet34 的 layer3 输出为 [B, 256, 2, 14, 14]，与 vnet 特征形状对齐
        self.use_resnet_layer3 = args.ct_net in ('resnet18', 'resnet34')
        self.encoder =load_net(args, args.num_classes,net_name = args.ct_net)

        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.proj = nn.Linear(256, feature_dim)  # 假设 encoder 输出通道为 256

    def forward(self, x):
        if self.use_resnet_layer3:
            # resnet18/34 默认返回 layer4 [B, 512, 1, 7, 7]，无法 reshape 成 256 通道；
            # 改取 layer3 特征 [B, 256, 2, 14, 14]，保证与 mr_feat 的蒸馏形状一致
            e = self.encoder
            feat_raw = e.conv1(x.type(torch.float32))
            feat_raw = e.relu(e.bn1(feat_raw))
            feat_raw = e.maxpool(feat_raw)
            feat_raw = e.layer1(feat_raw)
            feat_raw = e.layer2(feat_raw)
            feat_raw = e.layer3(feat_raw)
        else:
            feat_raw, _ = self.encoder(x) # [4, 256, 2, 14, 14] vnet ; [4, 64, 512] swin ; [4, 1024, 1, 7, 7] mobile
            if feat_raw.shape[1] != 256:
                feat_raw =  feat_raw.view(feat_raw.size(0),256, -1,14,14)
        pooled = self.pool(feat_raw).view(feat_raw.size(0), -1) # [4, 256] vnet
        projected = self.proj(pooled)
        return  feat_raw, projected # [4, 256, 2, 14, 14] ; [4, 256]
    
class CompositionalLayer_3D(nn.Module):
    def __init__(self, feature_dim=256, normalization_sign=False):
        super().__init__()
        self.normalization = normalization_sign

        # 使用 1×1×1 Conv3D 实现融合（等价于线性变换）
        self.fuse_conv = nn.Sequential(
            nn.Conv3d(feature_dim * 2, feature_dim, kernel_size=1, bias=False),
            nn.ReLU(inplace=True)
        )

    def forward(self, f1, f2):
        """
        :param f1: shared features [B, C, 1, 7, 7]
        :param f2: specific features [B, C, 1, 7, 7]
        :return: composed features [B, C, 1, 7, 7]
        """
        if self.normalization:
            f1 = F.normalize(f1, dim=1)
            f2 = F.normalize(f2, dim=1)

        residual = torch.cat([f1, f2], dim=1)       # [B, 2C, 1, 7, 7]
        residual = self.fuse_conv(residual)         # [B, C, 1, 7, 7]
        features = f1 + residual                    # 残差连接
        return features
class CompositionalLayer(nn.Module):
    def __init__(self, feature_dim=256, normalization_sign=False):
        super().__init__()
        self.normalization = normalization_sign

        # 使用 MLP 替代 Conv3D，适用于 2D 输入（如 [B, C]）
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU()
        )

    def forward(self, f1, f2):
        """
        :param f1: shared-modality features [B, C]
        :param f2: specific-modality features [B, C]
        :return: composed features [B, C]
        """
        if self.normalization:
            f1 = F.normalize(f1, dim=1)
            f2 = F.normalize(f2, dim=1)

        residual = torch.cat([f1, f2], dim=1)  # [B, 2C]
        residual = self.mlp(residual)         # [B, C]
        features = f1 + residual              # 残差连接

        return features


class ClassificationHeads(nn.Module):
    def __init__(self, feature_dim, num_classes, num_heads=5):
        super().__init__()
        # self.args = args
        
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, 128),
                nn.ReLU(),
                nn.Linear(128, feature_dim),  # 不输出 num_classes，而是 feature_dim
            ) for _ in range(num_heads)
        ])

        # 额外分类器层（输出 logits）
        self.classifier = nn.Linear(feature_dim, num_classes)
        
    def get_head(self, index):
        return self.heads[index]
    def forward(self, feat, mix_logits_list=None):
        """
        :param mix_logits_list: 融合后用于PKD蒸馏的中间logits输入（可为空）
        """
        preds_list = []
        x = feat

        for i, head in enumerate(self.heads):
            if mix_logits_list and i < len(mix_logits_list):
                x = x + mix_logits_list[i]
            x = head(x)  # 输出仍是 feature_dim
            # pred = self.classifier(x)  # 映射为 num_classes
            preds_list.append(x)
        
        preds_list.append(self.classifier(x))
        
        return preds_list

class PrivilegedDistillModel(nn.Module):
    def __init__(self, args, norm_cfg='GN', activation_cfg='LeakyReLU', weight_std=False):
        super().__init__()
        self.args = args
        
        # 分别构建 direct 和 indirect 分支
        self.ct_branch = EncoderBranch(args, norm_cfg, activation_cfg, args.feature_dim, weight_std)
        self.mr_direct1 = load_net(args, args.num_classes_texture, net_name = args.texture_net1)
        self.mr_indirect1 = load_net(args,args.num_classes_duct, net_name = args.duct_net1)
        
        self.mr_direct2 = load_net(args, args.num_classes_texture, net_name = args.texture_net2)
        self.mr_indirect2 = load_net(args, args.num_classes_duct, net_name = args.duct_net2)
        
        # todo load pretrain
        self.mr_direct1.load_state_dict(torch.load(args.resume_texture1)['state_dict'])
        self.mr_indirect1.load_state_dict(torch.load(args.resume_duct1)['state_dict'])
        self.mr_direct2.load_state_dict(torch.load(args.resume_texture2)['state_dict'])
        self.mr_indirect2.load_state_dict(torch.load(args.resume_duct2)['state_dict'])
        if args.mr_update == 0:
            for param in self.mr_direct1.parameters():
                param.requires_grad = False
            for param in self.mr_indirect1.parameters():
                param.requires_grad = False
            for param in self.mr_direct2.parameters():
                param.requires_grad = False
            for param in self.mr_indirect2.parameters():
                param.requires_grad = False
            # for name, param in self.named_parameters():
            #     if not param.requires_grad:
            #         print(f"Frozen: {name}")
        
        self.heads_ct = ClassificationHeads(args.feature_dim, args.num_classes, num_heads = args.num_heads)
        self.heads_mr_dir = ClassificationHeads(args.feature_dim // 4, args.num_classes_texture, num_heads = args.num_heads)
        self.heads_mr_indir = ClassificationHeads(args.feature_dim , args.num_classes_duct, num_heads = args.num_heads)
        self.mr_fusion = CompositionalLayer_3D(args.feature_dim)
        self.project = nn.Linear(512, 392)
        self.project_fuse = nn.Linear(320, args.feature_dim)
        if args.texture_net1 == 'mobile':
            self.mr_fusion = CompositionalLayer_3D(args.feature_dim * 4)
            self.project_fuse2 = nn.Linear(args.feature_dim *2 , args.feature_dim)
        else:
            self.mr_fusion = CompositionalLayer_3D(args.feature_dim )    
        self.merge_conv = nn.Conv3d(192, args.feature_dim, kernel_size=1)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        # 合并模块，用于特征融合（若输入为 T1 + T2）
        # if len(args.p_mode) != 2:
        #     self.merge_proj1 = nn.Linear(args.feature_dim * 4, args.feature_dim)
        #     self.merge_proj2 = nn.Linear(args.feature_dim * 2, args.feature_dim)

    def forward(self, x, head_indice=3, ct_only = False):
        ct = x[0]
        ct_feat, ct_projected = self.ct_branch(ct) # [4, 256, 2, 14, 14] ; [4, 256]
        logits_ct = self.heads_ct(ct_projected) 
        
        if not ct_only :
            if len(x[1]) == 2:
                mr = x[1][0]
                mr_2 = x[1][1]
                d_feat1, d_out = self.mr_direct1(mr) # [B, 64, 512] swin ;[4, 512, 1, 7, 7] resnet18;  [B, 1024, 1, 7, 7] mobile
                i_feat1, i_out = self.mr_indirect1(mr) # [B, 256, 2, 14, 14] vnet; [B, 1024, 1, 7, 7] mobile
                
                d_feat2, d_out = self.mr_direct1(mr_2) # [B, 64, 512] swin ;[4, 512, 1, 7, 7] resnet18;  [B, 1024, 1, 7, 7] mobile
                i_feat2, i_out = self.mr_indirect1(mr_2) # [B, 256, 2, 14, 14] vnet; [B, 1024, 1, 7, 7] mobile
                
                i_feat = self.mr_fusion(i_feat1, i_feat2) # [4, 512, 2, 14, 14]
                d_feat = self.mr_fusion(d_feat1, d_feat2) # [4, 128, 2, 14, 14]
                
                B, C, D, H, W = i_feat.shape
                i_feat_reshaped = i_feat.contiguous().view(B, -1,  2, 14, 14) # [4, 128, 2, 14, 14]
                i_feat_flat =  torch.flatten(self.avgpool(i_feat.contiguous().view(B, self.args.feature_dim,-1)), 1) # [B, 256]
                logits_indirect = self.heads_mr_indir(i_feat_flat)
                if d_feat.shape[1] != i_feat.shape[1]:
                    d_feat_reshaped = self.project(d_feat).contiguous().view(B, -1,  2, 14, 14) # [4, 64, 2, 14, 14]
                    d_feat_flat =  torch.flatten(self.avgpool(d_feat), 1) # [B, 64]
                    logits_direct = self.heads_mr_dir(d_feat_flat)
                    mr_feat = self.merge_conv(torch.cat([d_feat_reshaped, i_feat_reshaped], dim=1))  # [4, 256, 2, 14, 14] 
                else: # both mobile net
                    d_feat_reshaped = d_feat.contiguous().view(B, -1,  2, 14, 14) 
                    d_feat_flat =  torch.flatten(self.avgpool(d_feat.contiguous().view(B, self.args.feature_dim,-1)), 1) # [B, 256]
                    logits_direct = self.heads_mr_indir(d_feat_flat)
                    mr_feat = torch.cat([d_feat_reshaped, i_feat_reshaped], dim=1)  # [4, 256, 2, 14, 14] 
                
            fusion_proj = torch.concat( [logits_direct[head_indice] , logits_indirect[head_indice]], dim = -1) # head53 [4, 320]; 
            if d_feat.shape[1] != i_feat.shape[1]:
                for i in range(head_indice, self.args.num_heads-1 ):
                    # 输入到学生的下一层 head
                    fusion_proj = self.heads_ct.get_head(i+1)(self.project_fuse(fusion_proj))
            else:
                for i in range(head_indice, self.args.num_heads-1 ):
                    # 输入到学生的下一层 head
                    fusion_proj = self.heads_ct.get_head(i+1)(self.project_fuse2(fusion_proj))
        
            return {'ct_feat': ct_feat, # [B, 256, 2, 14, 14]
                    'logits_ct': logits_ct,
                    
                'mr_feat': mr_feat,# [B, 256, 2, 14, 14]
                'mr_direct_feat': d_feat,
                'mr_indirect_feat': i_feat,
                'logits_mr_direct': logits_direct,
                'logits_mr_indirect': logits_indirect,
                'final_mix_output': fusion_proj
            }
        else:
                return {'ct_feat':ct_feat,
                    'logits_ct': logits_ct  }
        

