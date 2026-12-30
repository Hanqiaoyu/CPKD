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
        self.encoder =load_net(args, net_name = args.ct_net)
       
        self.pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.proj = nn.Linear(256, feature_dim)  # 假设 encoder 输出通道为 256

    def forward(self, x):
        feat_raw, _ = self.encoder(x) # [4, 256, 2, 14, 14] vnet ; [4, 64, 512] swin ; [4, 1024, 1, 7, 7] mobile
        if feat_raw.shape[1] != 256:
            feat_raw =  feat_raw.view(feat_raw.size(0),256, -1,14,14)
        pooled = self.pool(feat_raw).view(feat_raw.size(0), -1) # [4, 256] vnet
        projected = self.proj(pooled) 
        return  feat_raw, projected # [4, 256, 2, 14, 14] ; [4, 256]
    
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
        self.mr_direct = load_net(args, net_name = args.texture_net)
        self.mr_indirect = load_net(args, net_name = args.duct_net)
        
        # todo load pretrain
        self.mr_direct.load_state_dict(torch.load(args.resume_texture)['state_dict'])
        self.mr_indirect.load_state_dict(torch.load(args.resume_duct)['state_dict'])
        if args.mr_update == 0:
            for param in self.mr_direct.parameters():
                param.requires_grad = False
            for param in self.mr_indirect.parameters():
                param.requires_grad = False
            # for name, param in self.named_parameters():
            #     if not param.requires_grad:
            #         print(f"Frozen: {name}")
        
        self.heads_ct = ClassificationHeads(args.feature_dim, args.num_classes, num_heads = args.num_heads)
        self.heads_mr_dir = ClassificationHeads(args.feature_dim // 4, args.num_classes_texture, num_heads = args.num_heads)
        self.heads_mr_indir = ClassificationHeads(args.feature_dim , args.num_classes_duct, num_heads = args.num_heads)
        self.project = nn.Linear(512, 392)
        self.project_fuse = nn.Linear(320, args.feature_dim)
        self.merge_conv = nn.Conv3d(320, args.feature_dim, kernel_size=1)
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
            if len(x[1]) == 1:
                mr = x[1][0]
                d_feat, d_out = self.mr_direct(mr) # [B, 64, 512] swin
                i_feat, i_out = self.mr_indirect(mr) # [B, 256, 2, 14, 14] vnet; [B, 256, 1, 14, 14] mobile
                
                B, C, D, H, W = i_feat.shape
                d_feat_reshaped = self.project(d_feat).contiguous().view(B, -1,  D, H, W) # [4, 64, 2, 14, 14]
                mr_feat = self.merge_conv(torch.cat([d_feat_reshaped, i_feat], dim=1))  # [4, args.feature_dim, 2, 14, 14]
                d_feat_flat =  torch.flatten(self.avgpool(d_feat), 1) # [B, 64]
                i_feat_flat =  torch.flatten(self.avgpool(i_feat.contiguous().view(B, C,-1)), 1) # [B, 256]
            else:
                mr_t1, mr_t2 = x[1][0], x[1][1]
                d_feat1, d_out1  = self.mr_direct(mr_t1)
                d_feat2, d_out2  = self.mr_direct(mr_t2)
                i_feat1, i_out1  = self.mr_indirect(mr_t1)
                i_feat2, i_out2  = self.mr_indirect(mr_t2)

                feat_cat = torch.cat([d_feat1, i_feat1, d_feat2, i_feat2], dim=1)  # [B, 4C, D, H, W]
                B, C, D, H, W = feat_cat.shape
                feat_linear = self.merge_proj1(feat_cat.permute(0,2,3,4,1).contiguous().view(-1, C))
                mr_feat = feat_linear.view(B, D, H, W, self.args.feature_dim).permute(0,4,1,2,3)

            logits_direct = self.heads_mr_dir(d_feat_flat)
            logits_indirect = self.heads_mr_indir(i_feat_flat)
            fusion_proj = torch.concat( [logits_direct[head_indice] , logits_indirect[head_indice]], dim = -1) # [4, 320]
            
            for i in range(head_indice, self.args.num_heads-1 ):
                # 输入到学生的下一层 head
                fusion_proj = self.heads_ct.get_head(i+1)(self.project_fuse(fusion_proj))
        
            return {'ct_feat': ct_feat,
                    'logits_ct': logits_ct,
                    
                'mr_feat': mr_feat,
                # 'mr_direct_feat_raw': d_feat_raw,
                # 'mr_indirect_feat_raw': i_feat_raw,
                'mr_direct_feat': d_feat,
                'mr_indirect_feat': i_feat,
                'logits_mr_direct': logits_direct,
                'logits_mr_indirect': logits_indirect,
                'final_mix_output': fusion_proj
            }
        else:
                return {'ct_feat':ct_feat,
                    'logits_ct': logits_ct  }
        

class Dynamic_DistillationLoss(nn.Module):
    def __init__(self, args, num_samples, update_mode='mean'):
        super().__init__()
        self.args = args
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
        self.mse_loss = nn.MSELoss(reduction='none')
        self.focal_loss = FocalLoss(gamma=2.0, alpha=torch.tensor([1.0, 0.5, 0.25]))
        self.update_mode = update_mode
        self.loss_memory = torch.zeros(num_samples, device=args.device)
        self.count_memory = torch.zeros(num_samples, device=args.device)

        self.momentum = 0.9  # for EMA
        # self.warmup_epochs = args.warmup_epochs

    def update_memory_bank(self, indices, losses, clinical_indices=None):
        if clinical_indices is None:
            for idx, loss in zip(indices, losses):
                if self.update_mode == 'ema':
                    self.loss_memory[idx] = self.momentum * self.loss_memory[idx] + (1 - self.momentum) * loss.item()
                else:
                    self.count_memory[idx] += 1
                    self.loss_memory[idx] += loss.item()
        else:
            for idx, loss, clinical in zip(indices, losses, clinical_indices):
                if self.update_mode == 'ema':
                    if clinical == 0:
                        self.loss_memory[idx] = self.momentum * self.loss_memory[idx] + (1 - self.momentum) * loss.item()
                    else:
                        self.loss_memory[idx] = self.args.clinical_w2 *( self.momentum * self.loss_memory[idx] + (1 - self.momentum) * loss.item())
                else:
                    if clinical == 0:
                        self.count_memory[idx] += 1
                        self.loss_memory[idx] += loss.item()
                    else:
                        self.count_memory[idx] += 1
                        self.loss_memory[idx] += self.args.clinical_w2 * loss.item()
    
        
    def compute_dynamic_kd_weight_from_memory(self, indices, loss_distill=None):
        
        curr_epoch = self.args.curr_epoch
        max_epoch = self.args.epochs
        p_t = curr_epoch / max_epoch
        if self.update_mode == 'ema':
            avg_losses = self.loss_memory[indices]  # 直接使用 EMA 值
        else:
            avg_losses = self.loss_memory[indices] / torch.clamp(self.count_memory[indices], min=1)
        # avg_losses = self.loss_memory[indices] / torch.clamp(self.count_memory[indices], min=1)

        if self.update_mode == 'exp' or self.update_mode == 'ema':
            weights = exp_w(avg_losses)

        elif self.update_mode == 'relative':
            batch_avg_loss = avg_losses.mean()
            relative_pref = avg_losses / (batch_avg_loss + 1e-6) # 
            weights =  exp_w(relative_pref) 

        elif self.update_mode == 'combined':
            if loss_distill is None:
                raise ValueError("loss_distill must be provided in 'combined' mode")
            loss_distill = loss_distill.detach()
            combined_difficulty = 0.5 * avg_losses + 0.5 * loss_distill
            relative_pref = combined_difficulty / (combined_difficulty.mean() + 1e-6)
            weights =   exp_w(relative_pref) 
            # weights = weights.clamp(min=0.5, max=2.0)
        elif self.update_mode == 'softmax':
            # 支持 softmax 动态蒸馏权重，增强样本区分度
            scaled_losses = avg_losses / self.args.kd_temp
            weights = torch.softmax(scaled_losses, dim=0)
        else:
            raise ValueError(f"Unknown update_mode: {self.update_mode}")

        return weights.detach()

    def forward(self, outputs, targets, indices):
        main_target = targets['cls']
        texture_target = targets['texture']
        duct_target = targets['duct']

        # todo main cls loss
        if self.args.clinical == 1:
            pred_ct = torch.argmax(outputs['logits_ct'][-1], dim=1)  # CT目标任务预测
            pred_texture = torch.argmax(outputs['logits_mr_direct'][-1], dim=1)  # 辅助任务1
            pred_duct = torch.argmax(outputs['logits_mr_indirect'][-1], dim=1)  # 辅助任务2
            # 初始化最终预测为 CT 的预测
            pred_hard = pred_ct.clone()

            # 条件覆盖：辅助预测都为 0 ⇒ 最终预测设为 0
            pred_hard[(pred_texture == 0) & (pred_duct == 0)] = 0

            # 条件覆盖：辅助预测都为 2 ⇒ 最终预测设为 2
            if self.args.num_classes == 3:
                pred_hard[(pred_texture == 2) & (pred_duct == 2)] = 2
            else:
                pred_hard[(pred_texture == 2) & (pred_duct == 2)] = 1
            
            # 判断哪些样本预测正确（1）或错误（0）
            correct_ct = (pred_ct == main_target)         # [B]
            correct_hard = (pred_hard == main_target)     # [B]

            # 筛选出 “CT错了但hard对了” 的样本
            rect_by_aux_mask = (~correct_ct) & (correct_hard)   # [B], bool
            rect_indices = rect_by_aux_mask.to(torch.int) # [B]  

            # 统计样本数量
            num_fixed_by_aux = rect_indices.sum().item()    #  
                        
            pred_hard_onehot = F.one_hot(pred_hard, num_classes=3).float()
            main_target_onehot = F.one_hot(main_target, num_classes=3).float()
            if self.args.clinical_mode == 'mse':
                loss_main_hard = F.mse_loss(pred_hard_onehot, main_target_onehot)  # 
            elif self.args.clinical_mode == 'focal':
                loss_main_hard = self.focal_loss(pred_hard_onehot, main_target_onehot)
       
        loss_main_ct = self.ce_loss(outputs['logits_ct'][-1], main_target)
        if self.args.clinical == 1:
            self.update_memory_bank(indices,  loss_main_ct.detach(), clinical_indices=rect_indices)
        else:
            self.update_memory_bank(indices,  loss_main_ct.detach())

        # todo fkd  loss
        # loss_fkd = self.mse_loss(outputs['ct_feat'], outputs['mr_feat'].detach())
        # loss_fkd = loss_fkd.view(loss_fkd.size(0), -1).mean(dim=1)
        ct_feat = outputs['ct_feat']     # [4, 256, 2, 14, 14] ; [4, 256, 1, 14, 14]
        mr_feat = outputs['mr_feat'].detach() # [4, 256, 2, 14, 14] ; [4, 256, 1, 14, 14]
        B = ct_feat.shape[0]
        if self.args.fkd_mode.lower() == 'info': # info NCE loss
            ct_vec = F.normalize(ct_feat.view(B, -1), dim=1)
            mr_vec = F.normalize(mr_feat.view(B, -1), dim=1)

            logits = torch.matmul(ct_vec, mr_vec.T) / self.args.kd_temp
            labels = torch.arange(B, device=ct_feat.device)
            loss_fkd = F.cross_entropy(logits, labels)

        elif self.args.fkd_mode.lower() == 'kl':
            loss_fkd = temp_kl_loss_bs(ct_feat, mr_feat, temp=self.args.kd_temp).mean()
        
        # todo pkd  loss
        loss_pkd = temp_kl_loss_bs(outputs['final_mix_output'], outputs['logits_ct'][-2].detach(), temp=self.args.kd_temp)
        loss_distill = self.args.fkd_w * loss_fkd + self.args.pkd_w * loss_pkd

        # todo Compute weights
        if self.args.curr_epoch < self.args.warmup_epoch:
            weights = torch.zeros_like(loss_distill.detach())
        else:
            weights = self.compute_dynamic_kd_weight_from_memory(indices, loss_distill=loss_distill if self.update_mode == 'combined' else None)
            
        loss_distill_weighted = (weights * loss_distill)

        # todo auxi  cls loss from MR heads
        loss_texture = self.ce_loss(outputs['logits_mr_direct'][-1], texture_target) # todo 
        loss_duct = self.ce_loss(outputs['logits_mr_indirect'][-1], duct_target) # todo 
        loss_auxi_cls = loss_texture + loss_duct

        # todo Total loss
        if self.args.clinical == 1:
        
            total_loss = (
                loss_main_ct.mean() + self.args.clinical_w1 * loss_main_hard
                + self.args.auxi_w * loss_auxi_cls.mean()
                +  loss_distill_weighted.mean()
            )
            return total_loss, {
                'loss_main_ct': loss_main_ct.mean().item(),
                'loss_main_hard': loss_main_hard.item(),
                'num_fixed_by_aux': num_fixed_by_aux,
                'loss_auxi_cls': loss_auxi_cls.mean().item(),
                'loss_texture': loss_texture.mean().item(),
                'loss_duct': loss_duct.mean().item(),
                
                'loss_distill': loss_distill.mean().item(),
                'loss_fkd': loss_fkd.mean().item(),
                'loss_pkd': loss_pkd.mean().item(),
                'weights': weights.mean().item()
            }
        else:
            total_loss = (
                loss_main_ct.mean()
                + self.args.auxi_w * loss_auxi_cls.mean()
                +  loss_distill_weighted.mean()
            )

            return total_loss, {
                'loss_main_ct': loss_main_ct.mean().item(),
                
                'loss_auxi_cls': loss_auxi_cls.mean().item(),
                'loss_texture': loss_texture.mean().item(),
                'loss_duct': loss_duct.mean().item(),
                
                'loss_distill': loss_distill.mean().item(),
                'loss_fkd': loss_fkd.mean().item(),
                'loss_pkd': loss_pkd.mean().item(),
                'weights': weights.mean().item()
            }
  
class Static_DistillationLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        # self.epoch = epoch
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()

    def update_sample_losses(self, indices, losses):
        for idx, loss in zip(indices, losses):
            self.sample_counts[idx] += 1
            self.sample_losses[idx] += loss.item()

    def get_sample_weights(self, indices):
        with torch.no_grad():
            avg_losses = self.sample_losses[indices] / torch.clamp(self.sample_counts[indices], min=1)
            weights = F.softmax(avg_losses, dim=0) * len(indices)
            return weights

    def compute_prediction_distill(self, ct_logits_all, mr_logits_all):
        loss_pred = 0
        for i in range(self.args.num_main_heads - 1):
            mix_logits = 0.5 * ct_logits_all[i].detach() + 0.5 * mr_logits_all[i]
            loss_pred += F.kl_div(
                F.log_softmax(ct_logits_all[i+1], dim=1),
                F.softmax(mix_logits, dim=1),
                reduction='batchmean'
            )
        return loss_pred

    def forward(self, outputs, targets, idx):
        main_target = targets['cls']
        texture_target = targets['texture']
        duct_target = targets['duct']

        # todo main cls loss
        loss_main_ct = self.ce_loss(outputs['logits_ct'][-1], main_target)

        # todo teacher auxi_cls loss
        loss_texture = self.ce_loss(outputs['logits_mr_direct'][-1], texture_target)
        loss_duct = self.ce_loss(outputs['logits_mr_indirect'][-1], duct_target)
        loss_auxi_cls = loss_texture + loss_duct
       
        # todo distill loss
        loss_fkd = self.mse_loss(outputs['ct_feat'], outputs['mr_feat'].detach())
        # loss_pkd = F.kl_div(
        #         F.log_softmax(outputs['final_mix_output'], dim=1),
        #         F.softmax(outputs['logits_ct'][-2].detach(), dim=1),
        #         reduction='batchmean'
        #     )
        # loss_pkd =   self.args.kd_temp *  self.args.kd_temp * softmax_kl_loss(outputs['final_mix_output'] / self.args.kd_temp, (outputs['logits_ct'][-2].detach()) / self.args.kd_temp, reduction="batchmean") 
        loss_pkd = temp_kl_loss(outputs['final_mix_output'], outputs['logits_ct'][-2].detach(),  temp=self.args.kd_temp)
        loss_distill = self.args.fkd_w * loss_fkd + self.args.pkd_w * loss_pkd
        
        total_loss = loss_main_ct + self.args.auxi_w * loss_auxi_cls +   loss_distill


        return total_loss, {
            'loss_main_ct': loss_main_ct.item(),
            
            'loss_auxi_cls': loss_auxi_cls.item(),
            'loss_texture': loss_texture.item(),
            'loss_duct': loss_duct.item(),
            
            'loss_distill': loss_distill.item() ,
            'loss_fkd': loss_fkd.item() ,
            'loss_pkd': loss_pkd.item()
            
        }