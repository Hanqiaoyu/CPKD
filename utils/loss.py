import numpy as np
import math, re
import torch , logging
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
class CLUBSample(nn.Module):  # Sampled version of the CLUB estimator
    def __init__(self, x_dim, y_dim, hidden_size):
        super(CLUBSample, self).__init__()
        self.p_mu = nn.Sequential(nn.Linear(x_dim, hidden_size//2),
                                       nn.ReLU(),
                                       nn.Linear(hidden_size//2, y_dim))

        self.p_logvar = nn.Sequential(nn.Linear(x_dim, hidden_size//2),
                                       nn.ReLU(),
                                       nn.Linear(hidden_size//2, y_dim))

    def get_mu_logvar(self, x_samples):
        mu = self.p_mu(x_samples)
        logvar = self.p_logvar(x_samples)
        logvar = torch.clamp(logvar, min=-5.0, max=2.0)
        return mu, logvar
     
        
    def loglikeli(self, x_samples, y_samples):
        mu, logvar = self.get_mu_logvar(x_samples)
        return (-(mu - y_samples)**2 /logvar.exp()-logvar).sum(dim=1).mean(dim=0)
    

    def forward(self, x_samples, y_samples):
        mu, logvar = self.get_mu_logvar(x_samples)
        var = torch.exp(logvar) + 1e-6
        
        sample_size = x_samples.shape[0]
        #random_index = torch.randint(sample_size, (sample_size,)).long()
        random_index = torch.randperm(sample_size).long()
        
        # positive = - (mu - y_samples)**2 / logvar.exp()
        # negative = - (mu - y_samples[random_index])**2 / logvar.exp()
        
        positive = -((mu - y_samples) ** 2) / var
        negative = -((mu - y_samples[random_index]) ** 2) / var
        
        upper_bound = (positive.sum(dim = -1) - negative.sum(dim = -1)).mean()
        return upper_bound/2.

    def learning_loss(self, x_samples, y_samples):
        return - self.loglikeli(x_samples, y_samples)

def compute_dynamic_kd_weight_from_memory(self, indices, current_epoch, max_epoch):
    p_t = current_epoch / max_epoch

    # 计算历史平均损失
    avg_losses = self.loss_memory[indices] / torch.clamp(self.count_memory[indices], min=1)

    # 稳定性处理
    l_min, l_max = avg_losses.min(), avg_losses.max()
    if (l_max - l_min).item() < 1e-4:
        weights = torch.ones_like(avg_losses)
    else:
        l_norm = (avg_losses - l_min) / (l_max - l_min + 1e-6)
        weights = (1 - p_t) * l_norm + p_t * 1.0

    return weights.detach()
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        """
        Args:
            gamma: focusing parameter
            alpha: 类别权重 (Tensor shape [C] 或 None)
            reduction: 'mean', 'sum' or 'none'
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        """
        Args:
            logits: [B, C], 未经过 softmax 的模型输出
            targets: [B, C], one-hot 编码的目标
        Returns:
            focal loss
        """
        probs = F.softmax(logits, dim=1)  # [B, C]
        log_probs = F.log_softmax(logits, dim=1)  # [B, C]

        focal_weight = (1 - probs) ** self.gamma  # [B, C]
        
        if self.alpha is not None:
            alpha = self.alpha.to(logits.device)
            focal_weight = alpha * focal_weight  # 广播 alpha 权重
        
        loss = -targets * focal_weight * log_probs  # [B, C]
        loss = loss.sum(dim=1)  # [B]

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss  # [B]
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
    
    
def compute_prediction_distill_loss(outputs, args):
    logits_ct_final = outputs['logits_ct'][-1]
    logits_mix_final = outputs['final_mix_output']
    
    loss_pkd = F.kl_div(
        F.log_softmax(logits_ct_final, dim=1),
        F.softmax(logits_mix_final.detach(), dim=1),
        reduction='batchmean'
    )
    return loss_pkd

def compute_dynamic_kd_weight(L_cls_batch, current_epoch, max_epoch): 
    # L_cls_batch: [B], float tensor
    p_t = current_epoch / max_epoch
    l_min, l_max = L_cls_batch.min(), L_cls_batch.max()
    l_norm = (L_cls_batch - l_min) / (l_max - l_min + 1e-6)
    weights = (1 - p_t) * l_norm + p_t * 1.0
    return weights

def evaluate_multiclass_metrics(prob_list, pred_list, target_list):
    # 拼接所有样本
    target = torch.cat(target_list, dim=0).cpu().numpy() # [sample_num, ]
    pred = torch.cat(pred_list, dim=0).cpu().numpy() # [sample_num, ]
    prob = torch.cat(prob_list, dim=0).detach().cpu().numpy() # [sample_num, cls_num]

    num_classes = prob.shape[1]
    target_oh = np.eye(num_classes)[target]

    # 1. 分类报告
    report = classification_report(target, pred, output_dict=True, zero_division=0)

    # 2. 混淆矩阵
    cm = confusion_matrix(target, pred)

    # 3. 构建每类指标字典
    results_per_class = {}

    for i in range(num_classes):
        # 判断是否能安全计算 AUC
        if len(np.unique(target_oh[:, i])) < 2:
            auc = 'NA'
        else:
            auc = round(roc_auc_score(target_oh[:, i], prob[:, i]), 4)

        # 每类 accuracy
        idx = np.where(target == i)
        acc = round(accuracy_score(target[idx], pred[idx]), 4) if len(idx[0]) > 0 else 0.0

        # 从 classification_report 获取指标
        metrics = report.get(str(i), {'precision': 0, 'recall': 0, 'f1-score': 0, 'support': 0})
        results_per_class[f'class_{i}'] = {
            'acc': acc,
            'auc': auc,
            'precision': round(metrics['precision'], 4),
            'recall': round(metrics['recall'], 4),
            'f1-score': round(metrics['f1-score'], 4),
            'support': round(metrics['support'], 4)
        }

    # 4. 总体平均
    acc_all = round(accuracy_score(target, pred), 4)
    try:
        auc_all = round(roc_auc_score(target_oh, prob, average='macro', multi_class='ovr'), 4)
    except ValueError:
        auc_all = 'NA'

    avg_metrics = report.get('macro avg', {'precision': 0, 'recall': 0, 'f1-score': 0, 'support': 0})
    results_per_class['avg'] = {
        'acc': acc_all,
        'auc': auc_all,
        'precision': round(avg_metrics['precision'], 4),
        'recall': round(avg_metrics['recall'], 4),
        'f1-score': round(avg_metrics['f1-score'], 4),
        'support': round(avg_metrics['support'], 4)
    }
    
    return {
        "metrics": results_per_class,
        "confusion_matrix": cm
    }
    
def log_val_results(val_results, iteration, name= 'Task'):
    avg = val_results['metrics']['avg']
    per_class = {k: v for k, v in val_results['metrics'].items() if k != 'avg'}

    # 打印表头
    header = f"{'Class':<10} {'Acc':<8} {'AUC':<8} {'Prec':<8} {'Recall':<8} {'F1':<8} {'Support':<8}"
    logging.info(f"=== @ {name}  Results in Iteration {iteration} ===")
    logging.info(header)
    logging.info("-" * len(header))

    # 打印每类
    for cls_name, metrics in per_class.items():
        row = f"{cls_name:<10} {metrics['acc']:<8} {metrics['auc']:<8} {metrics['precision']:<8} {metrics['recall']:<8} {metrics['f1-score']:<8} {metrics['support']:<8}"
        logging.info(row)

    # 打印 avg
    logging.info("-" * len(header))
    row_avg = f"{'AVG':<10} {avg['acc']:<8} {avg['auc']:<8} {avg['precision']:<8} {avg['recall']:<8} {avg['f1-score']:<8} {avg['support']:<8}"
    logging.info(row_avg)
    logging.info("=" * len(header))
    
def softmax_kl_loss(input_logits, target_logits, reduction="none" ):
    """Takes softmax on both sides and returns KL divergence

    Note:
    - Returns the sum over all examples. Divide by the batch size afterwards
      if you want the mean.
    - Sends gradients to inputs but not the targets.
    """
    assert input_logits.size() == target_logits.size()
    input_log_softmax = F.log_softmax(input_logits, dim=1)
    target_softmax = F.softmax(target_logits, dim=1)

    # return F.kl_div(input_log_softmax, target_softmax)
    kl_div = F.kl_div(input_log_softmax, target_softmax, reduction=reduction)
    # mean_kl_div = torch.mean(0.2*kl_div[:,0,...]+0.8*kl_div[:,1,...])
    return kl_div

def temp_kl_loss(logit_s, logit_t,  temp=1.0, up_op=None):
    pred_s = F.softmax(logit_s/temp, dim=1)
    pred_t = F.softmax(logit_t/temp, dim=1)
    if up_op:
        pred_s = up_op(pred_s)
        pred_t = up_op(pred_t)
    # pred_s = torch.clamp(pred_s, min=0.005, max=1)
    # pred_t = torch.clamp(pred_t, min=0.005, max=1)
    pred_s = torch.log(pred_s)
    kl_loss = temp * temp * torch.mul(pred_t, torch.log(pred_t)-pred_s)
    kl_loss = torch.sum(kl_loss)
    return kl_loss

def temp_kl_loss_bs(logit_s, logit_t,  temp=1.0, up_op=None):
    pred_s = F.softmax(logit_s/temp, dim=1)
    pred_t = F.softmax(logit_t/temp, dim=1)
    if up_op:
        pred_s = up_op(pred_s)
        pred_t = up_op(pred_t)
 
    pred_s = torch.log(pred_s)
    kl_loss = temp * temp * torch.mul(pred_t, torch.log(pred_t)-pred_s) # [4,256]
    # kl_loss = torch.mean(kl_loss, dim=1) # [4]
    kl_loss =torch.sum(kl_loss, dim=1) 
    return kl_loss

def exp_w(loss):
    weight = torch.exp(loss) / (torch.exp(loss) + 1.0)
    return weight

def re_search(re_str, resume):
    match = re.search(re_str,  resume)
    if match:
        target = match.group(1)
        print(f'========== Find the net is {target} ===========')
        return target
    else:
        raise ValueError(f"Cannot extract net name from {resume}")