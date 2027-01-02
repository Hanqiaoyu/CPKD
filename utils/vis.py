import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
import logging
# from umap import UMAP
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import torch.nn.functional as F
from tqdm import tqdm 
import seaborn as sns
import matplotlib.colors as mcolors
from matplotlib.patches import Wedge
from matplotlib.legend_handler import HandlerPatch
def generate_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)   
def visualize_tsne(feat_direct_np, feat_indirect_np, save_path="tsne_dual_linked.png", line = False, mode = 't-sne'): # [N, 128]
    
    # Step 1: 拼接特征与标签
    features = np.concatenate([feat_direct_np, feat_indirect_np], axis=0)  # [2N, 128]
    num_samples = feat_direct_np.shape[0]
    labels = np.array([0]*len(feat_direct_np) + [1]*len(feat_indirect_np))
    
    
    # Step 2: t-SNE 降维
    if mode.lower() != 'umap':
        tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
        reduced = tsne.fit_transform(features)  # [2N, 2]
    # else:
    #     save_path = save_path.replace('tsne', 'umap')
    #     reduced = UMAP(n_components=2, random_state=42).fit_transform(features)
    
    # Step 3: 归一化到 [0, 1]
    min_vals = reduced.min(axis=0)
    max_vals = reduced.max(axis=0)
    reduced_norm = (reduced - min_vals) / (max_vals - min_vals)  # [2N, 2]
    # todo check
    unique_coords = np.unique(reduced_norm, axis=0)
    logging.info(f"Total points: {reduced_norm.shape[0]}, Unique coords: {unique_coords.shape[0]}")
    # logging.info("Shapes:", feat_direct_np.shape, feat_indirect_np.shape)
    # logging.info("TSNE input shape:", features.shape)
    # logging.info("TSNE output shape:", reduced.shape)
    assert reduced.shape[0] == features.shape[0], "t-SNE 输出数量不等于输入数量"
    # Step 3: 分离 direct 与 indirect 的 t-SNE 结果
    # B = len(feat_direct_np)
    reduced_direct = reduced_norm[:num_samples] #[N, 2]
    reduced_indirect = reduced_norm[num_samples:] #[N, 2]
    

    # Step 4: 绘图
    plt.figure(figsize=(6, 6))
    plt.rcParams["font.family"] = "Times New Roman"

    # 画连线（每个样本的 direct 和 indirect 之间）
    if line:
        save_path = save_path.replace('.png', '_with_line.png')
        for i in range(num_samples):
            plt.plot(
                [reduced_direct[i, 0], reduced_indirect[i, 0]],
                [reduced_direct[i, 1], reduced_indirect[i, 1]],
                color='gray', linestyle='--', linewidth=0.6, alpha=0.6
            )

    # 画散点
    plt.scatter(reduced_direct[:, 0], reduced_direct[:, 1], c='blue', label='Direct Feature', alpha=0.8, s=20)
    plt.scatter(reduced_indirect[:, 0], reduced_indirect[:, 1], c='red', label='Indirect Feature', alpha=0.8, s=20)

    # 设置标签
    plt.title("T-SNE of MR Direct & Indirect Features", fontsize=14)
    plt.xlabel("")
    plt.ylabel("")
    plt.xticks([0.0, 0.2, 0.4, 0.8, 1.0])
    plt.yticks([0.0, 0.2, 0.4, 0.8, 1.0])
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    # plt.xlim(0, 1)
    # plt.ylim(0, 1)
    plt.legend(fontsize=12)
    plt.grid(False)
    plt.tight_layout()

    # Step 5: 保存图像
    plt.savefig(save_path, dpi=300)
    plt.close()
    logging.info(f"[✓] t-SNE with pairwise lines saved in {save_path}")
    
    
def visualize_heatmap(
    mr_feat_raw, mr_direct_feat, direct_proj_layer,
    mr_input,  alpha=0.4, save_dir="heatmap_overlay.png", sample_id = '001'
):
    
    # 1. 上采样回原图大小
    generate_folder(save_dir)
    mr_feat_raw = mr_feat_raw.unsqueeze(0)
    feat_raw_up = F.interpolate(mr_feat_raw, size=mr_input.shape[1:], mode='trilinear', align_corners=False) # [4,256,2,7,7]
    feat_raw_up = feat_raw_up[0].detach().cpu()  # [256, 32, 224, 224]

    # 2. 反向投影向量（[128] → [256]）
    W_direct = direct_proj_layer.weight.detach().cpu()  # [128, 256]
    direct_vec = torch.matmul(mr_direct_feat.detach().cpu(), W_direct)  # [256]

    # 3. 计算每 voxel 的余弦相似度 → heatmap [32, 224, 224]
    feat_flat = feat_raw_up.permute(1, 2, 3, 0).reshape(-1, 256)  # [N, 256]
    similarity = F.cosine_similarity(feat_flat, direct_vec.unsqueeze(0), dim=1)
    heatmap = similarity.view(32, 224, 224)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())  # 归一化

    # 4. 可视化与叠加
    for slice_idx in tqdm(range(heatmap.shape[0]), ncols=70, desc= f'Vis features ID: {sample_id}'):
        slice_heat = heatmap[slice_idx]
        slice_raw = mr_input[0,  slice_idx,:,:].detach().cpu()

        plt.figure(figsize=(8, 4))
        plt.imshow(slice_raw, cmap='gray')
        plt.imshow(slice_heat, cmap='jet', alpha=alpha)
        plt.title(f"Sample {sample_id}_slice_{slice_idx}  ")
        plt.axis('off')
        plt.savefig(os.path.join(save_dir, f'{sample_id}_slice_{slice_idx}.png'), dpi=300)
        plt.close()

def save_gradcam_overlay(mr_input, heatmap, alpha=0.4, save_dir="gradcam_output", sample_id="001"):
    os.makedirs(save_dir, exist_ok=True)
    
    # 获取原图: mr_input shape [1, 32, 224, 224]
    slices = mr_input[0].detach().cpu()  # [32, 224, 224]
    
    for i in tqdm(range(heatmap.shape[0]), desc=f"Saving Grad-CAM slices for {sample_id}"):
        img = slices[i].numpy()
        cam = heatmap[i].detach().cpu().numpy()

        plt.figure(figsize=(6, 4))
        plt.imshow(img, cmap='gray')
        plt.imshow(cam, cmap='jet', alpha=alpha)
        plt.axis('off')
        plt.title(f"{sample_id}_slice_{i}")
        plt.savefig(os.path.join(save_dir, f"{sample_id}_slice_{i}.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
def visualize_heatmap2(
    mr_feat,
    mr_input,  save_dir, sample_id , alpha 
):
    
    # 1. 上采样回原图大小
    generate_folder(save_dir)
    mr_feat = mr_feat.unsqueeze(0) # [1, 1024, 1, 7, 7]
    feat_map_up = F.interpolate(mr_feat, size=mr_input.shape[1:], mode='trilinear', align_corners=False) # [4,256,2,7,7]
    feat_map_up = feat_map_up.squeeze(0)
    
    heatmap = feat_map_up.mean(dim=0)
    heatmap = heatmap.clamp(min=0)
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-6) # [32, 224, 224]
    
    save_gradcam_overlay(mr_input, heatmap=heatmap, save_dir=save_dir, sample_id = sample_id, alpha=alpha)
    
    
def tsne_visualize(feat_all, labels, save_path='tsne_vis.png', title ='t-SNE of Sample Features', colors=['gray', 'green', 'red'], normalize_tsne=False, stand_tsne = False, tsne_init = 'random',perplexity = 10):
    print("[Info] Start t-SNE visualization")
    
    # Step 1: Feature Pooling + Flatten → [N, 256]
    if isinstance(feat_all, np.ndarray):
        feat_tensor = torch.tensor(feat_all)
    else:
        feat_tensor = feat_all

    print(f"[Shape] feat_all: {feat_tensor.shape}")
    print(f"[Stats] mean: {feat_tensor.mean().item():.4f}, std: {feat_tensor.std().item():.4f}")

    feat_pooled = torch.nn.functional.adaptive_avg_pool3d(feat_tensor, output_size=(1, 1, 1))  # [N, 256, 1, 1, 1]
    feat_flatten = feat_pooled.view(feat_pooled.size(0), -1).cpu().detach().numpy()  # [N, 256]

    # Step 1.5: Optional Standardization (can help t-SNE)
    if stand_tsne:
        feat_flatten -= feat_flatten.mean(axis=0)
        feat_flatten /= (feat_flatten.std(axis=0) + 1e-8)

    # Step 2: Ensure labels is a NumPy array
    labels = np.array(labels)
    print(f"[Check] labels shape: {labels.shape}, unique: {np.unique(labels)}")

    # Step 3: t-SNE 降维到2D
    try:
        tsne = TSNE(n_components=2, random_state=42, init=tsne_init, perplexity= perplexity)
        feat_tsne = tsne.fit_transform(feat_flatten)  # [N, 2]
    except Exception as e:
        print("[Error] t-SNE failed:", e)
        return

    # Step 4: 检查 t-SNE 输出是否正常
    if np.isnan(feat_tsne).any() or np.isinf(feat_tsne).any():
        print("[Error] t-SNE output contains NaN or Inf")
        return
    print(f"[Debug] t-SNE min: {feat_tsne.min():.3f}, max: {feat_tsne.max():.3f}")
    print(f"[Debug] First 5 points:\n{feat_tsne[:5]}")
    # nomralize_tsne  
    if normalize_tsne:
        feat_tsne_min = feat_tsne.min(axis=0, keepdims=True)
        feat_tsne_max = feat_tsne.max(axis=0, keepdims=True)
        feat_tsne = (feat_tsne - feat_tsne_min) / (feat_tsne_max - feat_tsne_min + 1e-8)  # 归一化到 [0,1]
        print(f"After normalized tsne min: {feat_tsne.min():.3f}, max: {feat_tsne.max():.3f}")
    # Step 5: 可视化
    num_classes = len(np.unique(labels))
    plt.figure(figsize=(8, 6))
    
    # 如果没有提供颜色列表，使用默认色板
    if colors is None:
        palette = sns.color_palette("hsv", num_classes)
    else:
        assert len(colors) >= num_classes, "颜色数量必须不小于类别数"
        palette = colors

    for class_idx in range(num_classes):
        idxs = labels == class_idx
        if np.sum(idxs) == 0:
            print(f"[Warning] No points for class {class_idx}")
            continue
        
            
        plt.scatter(feat_tsne[idxs, 0], feat_tsne[idxs, 1],
                        label=f'Class {class_idx}', alpha=0.8, s=40, color=palette[class_idx])

    plt.legend()
    plt.title(title)
    plt.xlim(feat_tsne[:, 0].min() - 5, feat_tsne[:, 0].max() + 5)
    plt.ylim(feat_tsne[:, 1].min() - 5, feat_tsne[:, 1].max() + 5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[✔] t-SNE visualization saved to: {save_path}")
    
class MixedDot:
    def __init__(self, color1, color2):
        self.color1 = color1
        self.color2 = color2

class HalfCircleHandler(HandlerPatch):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        center = (xdescent + width / 2, ydescent + height / 2)
        r = min(width, height) / 2
        wedge1 = Wedge(center, r, 0, 180, facecolor=orig_handle.color1, edgecolor='black')
        wedge2 = Wedge(center, r, 180, 360, facecolor=orig_handle.color2, edgecolor='black')
        wedge1.set_transform(trans)
        wedge2.set_transform(trans)
        return [wedge1, wedge2]

# ✅ t-SNE 可视化主函数
def tsne_visualize_mixed(
    feat_all, labels, save_path='tsne_vis.png',
    title='t-SNE of Sample Features',
    colors=['blue', 'gray', 'yellow'],
    target_class=None
):
    print("[Info] Start t-SNE visualization")
    
    if isinstance(feat_all, torch.Tensor):
        feat_all = feat_all.detach().cpu().numpy()

    if feat_all.ndim == 5:
        # [N, C, D, H, W] → Global avg pooling
        feat_all = feat_all.mean(axis=(2, 3, 4))  # → [N, C]
    elif feat_all.ndim == 2:
        pass
    else:
        raise ValueError(f"Unsupported input shape: {feat_all.shape}")

    # Z-score normalization
    feat_all -= feat_all.mean(axis=0)
    feat_all /= (feat_all.std(axis=0) + 1e-8)

    labels = np.array(labels)
    tsne = TSNE(n_components=2, random_state=42, init='pca', perplexity=30)
    feat_tsne = tsne.fit_transform(feat_all)

    plt.figure(figsize=(8, 6))
    palette = sns.color_palette("hsv", np.max(labels)+1)
    mixdot_radius = 0.22
    ax = plt.gca()
    ax.set_aspect('equal')  # 确保正圆显示

    for class_idx in np.unique(labels):
        idxs = labels == class_idx
        if target_class is not None and class_idx == target_class:
            for x, y in feat_tsne[idxs]:
                wedge1 = Wedge((x, y), mixdot_radius, 0, 180, facecolor=colors[0], edgecolor='none', linewidth=0.2)
                wedge2 = Wedge((x, y), mixdot_radius, 180, 360, facecolor=colors[2], edgecolor='none', linewidth=0.2)
                plt.gca().add_patch(wedge1)
                plt.gca().add_patch(wedge2)
        else:
            plt.scatter(feat_tsne[idxs, 0], feat_tsne[idxs, 1], s=40, label=f'Class {class_idx}', color=palette[class_idx])

    # 自定义 legend
    handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=palette[i], markersize=8)
               for i in np.unique(labels) if i != target_class]
    labels_list = [f'Class {i}' for i in np.unique(labels) if i != target_class]

    if target_class is not None:
        handles.append(MixedDot(colors[0], colors[2]))
        labels_list.append(f'Class {target_class}')

    plt.legend(handles, labels_list, handler_map={MixedDot: HalfCircleHandler()})
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[✔] t-SNE visualization saved to: {save_path}")

