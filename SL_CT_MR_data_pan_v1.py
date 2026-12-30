import os, cv2, random
import torch
import numpy as np
import glob
from torch.utils.data import Dataset
import h5py, logging
import itertools
from torch.utils.data.sampler import Sampler
from PIL import Image
from scipy.ndimage import zoom
import SimpleITK as sitk
import pandas as pd


class CLS_202503(Dataset):

    def __init__(self, args,   split='train', num=None, transform=None,  mr_transform=None, norm = 0):
        self._base_dir = args.root_path
        self.transform = transform
        self.trans = args.trans
        self.mr_transform = mr_transform
        self.split = split
        self.sample_list = []
        self.input_size = args.patch_size
        self.args = args
        self.task = args.task.split('_')[1]
        self.modality = args.task.split('_')[-1]
        
        self.norm = norm
        if args.num_classes == 3:
            if len(args.mode.split(',')) == 1 and split != 'train':
                if self.task == 'type':
                    excel_path = self._base_dir+f'/data_settings/CLS_202503/CT-T1-T2/patho_type/{split}_ids_labels.xlsx'
                else:
                    excel_path = self._base_dir+f'/data_settings/CLS_202503/CT-T1-T2/benign_maligant/{split}_ids_labels.xlsx'
            else:
                if self.task == 'type':
                    excel_path = self._base_dir+f'/data_settings/CLS_202503/{self.modality}/patho_type/{split}_ids_labels.xlsx'
                else:
                    excel_path = self._base_dir+f'/data_settings/CLS_202503/{self.modality}/benign_maligant/{split}_ids_labels.xlsx'
        else:
            excel_path = self._base_dir+f'/data_settings/CLS_202503/CT-T1-T2/benign_maligant/{split}_ids_labels.xlsx'
        
        df = pd.read_excel(excel_path,sheet_name='Sheet1',dtype=object)
        self.ID_list = list(map(str,list(df['ID'])))
        # 部分 excel（如 external_test / patho_type）没有 main_label_v2 列，回退到 label 列
        label_col = 'main_label_v2' if 'main_label_v2' in df.columns else 'label'
        self.label_list = list(map(str,list(df[label_col])))

        if split == 'train' or split == 'val':
            # texture / duct 列缺失时回退到主标签列（val 表通常没有这两列）
            texture_col = 'texture' if 'texture' in df.columns else label_col
            duct_col = 'duct' if 'duct' in df.columns else label_col
            self.label_texture_list = list(map(str,list(df[texture_col])))
            self.label_duct_list = list(map(str,list(df[duct_col])))
        
        if args.test_code == 1:
            if split == 'train' and args.vis == 1:
                test_nums = 45
            else:
                test_nums = 8
            
            self.ID_list = self.ID_list[:test_nums]
            self.label_list = self.label_list[:test_nums]
            if split == 'train':
                self.label_texture_list = self.label_texture_list[:test_nums]
                self.label_duct_list = self.label_duct_list[:test_nums]
            else:
                self.label_texture_list = self.label_list[:test_nums]
                self.label_duct_list = self.label_list[:test_nums]
            
        logging.info("{} total {} samples".format(split, len(self.ID_list)))

    def __len__(self):
        return len(self.ID_list)

    def __getitem__(self, idx):
        
        ID =  self.ID_list[idx]
        label_cls = self.label_list[idx]
        id = ID
        # id = str(ID).rjust(4,'0')
        # image_list = []
        # m_img_dic = {}
        sample= {}
        
        # m_img_dic = {}
        if self.split == 'train':
            if len(self.args.p_mode) >2:
                available_modalities = ['CT'] + self.args.p_mode.split('-')
            else:
                available_modalities = ['CT', self.args.p_mode]  
        else:
            available_modalities = ['CT']
        
        # ---------- 读取已存在模态 ----------
        for m in available_modalities:
            key = m.lower()
            if key == 'ct':
                # CT h5 位于 CT_h5_data/<子目录>/ 下，用 * 遍历所有子目录
                ct_dir = self._base_dir + '/MultiModal_h5_data/CT_h5_data'
                if id.startswith('2025'):
                    img_path_list = sorted(glob.glob(ct_dir + f'/*/{id}_*.h5'))
                else:
                    img_path_list = sorted(glob.glob(ct_dir + f'/*/{id}.h5'))
                    if not img_path_list:
                        # 形如 AHMU1_8000 的 ID 对应 AHMU1_8000_img.h5
                        img_path_list = sorted(glob.glob(ct_dir + f'/*/{id}_*.h5'))
                    if not img_path_list and id.isdigit():
                        # 纯数字 ID 按代码库惯例补零到 4 位，如 6 -> *_0006_*.h5
                        img_path_list = sorted(glob.glob(ct_dir + f'/*/*_{id.rjust(4, "0")}_*.h5'))
                if not img_path_list:
                    raise FileNotFoundError(f'CT h5 file not found for ID {id}')
                # 同一文件在多个子目录中重复时，按文件名去重
                unique_paths, seen_names = [], set()
                for p in img_path_list:
                    base = os.path.basename(p)
                    if base not in seen_names:
                        seen_names.add(base)
                        unique_paths.append(p)
                img_path_list = unique_paths
                ct_path = img_path_list[1] if len(img_path_list) > 1 else img_path_list[0]
                with h5py.File(ct_path, 'r') as h5f:
                    sample['ct'] = h5f['image'][:]
            elif key == 't2' or key == 't1':
                # MR h5 位于 MR_h5_data/MR_h5_data_*/<T1|T2>_data/ 下
                mr_dir = self._base_dir + f'/MultiModal_h5_data/MR_h5_data/MR_h5_data_*/{m}_data'
                m_path = sorted(glob.glob(mr_dir + f'/{id}_*.h5'))
                if not m_path:
                    m_path = sorted(glob.glob(mr_dir + f'/{id}*.h5'))
                if not m_path and id.isdigit():
                    m_path = sorted(glob.glob(mr_dir + f'/*_{id.rjust(4, "0")}_*.h5'))
                if not m_path:
                    raise FileNotFoundError(f'{m} h5 file not found for ID {id}')
                with h5py.File(m_path[0], 'r') as h5f:
                    sample[key] = h5f['image'][:]

            if  key == 't2' or key == 't1':
                # 未单独传入 mr_transform 时，MR 也走 transform，保证得到 tensor
                mr_trans = self.mr_transform if self.mr_transform is not None else self.transform
                if mr_trans is not None:
                    sample[key]  = mr_trans(sample[key] )
            elif key == 'ct':
                if self.transform is not None:
                    sample[key]  = self.transform(sample[key] )
            
            sample[key]  = sample[key] .permute(0, 3, 1, 2)
        
        
        sample['ID'] = ID
        sample['idx'] = idx
        sample['cls'] =  torch.tensor(int(label_cls), dtype=torch.long) 
        
        if self.split == 'train' or self.split == 'val':
            label_texture = self.label_texture_list[idx]
            label_duct = self.label_duct_list[idx]
            sample['texture'] = torch.tensor(int(label_texture), dtype=torch.long)
            sample['duct'] =  torch.tensor(int(label_duct), dtype=torch.long)
            
        
        return  sample
       
        
class CenterCrop(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, image):
        

        # pad the sample if necessary
        if image.shape[0] <= self.output_size[0] or image.shape[1] <= self.output_size[1] or image.shape[2] <= \
                self.output_size[2]:
            ph = max((self.output_size[0] - image.shape[0]) // 2 + 3, 0)
            pw = max((self.output_size[1] - image.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - image.shape[2]) // 2 + 3, 0)
            image = np.pad(image, [(ph, ph), (pw, pw), (pd, pd)],
                           mode='constant', constant_values=0)
            # label = np.pad(label, [(ph, ph), (pw, pw), (pd, pd)],
            #                mode='constant', constant_values=0)
            # ori_GT = np.pad(ori_GT, [(pw, pw), (ph, ph), (pd, pd)],
            #                mode='constant', constant_values=0)

        (h,w ,d) = image.shape

        h1 = int(round((h - self.output_size[0]) / 2.))
        w1 = int(round((w - self.output_size[1]) / 2.))
        d1 = int(round((d - self.output_size[2]) / 2.))

        # label = label[h1:h1 + self.output_size[0], w1:w1 +
        #               self.output_size[1], d1:d1 + self.output_size[2]]
       
        image = image[h1:h1 + self.output_size[0], w1:w1 +
                      self.output_size[1], d1:d1 + self.output_size[2]]

        return image

class ToTensor(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, image):
        # image = sample['image']
        image = image.reshape(
            1, image.shape[0], image.shape[1], image.shape[2]).astype(np.float32)
        
        return torch.from_numpy(image)
class RandomCrop2(object):
    """
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    """

    def __init__(self, output_size, with_sdf=False):
        self.output_size = output_size
        self.with_sdf = with_sdf

    def __call__(self, image):
        # image, label = sample['image'], sample['label']
        # if self.with_sdf:
        #     sdf = sample['sdf']

        # pad the sample if necessary
        if image.shape[0] <= self.output_size[0] or image.shape[1] <= self.output_size[1] or image.shape[2] <= \
                self.output_size[2]:
            pw = max((self.output_size[0] - image.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - image.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - image.shape[2]) // 2 + 3, 0)
            image = np.pad(image, [(pw, pw), (ph, ph), (pd, pd)],
                           mode='constant', constant_values=0)
            # label = np.pad(label, [(pw, pw), (ph, ph), (pd, pd)],
            #                mode='constant', constant_values=0)
           
            
            if self.with_sdf:
                sdf = np.pad(sdf, [(pw, pw), (ph, ph), (pd, pd)],
                             mode='constant', constant_values=0)

        (w, h, d) = image.shape

        w1 = np.random.randint(0, w - self.output_size[0])
        h1 = np.random.randint(0, h - self.output_size[1])
        d1 = max((d - self.output_size[2]) // 2, 0)

        # label = label[w1:w1 + self.output_size[0], h1:h1 +
        #               self.output_size[1], d1:d1 + self.output_size[2]]
        
        image = image[w1:w1 + self.output_size[0], h1:h1 +
                      self.output_size[1], d1:d1 + self.output_size[2]]
        # if self.with_sdf:
        #     sdf = sdf[w1:w1 + self.output_size[0], h1:h1 +
        #               self.output_size[1], d1:d1 + self.output_size[2]]
        #     return {'image': image, 'label': label,   'sdf': sdf}
        # else:
        return image
class RandomRotFlip(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, image):
        # image, label = sample['image'], sample['label']
        k = np.random.randint(0, 4)
        image = np.rot90(image, k)
        # label = np.rot90(label, k)
       
        axis = np.random.randint(0, 2)
        
        image = np.flip(image, axis=axis).copy()
        # label = np.flip(label, axis=axis).copy()
        

        return image




class RandomCrop(object):
    """
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    """

    def __init__(self, output_size, with_sdf=False):
        self.output_size = output_size
        self.with_sdf = with_sdf

    def __call__(self, image):
        # image, label = sample['image'], sample['label']
        # if self.with_sdf:
        #     sdf = sample['sdf']

        # pad the sample if necessary
        if image.shape[0] <= self.output_size[0] or image.shape[1] <= self.output_size[1] or image.shape[2] <= \
                self.output_size[2]:
            pw = max((self.output_size[0] - image.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - image.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - image.shape[2]) // 2 + 3, 0)
            image = np.pad(image, [(pw, pw), (ph, ph), (pd, pd)],
                           mode='constant', constant_values=0)
            # label = np.pad(label, [(pw, pw), (ph, ph), (pd, pd)],
            #                mode='constant', constant_values=0)
           
            
            if self.with_sdf:
                sdf = np.pad(sdf, [(pw, pw), (ph, ph), (pd, pd)],
                             mode='constant', constant_values=0)

        (w, h, d) = image.shape
        # if np.random.uniform() > 0.33:
        #     w1 = np.random.randint((w - self.output_size[0])//4, 3*(w - self.output_size[0])//4)
        #     h1 = np.random.randint((h - self.output_size[1])//4, 3*(h - self.output_size[1])//4)
        # else:
        w1 = np.random.randint(0, w - self.output_size[0])
        h1 = np.random.randint(0, h - self.output_size[1])
        d1 = np.random.randint(0, d - self.output_size[2])

        # label = label[w1:w1 + self.output_size[0], h1:h1 +
        #               self.output_size[1], d1:d1 + self.output_size[2]]
        
        image = image[w1:w1 + self.output_size[0], h1:h1 +
                      self.output_size[1], d1:d1 + self.output_size[2]]
        # if self.with_sdf:
        #     sdf = sdf[w1:w1 + self.output_size[0], h1:h1 +
        #               self.output_size[1], d1:d1 + self.output_size[2]]
        #     return {'image': image, 'label': label,   'sdf': sdf}
        # else:
        return image
class RandomRotFlip(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, image):
        # image, label = sample['image'], sample['label']
        k = np.random.randint(0, 4)
        image = np.rot90(image, k)
        # label = np.rot90(label, k)
       
        axis = np.random.randint(0, 2)
        
        image = np.flip(image, axis=axis).copy()
        # label = np.flip(label, axis=axis).copy()
        

        return image



