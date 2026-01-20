import os
import random
import numpy as np
from PIL import Image
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import glob

class LOLDataset(data.Dataset):
    def __init__(self, root_path, mode='train', patch_size=48):
        self.mode = mode
        self.patch_size = patch_size
        
        if mode == 'train':
            self.low_files = sorted(glob.glob(os.path.join(root_path, 'our485', 'low', '*.png')))
            self.high_files = sorted(glob.glob(os.path.join(root_path, 'our485', 'high', '*.png')))
        else:
            self.low_files = sorted(glob.glob(os.path.join(root_path, 'eval15', 'low', '*.png')))
            self.high_files = sorted(glob.glob(os.path.join(root_path, 'eval15', 'high', '*.png')))

    def __getitem__(self, index):
        low_img = Image.open(self.low_files[index]).convert('RGB')
        high_img = Image.open(self.high_files[index]).convert('RGB')
        
        img_id = os.path.splitext(os.path.basename(self.low_files[index]))[0]

        if self.mode == 'train':
            i, j, h, w = transforms.RandomCrop.get_params(low_img, output_size=(self.patch_size, self.patch_size))
            low_img = TF.crop(low_img, i, j, h, w)
            high_img = TF.crop(high_img, i, j, h, w)
            
            if random.random() > 0.5:
                low_img = TF.hflip(low_img)
                high_img = TF.hflip(high_img)
            if random.random() > 0.5:
                low_img = TF.vflip(low_img)
                high_img = TF.vflip(high_img)
                

        low_img = TF.to_tensor(low_img)
        high_img = TF.to_tensor(high_img)
        
        return low_img, high_img, img_id

    def __len__(self):
        return len(self.low_files)