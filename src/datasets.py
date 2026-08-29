import collections
import csv
from pathlib import Path

import pandas as pd
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

# TODO Task 1b - Implement LesionDataset
#        You must implement the __init__, __len__ and __getitem__ methods.
#
#        The __init__ function should have the following prototype
#          def __init__(self, img_dir, labels_fname):
#            - img_dir is the directory path with all the image files
#            - labels_fname is the csv file with image ids and their 
#              corresponding labels
#
#        Note: You should not open all the image files in your __init__.
#              Instead, just read in all the file names into a list and
#              open the required image file in the __getitem__ function.
#              This prevents the machine from running out of memory.
#
# TODO Task 1e - Add augment flag to LesionDataset, so the __init__ function
#                now look like this:
#                   def __init__(self, img_dir, labels_fname, augment=False):
#
#Solution to Task 1b

class LesionDataset_check(torch.utils.data.Dataset):
    def __init__(self, img_dir, labels_fname):
        self.img_dir = img_dir
        self.df = pd.read_csv(labels_fname)
        self.img_ids = self.df['image'].tolist()
        self.labels = self.df.columns[1:].tolist()

        
    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        label = self.labels[idx]
        img_path = Path(self.img_dir) / f'{img_id}.jpg'
        image = Image.open(img_path)
        return image, label

    def __len__(self):
        return len(self.df) 


  
# Task 1e - if augment is True then you should also initialize
# any data augmentation transforms you wish to use.

class LesionDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, labels_fname, augment=False):
        self.img_dir = img_dir
        self.df = pd.read_csv(labels_fname)
        self.img_ids = self.df['image'].tolist()
        self.label_cols = self.df.columns[1:].tolist()
        self.augment = augment

        self.resize_images = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(
        mean=[0.7847, 0.5462, 0.5668],
        std=[0.1307, 0.1476, 0.1645]),
        ])        

        if augment:
            self.aug_transform = transforms.Compose([
                transforms.Resize(224),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(degrees=35),               
        #        transforms.Grayscale(3),
                transforms.ColorJitter(brightness=0.2, contrast=0.3, hue=0.1),                
                transforms.ToTensor(),
                transforms.Normalize(
        mean=[0.7847, 0.5462, 0.5668],
        std=[0.1307, 0.1476, 0.1645]),
        ])                            
                       
    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_path = Path(self.img_dir) / f'{img_id}.jpg'
        try:
            img = Image.open(img_path)
            if self.augment:
                img_tensor = self.aug_transform(img)
            else:
                img_tensor = self.resize_images(img)  
        except Exception as e:
            print(f'Image path error: {e}')

        label = self.df.iloc[idx, 1:].values
        label_idx = np.argmax(label)
        
        return img_tensor, torch.tensor(label_idx)    

    def __len__(self):
        return len(self.img_ids)
     


