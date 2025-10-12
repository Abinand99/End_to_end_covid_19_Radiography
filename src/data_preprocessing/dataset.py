import os
import pandas as pd
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


class X_RayDataset(Dataset):
    def __init__(self, dataframe, transform=None, is_train=True):
        self.dataframe = dataframe
        self.transform = transform
        self.is_train = is_train

        # Encode label
        self.label_encoder = LabelEncoder()
        self.labels = self.label_encoder.fit_transform(self.dataframe['label'])
        # print(self.labels)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.iloc[idx]['image_path']
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

    # Giving class weights
    def get_class_weights(self):
        class_counts = Counter(self.labels)
        total_samples = len(self.labels)
        class_weights = {cls: total_samples / (len(class_counts) * count)
                        for cls, count in class_counts.items()}
        # return torch.tensor([class_weights[i] for i in range(len(class_counts))], dtype=torch.float32)
        return class_weights
    
def load_data(base_path, classes):
    data = {'image_path':[],'label':[]}
    for class_name in classes:
        class_path = os.path.join(base_path, class_name, 'images')
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            data['image_path'].append(img_path)
            data['label'].append(class_name)

    return pd.DataFrame(data=data)


def split_data(df, test_size,val_size,random_state,stratify_col='label'):
    train_df , temp_df = train_test_split(df,
                                          test_size = test_size, 
                                          stratify = df[stratify_col],
                                          random_state = random_state)
    val_df, test_df = train_test_split(temp_df, 
                                       test_size=val_size, 
                                       stratify=df[stratify_col], 
                                       random_state=random_state)
    return train_df,val_df,test_df
