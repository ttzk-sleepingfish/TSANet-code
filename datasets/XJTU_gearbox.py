import os
from tqdm import tqdm
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from sklearn.utils import shuffle

from datasets.data_pre import *

REPO_ROOT = '/home/tangzihuan/Data'
SAVE_DATASET_DIR = os.path.join(REPO_ROOT, 'data', 'save_dataset')

label = [i for i in range(0, 9)]

def _find_xjtu_gearbox_data_dir(args):
    """
    Find the folder that contains fault-mode subfolders for XJTU gearbox.

    Expected layout example:
      <repo>/data/XJTU_Gearbox/XJTU_Gearbox/<fault_mode>/Data_Chan1.txt, Data_Chan2.txt
    """
    user_path = getattr(args, 'xjtu_gearbox_dir', '') or ''
    if user_path:
        user_path = os.path.abspath(user_path)
        if not os.path.exists(user_path):
            raise FileNotFoundError(f'--xjtu_gearbox_dir not found: {user_path}')
        return user_path

    candidates = [
        os.path.join(REPO_ROOT, 'data', 'XJTU_Gearbox', 'XJTU_Gearbox'),
        os.path.join(REPO_ROOT, 'data', 'XJTU_Gearbox'),
        os.path.join(REPO_ROOT, 'data', 'XJTUGearbox'),
        os.path.join(REPO_ROOT, 'data', 'XJTUGearbox', 'XJTUGearbox'),
    ]
    for c in candidates:
        if os.path.exists(c):
            return c

    raise FileNotFoundError(
        'Cannot find XJTU gearbox dataset root. '
        'Put data under <repo>/data/ (e.g. data/XJTU_Gearbox/XJTU_Gearbox), '
        'or pass --xjtu_gearbox_dir to args_diagnosis.py.'
    )

# load dataset
class dataset(Dataset):
    def __init__(self, list_data, transform):
        # Keep data as numpy/object arrays (not forcing .tolist()) so transforms can work.
        self.seq_data = list_data['data']
        self.labels = list_data['label']
        self.transforms = transform

    def __len__(self):
        return len(self.seq_data)

    def __getitem__(self, item):
        seq = self.seq_data[item]
        lab = self.labels[item]
        # Ensure numpy array for downstream transforms.
        seq = np.asarray(seq, dtype=np.float32)
        seq = self.transforms(seq)
        return seq, lab


# save dataset
def dataset_save(args):
    data1 = []
    lab1 = []
    data_dir = _find_xjtu_gearbox_data_dir(args)
    fault_mode = sorted([f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))])

    for label, fault_name in enumerate(fault_mode):
        fault_path = os.path.join(data_dir, fault_name)

        # Each fault-mode folder should contain two channel files (Chan1/Chan2).
        channel_files = sorted(os.listdir(fault_path))
        if len(channel_files) < 2:
            raise FileNotFoundError(
                f'Expect at least 2 channel files in {fault_path}, but got: {channel_files}'
            )

        # Prefer explicit Chan1/Chan2 naming if present.
        chan1_name = next((f for f in channel_files if 'Chan1' in f), channel_files[0])
        chan2_name = next((f for f in channel_files if 'Chan2' in f), None)
        if chan2_name is None:
            # Fallback: pick the other file.
            chan2_name = channel_files[1] if chan1_name == channel_files[0] else channel_files[0]

        path1 = os.path.join(fault_path, chan1_name)
        path2 = os.path.join(fault_path, chan2_name)

        d, l = data_load(args, path1, path2, label)
        data1.extend(d)
        lab1.extend(l)

    os.makedirs(SAVE_DATASET_DIR, exist_ok=True)
    # Important: keep `data` as 1-D object array.
    # Each element is a sample with shape (2, 1024), so that pandas
    # can build columns with 1-D arrays later.
    data_obj = np.array(data1, dtype=object)  # shape: (N,)
    lab_arr = np.asarray(lab1, dtype=np.int64)  # shape: (N,)

    # Save as an object array so later `np.load(..., allow_pickle=True)` works.
    list_data = np.empty(2, dtype=object)
    list_data[0] = data_obj
    list_data[1] = lab_arr
    np.save(os.path.join(SAVE_DATASET_DIR, args.dataset_name + '.npy'), list_data)
    return data_obj, lab_arr
'''
    fault_mode = os.listdir(os.path.join(data_dir))

    for i in tqdm(range(9)):  # the number of fault mode
        channel = os.listdir(os.path.join(data_dir, fault_mode[i]))  # two sensor channels

        path1 = os.path.join(data_dir+'/'+fault_mode[i], channel[0])
        path2 = os.path.join(data_dir + '/' + fault_mode[i], channel[1])
        data, lab = data_load(args, path1, path2, label=label[i])
        data1 += data
        lab1 += lab
'''




# load data from the file
def data_load(args, root1, root2, label):
    data = []
    lab = []
    fl = pd.read_csv(root1, sep='\t',  header=None, skiprows=100)
    fl = fl.values
    fl = np.array(fl, dtype=np.float32).reshape(-1)
    f2 = pd.read_csv(root2, sep='\t',  header=None, skiprows=100)
    f2 = f2.values
    f2 = np.array(f2, dtype=np.float32).reshape(-1)

    length = 1500*1200  # all samples
    start, end = 0, 1024
    while end <= length:
        x1 = fl[start:end]
        x2 = f2[start:end]
        sample = np.concatenate((x1, x2), axis=0).reshape(2, -1)
        data.append(sample)
        lab.append(label)
        start += 1500
        end += 1500
    return data, lab


class XJTU_gearbox(object):
    num_sensor = 2
    num_classes = 9

    # load dataset for operation
    def data_prepare(self, args, op_num):

        # load the datasets
        list_data = np.load(os.path.join(SAVE_DATASET_DIR, args.dataset_name + '.npy'), allow_pickle=True)
        data = list_data[0]
        labels = list_data[1]

        # different operations using different datasets to train, val and test
        indices = np.arange(len(labels))
        train_idx, val_test_idx = train_test_split(
            indices, test_size=7/12, random_state=op_num, stratify=labels
        )
        val_idx, test_idx = train_test_split(
            val_test_idx, test_size=4/7, random_state=op_num, stratify=labels[val_test_idx]
        )
        # test_pd = test_pd.sort_values('label')  # sorting the test set

        # the way of data preprocess
        train_preprocess = Compose([Normalize(args.normalize_type), Retype()])
        test_preprocess = Compose([RandomAddGaussian(args.sigma), RandomScale(args.sigma),
                                   Normalize(args.normalize_type), Retype()])

        train_dataset = dataset(
            list_data={"data": data[train_idx], "label": labels[train_idx]},
            transform=train_preprocess,
        )
        val_dataset = dataset(
            list_data={"data": data[val_idx], "label": labels[val_idx]},
            transform=train_preprocess,
        )
        test_dataset = dataset(
            list_data={"data": data[test_idx], "label": labels[test_idx]},
            transform=test_preprocess,
        )
        return train_dataset, val_dataset, test_dataset

