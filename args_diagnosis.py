#!/usr/bin/python
# -*- coding:utf-8 -*-

import argparse
import os
from datetime import datetime
from utils.logger import setlogger
import numpy as np
import logging

from utils.train_val_test import train_val_test
from datasets.XJTU_gearbox import dataset_save as XJTU_gearbox
from datasets.XJTU_spurgear import dataset_save as XJTU_spurgear
from datasets.OU_bearing import dataset_save as OU_bearing

args = None

def str2bool(v):
    """
    Robust boolean parsing for argparse.
    Accepts: true/false, yes/no, 1/0 (case-insensitive).
    """
    if isinstance(v, bool):
        return v
    v = str(v).strip().lower()
    if v in ('true', 't', 'yes', 'y', '1'):
        return True
    if v in ('false', 'f', 'no', 'n', '0'):
        return False
    raise argparse.ArgumentTypeError(f'Invalid boolean value: {v}')

def parse_args():
    parser = argparse.ArgumentParser(description='Train')

    # basic parameters
    parser.add_argument('--model_name', type=str, default='Liconvformer', help='the name of the model', choices=[
        'Liconvformer', 'CLFormer', 'convoformer_v1_small', 'mcswint',
         'MobileNet', 'MobileNetV2', 'ResNet18', 'MSResNet','TSANet_xiao','TSANet','DWTFormer','SWKAN'])
    parser.add_argument('--save_dataset', type=str2bool, default=True, help='whether saving the dataset')
    parser.add_argument('--normalize_type', type=str, default='0-1', help='data normalization methods',
                        choices=['0-1', '-1-1', 'mean-std'])
    parser.add_argument('--num_workers', type=int, default=0, help='the number of training process')
    parser.add_argument('--batch_size', type=int, default=32, help='the number of samples for each batch')

    # dataset parameters
    parser.add_argument('--dataset_name', type=str, default='XJTU_gearbox', help='the name of the dataset',
                        choices=['XJTU_gearbox', 'XJTU_spurgear', 'OU_bearing'])
    parser.add_argument('--xjtu_gearbox_dir', type=str, default='',
                        help='Path to the XJTU gearbox root folder that contains fault-mode subfolders '
                             '(e.g. .../data/XJTU_Gearbox/XJTU_Gearbox). Leave empty to auto-detect.')
    parser.add_argument('--sigma', type=float, default=0.0, help='the level of noise under noise task')

    # optimization information
    parser.add_argument('--lr', type=float, default=0.001, help='the initial learning rate')
    parser.add_argument('--patience', type=int, default=5, help='the para of lr scheduler')
    parser.add_argument('--min_lr', type=float, default=1e-5, help='the para of lr scheduler')
    parser.add_argument('--epoch', type=int, default=100, help='the max number of epoch')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='AdamW weight decay; 1e-2 对 160K 参数的小模型过强')

    # saving results
    parser.add_argument('--operation_num', type=int, default=5,
                        help='the repeat operation of model. If XJTU_spurgear, set 10; otherwise, set 5')
    parser.add_argument('--only_test', type=str2bool, default=False, help='loading the trained model if only test')
    '''
    # ================== 新增消融实验参数（仅对 TSANet_xiao 生效） ==================
    parser.add_argument('--tsdg_mode', type=str, default='tsdg',
                        choices=['tsdg', 'identity', 'cbam1d'],
                        help='TSDG replacement: tsdg (ours), identity (disable), cbam1d')
    parser.add_argument('--embedding_mode', type=str, default='smc',
                        choices=['smc', 'mc', 'conv'],
                        help='Embedding replacement: smc (ours), mc (Fang), conv (plain k=3)')
    parser.add_argument('--attention_mode', type=str, default='axial_bsa',
                        choices=['axial_bsa', 'original_bsa', 'msa', 'wsa'],
                        help='Attention replacement: axial_bsa (ours), original_bsa (BSA), msa, wsa')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='number of attention heads for msa/wsa')
    parser.add_argument('--window_size', type=int, default=16,
                        help='window size for wsa')
    # ========================================================================
    '''
    args = parser.parse_args()
    return args


args = parse_args()

if args.save_dataset:
    if args.dataset_name == 'XJTU_gearbox':
        XJTU_gearbox(args)
    elif args.dataset_name == 'XJTU_spurgear':
        XJTU_spurgear(args)
    elif args.dataset_name == 'OU_bearing':
        OU_bearing(args)

else:
    # create the result dir
    save_dir = os.path.join('./results/{}'.format(args.dataset_name))
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # -------- 为日志文件名添加消融后缀（仅当模型为 TSANet） ----------
        log_suffix = ""
    if args.model_name == "TSANet_xiao":
        log_suffix = (
            f"_tsdg_{args.tsdg_mode}"
            f"_attn_{args.attention_mode}"
            f"_embed_{args.embedding_mode}"
        )
    # ----------------------------------------------------------------
    # set the logger
    setlogger(os.path.join(save_dir, args.model_name + '.log'))

    # save the args
    logging.info("\n")
    time = datetime.strftime(datetime.now(), '%m-%d %H:%M:%S')
    logging.info('{}'.format(time))
    for k, v in args.__dict__.items():
        logging.info("{}: {}".format(k, v))

    # model operation
    Accuracy = []
    J = []
    operation = train_val_test(args)
    for i in range(args.operation_num):
        if args.only_test == 0:
            operation.setup(i)
            operation.train_val(i)
        else:
            operation.setup(i)
        acc, j = operation.test(i)
        Accuracy.append(acc)
        J.append(j)

        if i == 4 or i == 9:
            Accuracy = np.array(Accuracy)*100
            Accuracy_mean = Accuracy.mean()
            Accuracy_var = Accuracy.var()
            Accuracy_max = Accuracy.max()
            Accuracy_min = Accuracy.min()
            J = np.array(J)
            J_mean = J.mean()
            J_var = J.var()
            J_max = J.max()
            J_min = J.min()

            Accuracy_list = ', '.join(['{:.2f}'.format(acc) for acc in Accuracy])
            J_list = ', '.join(['{:.2f}'.format(j) for j in J])
            logging.info('All acc: {}, \nMean acc: {:.2f}, Var acc {:.2f}, Max acc {:.2f}, Min acc {:.2f}'.format(
                Accuracy_list, Accuracy_mean, Accuracy_var, Accuracy_max, Accuracy_min))
            logging.info('All J: {}, \nMean J: {:.2f}, Var J {:.2f}, Max J {:.2f}, Min J {:.2f}\n'.format(
                J_list, J_mean, J_var, J_max, J_min))
            Accuracy = []
            J = []

