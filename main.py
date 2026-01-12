#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import time
import json
import argparse
import wandb
import math
from functools import partial
from scipy.stats import spearmanr

import torch
from torch import nn
import torch.optim
import torch.utils
from torch.utils.data import DataLoader

from utils.seed import fix_seed
from dataset.CALiSol.ConductivityDataset import ConductivityDataset, custom_collate_fn as custom_collate_CALiSol
from dataset.DiffMixData.DiffMixData import DiffMixData, custom_collate_fn as custom_collate_DiffMix
from models.EGNN_linear import EGNN_linear
from models.TFN_linear import TFN_linear
from models.TFN_atten import TFN_atten
from models.EGNN_atten import EGNN_atten
from models.MolSets import MolSets
from models.Pre_embd_MM_MoLFormer import MM_MoLFormer
from models.Basics import BaseLineMLP
from models.GeoMix import GeoMix
from models.GeoMix_ctrf import GeoMix as GeoMix_ctrf

torch.autograd.set_detect_anomaly(True)


parser = argparse.ArgumentParser(description='Ours')

# Model
parser.add_argument('--exp_name', type=str, default='test', help='str type. name of the experiment (default: test)')
parser.add_argument('--model', type=str, default='EGNN_linear', help='which model (default: MoLFormer)')
parser.add_argument('--encoder', type=str, default="EGNN", help='graph encoder (default: EGNN)')
parser.add_argument('--num_conv_layer', type=int, default=4, help='number of graph convoluton layers')
parser.add_argument('--num_gil_layer', type=int, default=3, help='number of graph interaction layers')
parser.add_argument('--num_mlp_layer', type=int, default=3, help='number of MLP layers')
parser.add_argument('--num_atten_layer', type=int, default=3, help='number of atten layers')
parser.add_argument('--num_atten_head', type=int, default=4, help='number of atten heads')
parser.add_argument('--num_channels', type=int, default=8, help='number of channels (default: 8)')
parser.add_argument('--graph_hidden_dim', type=int, default=64, help='graph hidden dim (default: 64)')
parser.add_argument('--if_salt_embd', type=str, default="True", help='if use salt embedding (default: False)')
parser.add_argument('--no_R', action='store_false', dest='if_R')
parser.add_argument('--no_t', action='store_false', dest='if_t')
parser.add_argument('--att_dropout', type=float, default=0, help='attention droupout rate')
parser.add_argument('--att_temp', type=float, default=2.0)


# Data
parser.add_argument('--dataset', type=str, default='CALiSol', help='dataset name (default: CALiSol)')
parser.add_argument('--npz_dir', type=str, default='./data/CoordData/coords-solvent-pubchem-radius.npz', help='PyG data directory')
parser.add_argument('--salt_npz_dir', type=str, default='./data/CoordData/coords-salts-radius.npz', help='PyG data directory')
parser.add_argument('--coords_data_dir', type=str, default='./data/CoordData/coords.npz', help='data directory of 3D coords')
parser.add_argument('--max_samples', type=int, default=100000, help='max samples (default: 1e8)')
parser.add_argument('--outf', type=str, default='./logs/battery_log', help='folder to output the json log file')
parser.add_argument('--ckpt_dir', type=str, default='/vepfs-mlp/project-battery/lianyi/geomix/ckpt/', help='checkpoint directory')
parser.add_argument('--ckpt_load_pth', type=str, default="NULL", help='checkpoint path to load')


# Training
parser.add_argument('--seed', type=int, default=42, help='random seed (default: 42)')
parser.add_argument('--epochs', type=int, default=5000, help='int type, number of epochs to train (default: 5000)')
parser.add_argument('--batch_size', type=int, default=64, help='int type, batch size for training (default: 64)')
parser.add_argument('--learning_rate', type=float, default=1e-5, help='learning rate (lr) of optimizer (default: 5e-4)')
parser.add_argument('--weight_decay', type=float, default=1e-12, help='weightdecay of optimizer (default: 1e-12)')
parser.add_argument('--optimizer', type=str, default='Adam', help='optimizer (default: Adam)')


# Log
parser.add_argument('--log_dir', type=str, default='./logs', help='directory to generate the json log file (default: ./logs)')
parser.add_argument('--test_interval', type=int, default=5, help='how many epochs to wait before logging test (default: 5)')
parser.add_argument('--wandb', type=str, default="True", help='if use wandb (default True)')
parser.add_argument('--offline', action='store_true', help='wandb online or offline, default online')

# Device
parser.add_argument('--device', type=str, default='cpu', help='device (default: cpu)')

args = parser.parse_args()


if not torch.cuda.is_available():
    args.device = 'cpu'

# print(args)
try:
    os.makedirs(args.outf)
except OSError:
    pass
try:
    os.makedirs(args.outf + "/seed=" + str(args.seed))
except OSError:
    pass

# wandb config
if args.wandb == 'True': 
    # mode = 'online' if args.offline else 'offline'
    mode = 'online'
else:
    mode = 'disabled'

wandb.init(
    name=args.exp_name, 
    project='GeoMix_Prediction', 
    config=args,
    reinit=True, 
    mode=mode
)

def main():
    # Fix seed for reproducibility
    fix_seed(seed=args.seed)
    
    log_time_suffix = str(time.strftime('%Y-%m-%d_%H-%M-%S',time.localtime(time.time())))

    # Load dataset
    if args.dataset == 'CALiSol':
        data_dir = './data/CALiSol23.csv'
        full_dataset = ConductivityDataset(dataset_path=data_dir, npz_path=args.npz_dir, salt_npz_path=args.salt_npz_dir, max_samples=args.max_samples, device=args.device)
        collate_fn = partial(custom_collate_CALiSol, device=args.device)
    elif args.dataset == 'DiffMixData':
        data_dir = './data/DiffMixData.csv'
        full_dataset = DiffMixData(dataset_path=data_dir, npz_path=args.npz_dir, salt_npz_path=args.salt_npz_dir, max_samples=args.max_samples, device=args.device)
        collate_fn = partial(custom_collate_DiffMix, device=args.device)
    else:
        print("Invalid dataset name")
        exit()

    max_samples = min(len(full_dataset), args.max_samples) # Ensure max_samples is respected

    # if args.dataset == 'CALiSol' or 'DiffMixData':
    # Train/Validation/Test split
    train_size = int(max_samples * 0.7)
    valid_size = int(max_samples * 0.2)
    test_size = max_samples - train_size - valid_size

    # Random split
    dataset_train, dataset_valid, dataset_test = torch.utils.data.random_split(
        full_dataset,
        [train_size, valid_size, test_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    # DataLoader
    loader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, drop_last=True, num_workers=0)
    loader_val = DataLoader(dataset_valid, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, drop_last=False, num_workers=0)
    loader_test = DataLoader(dataset_test, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, drop_last=False, num_workers=0)
    
    # print(args.model)

    # Initialize Model
    common_params = {
        'num_layer': args.num_conv_layer,
        'node_input_dim': 14,
        'edge_attr_dim': 1,
        'hidden_dim': args.graph_hidden_dim,
        'num_mlp_layer': args.num_mlp_layer,
        'device': args.device,
    }
    atten_params = {
        'num_atten_layer': args.num_atten_layer,
        'num_atten_head': args.num_atten_head
    }
    salt_embedding = {
        'if_salt_embed': args.if_salt_embd,
        'salt_embed_dim': 14
    }
    if args.model == 'EGNN_linear':
        model = EGNN_linear(**common_params, **salt_embedding)
    elif args.model == 'TFN_linear':
        model = TFN_linear(**common_params, **salt_embedding)
    elif args.model == 'EGNN_atten':
        model = EGNN_atten(**common_params, **atten_params)
    elif args.model == 'TFN_atten':
        model = TFN_atten(**common_params, **atten_params)
    elif args.model == 'MolSets_conv':
        model = MolSets(node_input_dim=14, hidden_dim=64, emb_dim=32, att_dim=16, output_dim=1, conv='GATConv', n_conv_layers=3, device=args.device)
    elif args.model == 'MolSets_SAGE':
        model = MolSets(node_input_dim=14, hidden_dim=64, emb_dim=16, att_dim=8, output_dim=1, conv='SAGEConv', n_conv_layers=3, device=args.device)
    elif args.model == 'GeoMix':
        model = GeoMix(**common_params, **atten_params, **salt_embedding, num_gil_layer=args.num_gil_layer, encoder=args.encoder)
    elif args.model == 'GeoMix_ctrf':
        model = GeoMix_ctrf(**common_params, **atten_params, **salt_embedding, num_gil_layer=args.num_gil_layer, encoder=args.encoder, 
                            att_dropout=args.att_dropout, att_temp=args.att_temp)
    elif args.model == 'MM_MoLFormer':
        model = MM_MoLFormer(mlp_hidden_dim=args.graph_hidden_dim, num_mlp_layer=args.num_mlp_layer, device=args.device)
    elif args.model == 'MLP':
        model = BaseLineMLP(input_dim=38+1+1+13, hidden_dim=args.graph_hidden_dim, num_mlp_layer=args.num_mlp_layer, device=args.device)
    else:
        raise Exception("Wrong model specified")
    
    if args.ckpt_load_pth != "NULL":
        ckpt = torch.load(args.ckpt_load_pth)
        model.load_state_dict(ckpt['model_state_dict'])
        model.to(args.device)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Model: %s, Trainable parameters: %d" % (args.model, trainable_params))

    if args.optimizer == 'AdamW':
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    results = {'epochs': [], 'loss': [], 'train loss': []}
    best_res = {}
    best_res['best_val_loss'] = 1e8
    best_res['best_val_r'] = 0
    best_res['best_test_loss'] = 1e8
    best_res['best_test_r'] = 0
    best_res['best_epoch'] = 0
    best_res['best_train_loss'] = 1e8
    best_res['best_train_r'] = 0
    best_res['best_val_rho'] = 0
    best_res['best_test_rho'] = 0
    best_res['best_val_MAE'] = 1e8
    best_res['best_test_MAE'] = 1e8


    for epoch in range(args.epochs):
        train_loss, train_r, _, _ = train(model, optimizer, epoch, loader_train, args)
        results['train loss'].append(train_loss)
        wandb.log({"epoch": epoch, "train_loss": train_loss, "train_r": train_r})

        if epoch % args.test_interval == 0:
            val_loss, val_r, val_rho, val_MAE = train(model, optimizer, epoch, loader_val, args, backprop=False)
            test_loss, test_r, test_rho, test_MAE = train(model, optimizer, epoch, loader_test, args, backprop=False)
            results['epochs'].append(epoch)
            results['loss'].append(test_loss)
            wandb.log({"epoch": epoch, "val_loss": val_loss, "val_r": val_r, "val_rho": val_rho, "val_MAE": val_MAE, "test_loss": test_loss, "test_r": test_r, "test_rho": test_rho, "test_MAE": test_MAE})
            
            if val_loss < best_res['best_val_loss']:
                best_res['best_val_loss'] = val_loss
                best_res['best_val_r'] = val_r
                best_res['best_val_rho'] = val_rho
                best_res['best_val_MAE'] = val_MAE
                best_res['best_test_loss'] = test_loss
                best_res['best_test_r'] = test_r
                best_res['best_test_rho'] = test_rho
                best_res['best_test_MAE'] = test_MAE
                best_res['best_train_loss'] = train_loss
                best_res['best_epoch'] = epoch
                ckpt = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_loss': val_loss,
                    'best_val_r': val_r
                }
                save_path = os.path.join(args.ckpt_dir, "seed=" + str(args.seed) + 
                                         f"{args.exp_name}_best_epoch{epoch}.pth")
                torch.save(ckpt, save_path)
            print("*** Best Val Loss: %.5f \t Best Val R: %.5f \t Best Val rho: %.5f \t Best Val MAE: %.5f \n Best Test Loss: %.5f \t Best Test R: %.5f \t Best Test rho: %.5f \t Best Test MAE: %.5f \t Best apoch %d"
                  % (best_res['best_val_loss'], best_res['best_val_r'], best_res['best_val_rho'], best_res['best_val_MAE'], best_res['best_test_loss'], best_res['best_test_r'], best_res['best_test_rho'], best_res['best_test_MAE'], best_res['best_epoch']))
        json_object = json.dumps([best_res, results], indent=4)
        # with open(args.outf + "/l=" + str(args.ell) + "_seed=" + str(args.seed) + "/" + args.exp_name + log_time_suffix + "_loss.json", "w") as outfile:
        with open(args.outf + "/seed=" + str(args.seed) + "/" + args.exp_name + log_time_suffix + "_loss.json", "w") as outfile:
            outfile.write(json_object)
    return best_res['best_train_loss'], best_res['best_val_loss'], best_res['best_test_loss']


def train(model, optimizer, epoch, loader, args, backprop=True):
    if backprop:
        model.train()
    else:
        model.eval()
        all_preds = []
        all_targets = []
    
    model = model.to(args.device)

    loss_fn = nn.MSELoss()
    mae_fn = nn.L1Loss()
    reg = 0.0

    time_list = []
    res = {'epoch': epoch, 'loss': 0.0, 'counter': 0, 'Sx': 0, 'Sy': 0, 'Sxx': 0, 'Syy': 0, 'Sxy': 0, 'reg': 0, 'MAE': 0.0}
    for batch_idx, batch in enumerate(loader):
        for key, value in batch.items():
            batch[key] = value.to(args.device)

        n2g, n2b, g2b = batch['n2g'], batch['n2b'], batch['g2b']
        model_inputs = {
            'batch': batch['graphs'],
            'salt_batch': batch['salt_graphs'],
            'n2g_indices': n2g,
            'n2b_indices': n2b,
            'g2b_indices': g2b,
            'T': batch['T'],
            'c': batch['c'],
            'salt_one_hot': batch['salt_one_hot']
        }

        optimizer.zero_grad()
        # start = time.perf_counter()
        if args.model in ['EGNN_linear', 'TFN_linear']:
            pred = model(**model_inputs)
        elif args.model in ['EGNN_atten', 'TFN_atten']:
            pred = model(**model_inputs)
        elif args.model in ["MolSets_conv", "MolSets_SAGE"]:
            pred = model(batch['graphs'], batch['salt_graphs'], batch['ratios'], batch['T'], batch['c'])
        elif args.model in ['GeoMix', 'GeoMix_ctrf']:
            pred, reg = model(**model_inputs)
        elif args.model == "MM_MoLFormer":
            pred = model(batch['graphs'], batch['salt_graphs'], batch['ratios'], batch['T'], batch['c'], batch['salt_one_hot'])
        elif args.model == 'MLP':
            pred = model(batch['graphs'], batch['ratios'], batch['T'], batch['c'], batch['salt_one_hot'])

        # end = time.perf_counter()
        # time_list.append(end - start)

        if backprop:  # Training
            log_pred = torch.log1p(pred)
            log_target = torch.log1p(batch['k'])
            loss = loss_fn(log_pred, log_target) + reg
            MAE = mae_fn(log_pred, log_target)
        else:  # Validation/Testing
            loss = loss_fn(pred, batch['k'])
            MAE = mae_fn(pred, batch['k'])
            all_preds.extend(pred.detach().cpu().view(-1).tolist())
            all_targets.extend(batch['k'].detach().cpu().view(-1).tolist())

        if loss.isnan():
            print(loss)
            print(pred)
            print(batch['k'])
            exit()
        if backprop:
            loss.backward()
            optimizer.step()

        res['loss'] += loss.item() * len(batch['k'])
        res['MAE'] += MAE.item() * len(batch['k'])
        res['reg'] += reg * len(batch['k'])
        # res['loss'] += loss.item() / my_var * args.batch_size

        # Calculate Statistics
        res['counter'] += len(batch['k'])
        res['Sx'] += torch.sum(pred).item()
        res['Sy'] += torch.sum(batch['k']).item()
        res['Sxx'] += torch.sum(pred ** 2).item()
        res['Syy'] += torch.sum(batch['k'] ** 2).item()
        res['Sxy'] += torch.sum(pred * batch['k']).item()

    if not backprop:
        prefix = "==> "
        # exit()
    else:
        prefix = ""

    # calculate avg_loss and r
    avg_loss = res['loss'] / res['counter']
    avg_reg = res['reg'] / res['counter']
    avg_MAE = res['MAE'] / res['counter']
    cov = res['Sxy'] - res['Sx'] * res['Sy'] / res['counter']
    var_x = res['Sxx'] - res['Sx'] ** 2 / res['counter']
    if var_x < 0:
        var_x = 1e-5
    var_y = res['Syy'] - res['Sy'] ** 2 / res['counter']
    r = cov / math.sqrt(var_x * var_y)

    # print(f"{args.model}: {100*sum(time_list)/len(time_list):.6f}")
    print('%s epoch %d avg loss: %.5f, avg reg: %.5f, r: %.5f'
          % (prefix, epoch, avg_loss, avg_reg, r))

    if not backprop:
        rho, pval = spearmanr(all_preds, all_targets)
        print(f"MAE: {avg_MAE}, Spearman ρ: {rho:.5f}, p-value: {pval:.2e}")
    else:
        rho = 0

    return avg_loss, r, rho, avg_MAE

if __name__ == "__main__":
    main()