from torch.utils.data import DataLoader
from utils.coloring import COLORINGDataset
from utils.molecules import FINGERPRINTDataset
from trainers.trainer_end2end import Trainer
from model import FingerprintBackbone, ImgBackbone, build_model
from autoencoder import load_model as load_autoencoder
import argparse
import yaml
import torch

### ---------------------------- Hyperparameters ---------------------------- ###
def parse_args():
    parser = argparse.ArgumentParser(description='Training configuration')
    
    # General params
    parser.add_argument('--run_name', type=str, default='COLORING_base')
    parser.add_argument('--suffix', type=str, default='finetune')
    parser.add_argument('--logger', type=str, default='wandb')
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n_workers', type=int, default=8)
    parser.add_argument('--hard_permuter', type=lambda x: (str(x).lower() == 'true'), default=False)
    
    # Training params 
    parser.add_argument('--batchsize', type=int, default=128)
    parser.add_argument('--n_grad_steps', type=int, default=10000)
    parser.add_argument('--n_warmup_steps', type=int, default=8000)
    parser.add_argument('--decay_mode', type=str, default='cosine')
    parser.add_argument('--backbone_lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--max_grad_norm', type=float, default=0.1)
    parser.add_argument('--n_samples_eval', type=int, default=1000)
    parser.add_argument('--n_eval_interval', type=int, default=1000)
    
    return parser.parse_args()

config_new = parse_args()

### ---------------------------- Load config of the run to finetune ---------------------------- ###

run_name = config_new.run_name
config_path = f"runs/{run_name}/config.yaml"
with open(config_path, 'r') as file:
    config_old = yaml.safe_load(file)

### ---------------------------- Load Pretrained Autoencoder ---------------------------- ###

pretrained_path = config_old['autoencoder_path']
autoencoder = load_autoencoder(pretrained_path)

### ---------------------------- Build Model ---------------------------- ###
dataset_name = config_old['dataset']
model_dim = config_old['model_dim']
device = config_old['device']

if dataset_name in ['COLORING_10','COLORING_15']:
    backbone = ImgBackbone(model_dim=model_dim,input_shape=(3,64,64))
elif dataset_name in ['QM9','GDB13']:
    backbone = FingerprintBackbone(model_dim=model_dim,dropout=config_old['dropout_backbone'])
else:
    raise ValueError('Unknown dataset')

model = build_model(config_old, backbone, autoencoder)
model.to(device)

### ---------------------------- Load weights ---------------------------- ###
checkpoint_path = f"runs/{run_name}/model"
model.load_state_dict(torch.load(checkpoint_path))

### ---------------------------- Loading Data ---------------------------- ###

batchsize = config_new.batchsize
num_workers = config_new.n_workers

if dataset_name == 'COLORING_10':
    dataset_train = COLORINGDataset('data/coloring_10', split='train')
    dataset_test = COLORINGDataset('data/coloring_10', split='test')
elif dataset_name == 'COLORING_15':
    dataset_train = COLORINGDataset('data/coloring_15', split='train')
    dataset_test = COLORINGDataset('data/coloring_15', split='test')
elif dataset_name in ['QM9','GDB13']:
    dataset_train = FINGERPRINTDataset(dataset_name, split='train')
    dataset_test = FINGERPRINTDataset(dataset_name, split='test')
else:   
    raise ValueError('Unknown dataset')

dataloader_train = DataLoader(dataset_train, 
                            batch_size=batchsize, 
                            shuffle=True, 
                            collate_fn=dataset_train.collate_fn,
                            num_workers=num_workers,
                            pin_memory=True)
        
dataloader_test = DataLoader(dataset_test, 
                            batch_size=batchsize, 
                            shuffle=False, 
                            collate_fn=dataset_test.collate_fn,
                            num_workers=num_workers,
                            pin_memory=True)

### ---------------------------- Train ---------------------------- ###
config_new = vars(config_new)
config_new['run_name'] = run_name + '_' + config_new['suffix']
config_new['dataset'] = config_old['dataset']
trainer = Trainer(config_new, dataloader_train, dataloader_test)
trainer.train(model)
        
