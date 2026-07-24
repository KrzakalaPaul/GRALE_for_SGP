from torch.utils.data import DataLoader
from utils.coloring import COLORINGDataset
from utils.molecules import FINGERPRINTDataset
from trainers.trainer_embedding import Trainer
from autoencoder import load_model as load_autoencoder
from model import FingerprintBackbone, ImgBackbone, build_model
import argparse

### ---------------------------- Hyperparameters ---------------------------- ###
def parse_args():
    parser = argparse.ArgumentParser(description='Training configuration')
    
    # General params
    parser.add_argument('--run_name', type=str, default='default_name')
    parser.add_argument('--dataset', type=str, default='COLORING_10')
    parser.add_argument('--logger', type=str, default='wandb')
    parser.add_argument('--log_every', type=int, default=10)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--n_workers', type=int, default=8)
    parser.add_argument('--autoencoder_path',default='pretrained_weights/GRALE_coloring',type=str)
    parser.add_argument('--embedding_loss',default='MSELoss',type=str)
    
    # Dimensions nodes
    parser.add_argument('--model_dim', type=int, default=256)
    parser.add_argument('--model_hidden_dim', type=int, default=512)
    
    # Attention parameters
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--n_layers_encoder', type=int, default=3)
    parser.add_argument('--n_layers_decoder', type=int, default=3)
    parser.add_argument('--dropout_backbone', type=float, default=0.0)
    parser.add_argument('--dropout_attn', type=float, default=0.0)
    parser.add_argument('--dropout_skip', type=float, default=0.0)
    parser.add_argument('--dropout_mlp', type=float, default=0.0)
    
    # Training params 
    parser.add_argument('--batchsize', type=int, default=128)
    parser.add_argument('--n_grad_steps', type=int, default=300000)
    parser.add_argument('--n_warmup_steps', type=int, default=8000)
    parser.add_argument('--decay_mode', type=str, default='none')
    parser.add_argument('--backbone_lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--max_grad_norm', type=float, default=0.1)
    parser.add_argument('--n_samples_eval', type=int, default=5000)
    parser.add_argument('--n_eval_interval', type=int, default=10000)
    
    return parser.parse_args()

args = parse_args()
config = vars(args)
dataset_name = config['dataset']

### ---------------------------- Load Pretrained Autoencoder ---------------------------- ###


pretrained_path = args.autoencoder_path
autoencoder = load_autoencoder(pretrained_path)


### ---------------------------- Build Model ---------------------------- ###

model_dim = args.model_dim
device = args.device

if dataset_name in ['COLORING_10','COLORING_15']:
    backbone = ImgBackbone(model_dim=model_dim,input_shape=(3,64,64))
elif dataset_name in ['QM9','GDB13']:
    backbone = FingerprintBackbone(model_dim=model_dim,dropout=args.dropout_backbone)
else:
    raise ValueError('Unknown dataset')

model = build_model(config, backbone, autoencoder)
model.to(device)

### ---------------------------- Loading Data ---------------------------- ###

batchsize = config['batchsize']
num_workers = config['n_workers']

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
run_name = config['run_name']
trainer = Trainer(config, dataloader_train, dataloader_test)
trainer.train(model)
        
