import os
import yaml
import torch
from torch.utils.data import DataLoader
from time import perf_counter
from numpy import inf
from utils.optim import ScheduledAdamW, OptimizerList
from model import Model
import json
try:
    import wandb, mlflow
except ImportError:
    pass
from utils.dense import BatchedDenseData

def get_alpha(config):
    return {'h': config['alpha_h'],'node_labels': config['alpha_node_labels'], 'adjacency': config['alpha_adjacency']}
    
class Trainer():
    
    def __init__(self, config: dict, dataloader_train: DataLoader, dataloader_test: DataLoader):
        self.config = config    
        self.dataloader_train = dataloader_train
        self.dataloader_test = dataloader_test
        self.device = self.config['device']
        self.max_grad_norm = self.config['max_grad_norm']
        self.backbone_lr = self.config['backbone_lr']
        self.n_warmup_steps = self.config['n_warmup_steps']
        self.n_grad_steps = self.config['n_grad_steps']
        self.decay_mode = self.config['decay_mode']
        self.weight_decay = self.config['weight_decay']
        self.logger = self.config['logger']
        self.dataset_name = self.config['dataset']
        self.run_name = self.config['run_name']
        self.n_eval_interval = self.config['n_eval_interval']
        self.log_every = self.config['log_every']
        self.n_samples_eval = self.config['n_samples_eval']
        self.hard_permuter = self.config['hard_permuter']
        
    def start_run(self):
        # Create Folder
        self.start_time = perf_counter()
        path = os.path.join('runs',self.run_name) 
        os.makedirs(path, exist_ok=True)
        with open(path+'/config.yaml', 'w') as f:
            yaml.dump(self.config, f)
        # Init Logger
        tags = []
        if self.logger == 'wandb':
            wandb.init(project="GraphAutoEncoder (Neurips)",
                        tags=[self.dataset_name, 'upstream']+tags,
                        config=self.config)
            wandb.run.name = self.run_name
        elif self.logger == 'mlflow':
            mlflow.start_run(run_name=self.run_name)
            mlflow.log_params(self.config)
        return path
            
    def finish_run(self):
        if self.logger == 'wandb':
            wandb.finish()
        elif self.logger == 'mlflow':
            mlflow.end_run()
    
    def log(self, log):
        elapsed_time = perf_counter()-self.start_time
        time_per_grad_step = elapsed_time/(log['grad_step']+1)
        log['time_per_grad_step'] = time_per_grad_step
        if self.logger == 'wandb':
            wandb.log(log)
        elif self.logger == 'mlflow':
            log = {key.replace('(', '').replace(')', ''): value for key, value in log.items()}
            mlflow.log_metrics(log, step=log['grad_step'])
        else:
            print(log)
            print('')
                
    def build_optimizer(self, model: Model):
        optimizer = ScheduledAdamW(
            base_lr=self.backbone_lr,
            num_step_warmup=self.n_warmup_steps,
            num_step_total=self.n_grad_steps,
            decay_mode=self.decay_mode,
            params=list(model.backbone.parameters()) + list(model.transformer.parameters()) + list(model.autoencoder.parameters()),
            weight_decay=self.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-9
        )
        return optimizer
    
    def checkpoint(self, model: Model, path: str, log: dict = None):
        # Save model
        model.save(path=path+'/model')
        # Save log
        if log is not None:
            with open(os.path.join(path, 'log.json'), 'w') as f:
                json.dump(log, f)
    
    def train_step(self, model: Model, inputs: torch.Tensor, targets: BatchedDenseData, graph_embedding: torch.Tensor, optimizer: OptimizerList):
        # To device
        if isinstance(inputs, dict):
            for key in inputs:
                inputs[key] = inputs[key].to(self.device,non_blocking=True)
        else:
            inputs = inputs.to(self.device,non_blocking=True)
        targets = targets.to(self.device,non_blocking=True)
        # Forward
        loss, log = model.graph_level_loss(inputs, targets, hard_permuter = self.hard_permuter)
        # Backward
        for param in model.parameters():  # Faster than model.zero_grad() according to pytorch documentation
            param.grad = None
        loss.backward()
        if self.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
        optimizer.step()
        # Format log
        for key in log:
            if key[-7:] == '(batch)':
                log[key] = log[key]/len(graph_embedding)
            else:
                log[key] = log[key]
        log['lr'] = optimizer.rate()
        return log
            
    def train(self, model: Model):
        
        # Load Config
        device = self.device
        n_grad_steps = self.n_grad_steps
        
        # Init Run
        path = self.start_run()
                
        # Prepare model and optimizer
        model.to(device)
        model.train(freeze_autoencoder=False)
        optimizer = self.build_optimizer(model)
        
        # Training loop
        grad_step = 0
        while grad_step < n_grad_steps:
            for inputs, targets, graph_embedding in self.dataloader_train: 
                # Train step
                log_loss = self.train_step(model, inputs, targets, graph_embedding, optimizer)
                # Logging
                if grad_step % self.n_eval_interval == 0 or grad_step == n_grad_steps-1:
                    log_test = self.eval(model, test_set=True)
                    log_train = self.eval(model, test_set=False)
                    log = log_loss | log_test | log_train
                    log['grad_step'] = grad_step
                    self.log(log)
                    self.checkpoint(model, path, log = log)
                elif grad_step % self.log_every == 0:
                    log_loss['grad_step'] = grad_step
                    self.log(log_loss)
                grad_step+=1
                if grad_step>n_grad_steps:
                    break    
        self.finish_run()
    
    def eval(self, model: Model, test_set: bool):
        model.eval()
        with torch.no_grad():
            dataloader = self.dataloader_test if test_set else self.dataloader_train
            log = {}
            size = 0
            for inputs, targets, graph_embedding in dataloader: 
                # To device
                if isinstance(inputs, dict):
                    for key in inputs:
                        inputs[key] = inputs[key].to(self.device,non_blocking=True)
                else:
                    inputs = inputs.to(self.device,non_blocking=True)
                targets = targets.to(self.device,non_blocking=True)
                graph_embedding = graph_embedding.to(self.device,non_blocking=True)
                # Forward
                log_batch = model.graph_level_metric(inputs, targets, graph_embedding)
                # Sum loss on the current batch to the total
                for key in log_batch:
                    key_ = key[:-8] 
                    if key_ in log:
                        log[key_] += log_batch[key]
                    else:
                        log[key_] = log_batch[key]
                size += len(graph_embedding)
                if size>self.n_samples_eval:
                    break
        # Average over the dataset
        for key in log:
            log[key] /= size
        # Add Suffix
        suffix = '(test set)' if test_set else '(train set)'
        log_final = {}
        for key in log:
            log_final[key + suffix] = log[key]
        model.train(freeze_autoencoder=False)
        return log_final
        