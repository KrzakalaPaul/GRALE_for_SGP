import numpy as np
from torch.optim import AdamW


class EarlyStopper:
    def __init__(self, patience=5, tol=1e-4, rel_tol=0.05 ):
        self.patience = patience
        self.tol = tol
        self.rel_tol = rel_tol
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss - self.tol and validation_loss < self.min_validation_loss*(1-self.rel_tol):
            self.min_validation_loss = validation_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False
    
class ScheduledAdamW:
    def __init__(self, base_lr, num_step_warmup, num_step_total, decay_mode,
                 params, betas=(0.9, 0.999), eps=1e-9, weight_decay=0):
        '''
        base_lr: the base learning reate
        num_step_warmup: number of linear warmup step before reaching the base_lr
        num_step_total: number of total steps
        decay_mode: ['linear','sqrt','none'] mode for decaying the lr after the warmup phase
        '''
        assert decay_mode in ['linear','sqrt','cosine','none'], 'decay_mode must be in ["linear","sqrt","cosine","none"]'
        self.optimizer = AdamW(params, lr=0, betas=betas, eps=eps, weight_decay=weight_decay)
        self._step = 0
        self.num_step_warmup = num_step_warmup if num_step_warmup is not None else 0
        self.num_step_post_warmup = num_step_total - num_step_warmup
        self.base_lr = base_lr
        self.decay_mode = decay_mode
        self._rate = 0
        
    def step(self):
        "Update parameters and rate"
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        self.optimizer.step()
    
    def zero_grad(self):
        self.optimizer.zero_grad()
    
    def rate(self, step=None):
        if step is None:
            step = self._step
        if self.decay_mode == 'none':
            return self.base_lr
        if step < self.num_step_warmup:
            return self.base_lr * step / self.num_step_warmup
        if self.decay_mode == 'linear':
            progress = (step - self.num_step_warmup) / self.num_step_post_warmup
            return self.base_lr * (1 - progress)
        elif self.decay_mode == 'sqrt':
            progress = step / self.num_step_warmup
            return self.base_lr * (progress)  ** (-0.5)
        elif self.decay_mode == 'cosine':
            progress = (step - self.num_step_warmup) / self.num_step_post_warmup
            return self.base_lr * 0.5 * (1 + np.cos(np.pi * progress))
        else:
            return self.base_lr

class OptimizerList:
        def __init__(self, optimizers):
            self.optimizers = optimizers
            
        def step(self):
            "Update parameters and rate"
            for optimizer in self.optimizers:
                optimizer.step()
        
        def zero_grad(self):
            for optimizer in self.optimizers:
                optimizer.zero_grad()
        
        def rate(self, idx): 
            return self.optimizers[idx].rate()
        
