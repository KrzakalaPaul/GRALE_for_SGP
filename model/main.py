import torch
from autoencoder.loss.objective import GraphAutoencoderObjective, GraphAutoencoderMetric
from autoencoder.loss.matching import batched_hungarian_projection, permutations_list_to_matrices
from autoencoder.attention.modules import TransformerDecoder, TransformerEncoder, TransformerEncoderDecoder

def build_model(config, backbone, autoencoder):
    autoencoder_config = autoencoder.config
    
    transformer_encoder = TransformerEncoder(n_layers=config['n_layers_encoder'],
                                             node_dim=config['model_dim'],
                                             node_hidden_dim=config['model_hidden_dim'],
                                             n_heads=config['n_heads'])

    transformer_decoder = TransformerDecoder(n_layers=config['n_layers_decoder'],
                                             src_dim=config['model_dim'],
                                             trgt_dim=autoencoder_config['graph_embedding_dim'],
                                             trgt_hidden_dim=config['model_hidden_dim'],
                                             trgt_size=autoencoder_config['graph_embedding_size'],
                                             n_heads=config['n_heads'])
    
    transformer = TransformerEncoderDecoder(encoder=transformer_encoder,decoder=transformer_decoder)
    model = Model(backbone=backbone,transformer=transformer,autoencoder=autoencoder,config=config)
    return model

def get_alpha(config):
    return {'h': config['alpha_h'], 'node_features': config['alpha_node_features'],'node_labels': config['alpha_node_labels'], 'edge_features': config['alpha_edge_features'], 'edge_labels': config['alpha_edge_labels'], 'adjacency': config['alpha_adjacency'], 'marginals': config['alpha_marginals']}

class Model(torch.nn.Module):
    def __init__(self,backbone,transformer,autoencoder,config):
        super(Model,self).__init__()
        self.backbone = backbone
        self.transformer = transformer
        self.autoencoder = autoencoder
        alpha = get_alpha(autoencoder.config)
        self.n_nodes_max = self.autoencoder.n_nodes_max
        self.graph_level_objective = GraphAutoencoderObjective(alpha,mask_self_loops=False)
        self.graph_level_metric_fct = GraphAutoencoderMetric(mask_self_loops=False)
        embedding_loss = config['embedding_loss']
        if embedding_loss == 'SmoothL1Loss':
            self.embedding_level_loss_fct = torch.nn.SmoothL1Loss(reduction='none')
        elif embedding_loss == 'L1Loss':
            self.embedding_level_loss_fct = torch.nn.L1Loss(reduction='none')
        elif embedding_loss == 'MSELoss':
            self.embedding_level_loss_fct = torch.nn.MSELoss(reduction='none')
    
    def train(self, freeze_autoencoder=False):
        if freeze_autoencoder:
            self.autoencoder.eval()
            for param in self.autoencoder.parameters():
                param.requires_grad = False
        else:
            self.autoencoder.train()
            for param in self.autoencoder.parameters():
                param.requires_grad = True
        self.backbone.train()
        self.transformer.train()
        
    def eval(self):
        self.autoencoder.eval()
        self.backbone.eval()
        self.transformer.eval()

    def forward_graph_embedding(self,inputs):
        X_src,mask_src,pos_embed = self.backbone(inputs)
        graph_embedding = self.transformer(X_src=X_src,mask_src=mask_src,pos_src=pos_embed)
        return graph_embedding
    
    def forward(self,inputs,align_to=None,logits=True,override_graph_embedding=None):
        graph_embedding = self.forward_graph_embedding(inputs)
        if override_graph_embedding is not None:
            graph_embedding = override_graph_embedding
        node_embeddings_outputs, outputs = self.autoencoder.decoder(graph_embedding)
        if align_to is not None:
            node_embeddings_inputs, node_masks_inputs, _ = self.autoencoder.encoder(align_to)
            permutation_list, _ = self.autoencoder.permuter(node_embeddings_inputs, node_masks_inputs, node_embeddings_outputs, hard = True)
            outputs.align_(permutation_list)
        if not logits:
            outputs = self.autoencoder.format_logits(outputs)
        return outputs
    
    def graph_level_metric(self,inputs,targets,graph_embedding_target):
        targets.pad_(self.n_nodes_max)
        outputs_aligned = self.forward(inputs, align_to = targets, logits=False)
        log = self.graph_level_metric_fct(outputs_aligned, targets, permutation_matrices=None)
        _, log_loss = self.embedding_level_loss(inputs,graph_embedding_target)
        log = log | log_loss
        return log
    
    def embedding_level_loss(self, inputs, graph_embedding_target):
        graph_embedding_preds = self.forward_graph_embedding(inputs)
        loss = self.embedding_level_loss_fct(graph_embedding_preds, graph_embedding_target)
        loss = loss.mean(dim = (1,2))
        loss_mean = loss.mean()
        loss_sum = loss.sum()
        log = {'loss (batch)': loss_sum.item()}
        return loss_mean, log
    
    def graph_level_loss(self, inputs, targets, hard_permuter=True):
        targets.pad_(self.n_nodes_max)
        graph_embedding = self.forward_graph_embedding(inputs)
        node_embeddings_outputs, outputs = self.autoencoder.decoder(graph_embedding)
        node_embeddings_inputs, node_masks_inputs, _ = self.autoencoder.encoder(targets)
        permutation_matrices, log_permuter = self.autoencoder.permuter(node_embeddings_inputs, node_masks_inputs, node_embeddings_outputs, hard = False)
        if hard_permuter:
            permutation_list, _ = batched_hungarian_projection(permutation_matrices, metric = 'F')    
            permutation_matrices_hard = permutations_list_to_matrices(permutation_list)
            permutation_matrices = (permutation_matrices_hard - permutation_matrices).detach() + permutation_matrices
        loss, log_loss = self.graph_level_objective(outputs, targets, permutation_matrices) 
        loss = loss.mean()
        log = log_loss | log_permuter
        return loss, log
    
    def save(self, path):
        torch.save(self.state_dict(), path)
        
