
from .dense import BatchedDenseData, dic_to_densedata

### ---------------------------- Precompute embedding with autoencoder  ---------------------------- ###

def get_graph_embedding(graph_dic_list, autoencoder, device):
    dense = [dic_to_densedata(graph_dic, n_node_labels = autoencoder.config['node_labels_dim'], n_edge_labels = autoencoder.config['edge_labels_dim']) for graph_dic in graph_dic_list]
    inputs = BatchedDenseData.from_list(dense)
    inputs = inputs.to(device)
    _, _, graph_embedding = autoencoder.encoder(inputs)
    graph_embedding = graph_embedding.cpu().detach().numpy()
    return graph_embedding
