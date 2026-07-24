import argparse
from utils.coloring import ColoringSampler, get_formated_sample
from autoencoder import load_model
import os
from utils.lmdb import open_db, write_to_db, add_meta_data
from tqdm import tqdm
from utils.build_dataset import get_graph_embedding

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()

    parser.add_argument('--name',default='coloring_dev',type=str)
    parser.add_argument('--Mmin',default=5,type=int)
    parser.add_argument('--Mmax',default=15,type=int)
    parser.add_argument('--Pixels',default=64,type=int)
    parser.add_argument('--node_weight_treshold',default=3,type=int)
    parser.add_argument('--edge_weight_treshold',default=3,type=int)
    parser.add_argument('--train_size',default=10000,type=int)
    parser.add_argument('--test_size',default=1000,type=int)
    parser.add_argument('--valid_size',default=1000,type=int)
    parser.add_argument('--batchsize',default=128,type=int)
    parser.add_argument('--autoencoder_path',default='pretrained_weights/COLORING_no_pos',type=str)

    parser = parser.parse_args()

    n_train = parser.train_size
    n_test = parser.test_size
    n_valid = parser.valid_size
    name =  parser.name
    batchsize = parser.batchsize

    # Get Sampler
    sampler = ColoringSampler(Mmin=parser.Mmin,
                             Mmax=parser.Mmax,
                             shape=(parser.Pixels,parser.Pixels),
                             node_weight_treshold=parser.node_weight_treshold,
                             edge_weight_treshold=parser.edge_weight_treshold,
                             )

    # Get Pretrained Autoencoder
    autoencoder_path = parser.autoencoder_path
    device = 'cuda'

    autoencoder = load_model(path = autoencoder_path)
    config = autoencoder.config
    autoencoder = autoencoder.to(device)
    autoencoder.eval()

    # Build Database
    os.makedirs('data', exist_ok=True)
    path = os.path.join('data', name)
    os.makedirs(path, exist_ok=True)

    for split, n_samples in zip(["train", "test", "valid"], [n_train, n_test, n_valid]):
        # Create database
        env = open_db(path, split)
        with env.begin(write=True) as txn:
            for idx in tqdm(range(0,n_samples,batchsize), desc=f"Generating {split} data"):
                img_list = []
                graph_list = []
                for i in range(batchsize):
                    img, graph_dic = get_formated_sample(sampler)
                    img_list.append(img)
                    graph_list.append(graph_dic)
                graph_embedding_list = get_graph_embedding(graph_list, autoencoder, device=device)
                i = 0
                for img, graph_dic, graph_embedding in zip(img_list, graph_list, graph_embedding_list):
                    data = (img, graph_dic, graph_embedding)
                    write_to_db(txn, idx+i, data)
                    i+=1
        node_labels = ['Blue', 'Red', 'Green', 'Yellow']
        edge_labels = ['Edge', 'NoEdge']
        add_meta_data(env, node_labels = node_labels, edge_labels = edge_labels, size = n_samples)   