from .dense import DenseData, BatchedDenseData
import os
import numpy as np 
import torch
import networkx as nx
import lmdb
import pickle
from scipy.sparse import csgraph, csr_matrix
import os as os 
from functools import lru_cache
from torchvision.transforms import RandomHorizontalFlip
from random import choice
from torchvision.transforms.functional import rotate
from scipy.ndimage import gaussian_filter
from torch_geometric.utils.convert import from_networkx,to_networkx
from math import sqrt
from copy import deepcopy

class COLORINGDataset():
    def __init__(self, db_path, split="train", augment_data=True):
        self.db_path = os.path.join(db_path, split+".lmdb")
        assert os.path.isfile(self.db_path), "{} not found".format(self.db_path)
        env = self.connect_db(self.db_path)
        self.dataset_size = int(env.begin().get("size".encode("ascii")).decode("ascii")) 
        node_labels = eval(env.begin().get("node_labels".encode("ascii")))
        self.n_node_labels = len(node_labels)
        edge_labels = eval(env.begin().get("edge_labels".encode("ascii")))
        self.n_edge_labels = len(edge_labels)
        self.augment_data = augment_data
        self.RandomFlip = RandomHorizontalFlip(p=0.5)
        
    def transform(self,img):
        img = self.RandomFlip(img)
        img = rotate(img,angle = choice([0,90,180,270]))
        return img

    def connect_db(self, lmdb_path, save_to_self=False):
        env = lmdb.open(
            lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=256,
        )
        if not save_to_self:
            return env
        else:
            self.env = env

    def __len__(self):
        return self.dataset_size
    
    @lru_cache()
    def __getitem__(self, idx):
        if not hasattr(self, "env"):
            self.connect_db(self.db_path, save_to_self=True)
        datapoint_pickled = self.env.begin().get(f"{idx}".encode("ascii"))
        
        img, graph_dic, graph_embedding = pickle.loads(datapoint_pickled)
        img = torch.permute(torch.tensor(img, dtype=torch.float32),(2,0,1))/255
        if self.augment_data:
            img = self.transform(img)

        node_labels = graph_dic["node_labels"]              # matrix of shape n_nodes (ints)
        adjacency_matrix = graph_dic["adjacency_matrix"]    # sparse matrix of shape n_nodes x n_nodes (binary)
        edge_labels = graph_dic["edge_labels"]              # sparse matrix of shape n_nodes x n_nodes (ints)
        SP_matrix = graph_dic["SP_matrix"]                  # matrix of shape n_nodes x n_nodes (ints)
        
        node_labels = torch.nn.functional.one_hot(torch.tensor(node_labels, dtype=torch.long), num_classes=self.n_node_labels).to(torch.float)
        adjacency_matrix = torch.tensor(adjacency_matrix.todense(), dtype=torch.float)
        edge_labels = torch.nn.functional.one_hot(torch.tensor(edge_labels.todense(), dtype=torch.long), num_classes=self.n_edge_labels).to(torch.float)
        SP_matrix = torch.tensor(SP_matrix, dtype=torch.float)
        
        graph_embedding = torch.tensor(graph_embedding, dtype=torch.float)
        
        dense = DenseData(size=len(node_labels), nodes={'labels': node_labels}, edges={'adjacency': adjacency_matrix, 'labels': edge_labels, 'SP': SP_matrix})
            
        return img, dense, graph_embedding
    
    def collate_fn(self, batch):
        images, graphs, graph_embedding = zip(*batch)
        images = torch.stack(images)
        graphs = BatchedDenseData.from_list(graphs)
        graph_embedding = torch.stack(graph_embedding)
        return images, graphs, graph_embedding

    
def format_coloring_sample(img, graph):

    node_labels = [data['color'] for _, data in graph.nodes(data=True)]
    node_labels = np.array(node_labels, dtype=np.uint8)
    adjacency_matrix = nx.to_numpy_array(graph, dtype=np.uint8)
    adjacency_matrix = csr_matrix(adjacency_matrix)
    edge_labels = adjacency_matrix
    SP_matrix = csgraph.shortest_path(adjacency_matrix, directed=False, unweighted=True)
    if np.max(SP_matrix) == np.inf:
        return None
                    
    img = img*255
    img = img.astype(np.uint8)
        
    data = {
            "node_labels": node_labels,
            "adjacency_matrix": adjacency_matrix,
            "edge_labels": edge_labels,
            "SP_matrix": SP_matrix
            }
    
    return img, data

def get_formated_sample(sampler):
    valid_format = False
    while not(valid_format):
        img, graph_nx = sampler.get_sample(torch_geometric=False)
        out = format_coloring_sample(img, graph_nx)
        if out is not None:
            valid_format = True
    return out

class ColoringSampler():

    def __init__(self,Mmin=2,
                      Mmax=10,
                      shape=(32,32),
                      sigma_filter=0.4,
                      sigma_noise=0.02,
                      node_weight_treshold=None,
                      edge_weight_treshold=None):
        self.Mmin = Mmin
        self.Mmax = Mmax
        self.colors =  np.array([[1/4,1/4,3/4],
                                 [1/4,3/4,1/4],
                                 [3/4,1/4,1/4],
                                 [1,4/5,2/5]])
        self.shape = shape
        self.sigma_filter = sigma_filter
        self.sigma_noise = sigma_noise
        self.node_weight_treshold = node_weight_treshold
        self.edge_weight_treshold = edge_weight_treshold
        
    def get_sample(self, torch_geometric = False):

        M = np.random.randint(self.Mmin,self.Mmax+1)
        K = len(self.colors)
        pixels_total = self.shape[0]*self.shape[1]
        edge_normalization = sqrt(self.shape[0]**2+self.shape[1]**2)
        centroids = np.random.uniform(0,1,(2,M))
        X = np.linspace(0,1,self.shape[0])
        Y = np.linspace(0,1,self.shape[1])
        dists = np.abs(X[:,None,None] - centroids[None,0,:]) + np.abs(Y[None,:,None] - centroids[1,None,:])
        closest = np.argmin(dists,axis=2)

        unique, counts = np.unique(closest, return_counts=True)

        if len(unique) != M:
            print('Discarding because empty node')
            return self.get_sample(torch_geometric = torch_geometric)

        graph = nx.Graph()
        graph.add_nodes_from([(m,{'centroid':centroids[:,m], 'h':counts[m]/pixels_total}) for m in range(M)])

        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                if j+1<self.shape[1]:
                    u = closest[i,j+1]
                    v = closest[i,j]
                    if u!=v:
                        if graph.has_edge(u,v):
                            graph[u][v]['edge_weight']+=1/edge_normalization
                        else:
                            graph.add_edge(u, v, edge_weight = 1/edge_normalization)
                        
                if i+1<self.shape[0]:
                    u = closest[i+1,j]
                    v = closest[i,j]
                    if u!=v:
                        if graph.has_edge(u,v):
                            graph[u][v]['edge_weight']+=1/edge_normalization
                        else:
                            graph.add_edge(u, v, edge_weight = 1/edge_normalization)

        if self.edge_weight_treshold == None:
            # if using a edge weight, we ensure it is in [0,1]
            for (u,v) in graph.edges:
                if graph[u][v]['edge_weight'] > 1:
                    print('Discarding because edge too big')
                    return self.get_sample(torch_geometric = torch_geometric)
                
        # Coloring the graph
        valid_coloring = False
        while not(valid_coloring):
            
            coloring = {}
            valid_coloring = True

            for m in range(M):

                valid_colors = set([k for k in range(K)])
                for n in graph.neighbors(m):
                    if n in coloring:
                        valid_colors.discard(coloring[n])
                
                if len(valid_colors) == 0:
                    valid_coloring = False
                    break
                else:
                    coloring[m] = choice(list(valid_colors))

        nx.set_node_attributes(graph, coloring, 'color')
        
        # Apply tresholds if any
        if self.edge_weight_treshold != None:
            for (u,v) in graph.edges:
                if graph[u][v]['edge_weight']*edge_normalization < self.edge_weight_treshold:
                    graph.remove_edge(u, v)
                else:
                    graph[u][v]['edge_weight'] = 1
                    
        if self.node_weight_treshold != None:             
            nodes_to_remove = []
            for u in graph.nodes:
                if graph.nodes[u]['h']*pixels_total < self.node_weight_treshold:
                    nodes_to_remove.append(u)
                else:
                    graph.nodes[u]['h'] = 1
            for u in nodes_to_remove:
                graph.remove_node(u)


        node_colors = np.vstack([self.colors[coloring[m]] for m in range(M)])
        img = np.take(node_colors,closest,axis=0)
        img = gaussian_filter(img,self.sigma_filter, mode = 'nearest')
        img += np.random.normal(0,self.sigma_noise,size=img.shape)
        img = np.clip(img,0,1)

        if torch_geometric:
            return img,self.to_torch_geometric(graph)
        return img,graph
    
    def to_torch_geometric(self,graph):
        
        graph = deepcopy(graph)
        centroids = nx.get_node_attributes(graph, "centroid")
        for m in graph.nodes:
            centroids[m] = torch.from_numpy(centroids[m])
        nx.set_node_attributes(graph,centroids,"centroid")
        graph = from_networkx(graph)
        K = len(self.colors)
        graph.F = torch.eye(K)[graph.color]
        return graph
    
    def from_torch_geometric(self,graph):
        graph = deepcopy(graph)

        return to_networkx(graph,node_attrs=['centroid','h','color'],edge_attrs=['edge_weight'],to_undirected=True)

