from rdkit.Chem.rdMolDescriptors import GetHashedMorganFingerprint,GetMACCSKeysFingerprint
from rdkit.Chem import  MolFromSmiles, rdmolops
import numpy as np
from rdkit import RDLogger
from scipy.sparse import csgraph, csr_matrix
import lmdb
from functools import lru_cache
import os
import torch
import pickle
from utils.dense import DenseData, BatchedDenseData

class FINGERPRINTDataset():
    def __init__(self, dataset_name, split="train",n_tokens_max=64):
        self.db_path = f'data/{dataset_name}/{split}.lmdb'
        assert os.path.isfile(self.db_path), "{} not found".format(self.db_path)
        env = self.connect_db(self.db_path)
        self.dataset_size = int(env.begin().get("size".encode("ascii")).decode("ascii")) 
        node_labels = eval(env.begin().get("node_labels".encode("ascii")))
        self.n_node_labels = len(node_labels)
        edge_labels = eval(env.begin().get("edge_labels".encode("ascii")))
        self.n_edge_labels = len(edge_labels)
        self.n_tokens_max = n_tokens_max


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
        
        fp, graph_dic, graph_embedding = pickle.loads(datapoint_pickled)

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
            
        return fp, dense, graph_embedding
    
    def collate_fp(self, fp_list):
        # Add SOS token
        fp_list = [[2048] + fp for fp in fp_list]
        max_size = max([len(fp) for fp in fp_list])
        fp_tensor = torch.zeros((len(fp_list), max_size), dtype=torch.long)
        mask_tensor = torch.ones((len(fp_list), max_size), dtype=torch.bool)
        for i, fp in enumerate(fp_list):
            fp_tensor[i, :len(fp)] = torch.tensor(fp)
            mask_tensor[i, :len(fp)] = False
        fp_tensor = fp_tensor[:, :self.n_tokens_max]
        mask_tensor = mask_tensor[:, :self.n_tokens_max]
        inputs = {'tokens': fp_tensor, 'masks': mask_tensor}
        return inputs

    def collate_fn(self, batch):
        fp, graphs, graph_embedding = zip(*batch)
        fp = self.collate_fp(fp)
        graphs = BatchedDenseData.from_list(graphs)
        graph_embedding = torch.stack(graph_embedding)
        return fp, graphs, graph_embedding

### ---------------------------- Utils To build the dataset  ---------------------------- ###

def smiles2mol(smiles):
    '''
    Convert SMILES to RDKit molecule object
    '''
    return MolFromSmiles(smiles)

def mol2fp(mol):
    fp = GetHashedMorganFingerprint(mol, radius=2, nBits=2048)
    return list(fp.GetNonzeroElements())
    
def mol2graph(mol, smiles2graph_config):
    max_size = smiles2graph_config["max_size"]
    valid_atomic_nums = smiles2graph_config["valid_atomic_nums"]
    valid_bond_types = smiles2graph_config["valid_bond_types"]
    #logp = MolLogP(mol)
    if mol is None:
        return None
    node_labels = []
    for atom in mol.GetAtoms():
        label = safe_index(valid_atomic_nums, atom.GetAtomicNum())
        if label is None:
            return None
        node_labels.append(label)
    node_labels = np.array(node_labels, dtype=np.uint8)
    size = len(node_labels)
    
    if size > max_size:
        return None
    
    edges_i = []
    edges_j = []
    edge_labels = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bondtype = str(bond.GetBondType())
        
        edges_i.append(i)
        edges_j.append(j)
        edges_i.append(j)
        edges_j.append(i)

        label = safe_index(valid_bond_types, bondtype)+1 # 0 is reserved for "None"
        if label is None:
            return None
        edge_labels.append(label) 
        edge_labels.append(label) 

    adjacency_matrix = csr_matrix((np.ones(len(edges_i), dtype=np.uint8), (edges_i, edges_j)), shape=(size,size))
    edge_labels = csr_matrix((np.array(edge_labels, dtype=np.uint8), (edges_i, edges_j)), shape=(size,size))
    SP_matrix = csgraph.shortest_path(adjacency_matrix, directed=False, unweighted=True)
    if np.max(SP_matrix) == np.inf:
        return None
    SP_matrix = SP_matrix.astype(np.uint8)

    graph = {
        "node_labels": node_labels,
        "adjacency_matrix": adjacency_matrix,
        "edge_labels": edge_labels,
        "SP_matrix": SP_matrix
    }

    return graph

### ---------------------------- Fingerprints  ---------------------------- ###

def ECFP4(smiles):
    mol = MolFromSmiles(smiles)
    fp = GetHashedMorganFingerprint(mol, radius=2, nBits=2048)
    return list(fp.GetNonzeroElements())

def fp_to_text(fp):
    return ' '.join([str(k) for k in fp])

def text_to_fp(text):
    return [int(k) for k in text.split()]


### ---------------------------- Check Valid ---------------------------- ###

def safe_index(lst, item):
    '''
    If item in list: return idx of item
    Elif "ukn" in list: return idx of "ukn"
    Else: return None
    '''
    if item in lst:
        return lst.index(item)
    elif "ukn" in lst:
        return lst.index("ukn")
    else:
        return None

def check_smiles(smiles, smiles2graph_config):
    max_size = smiles2graph_config["max_size"]
    valid_atomic_nums = smiles2graph_config["valid_atomic_nums"]
    valid_bond_types = smiles2graph_config["valid_bond_types"]
    RDLogger.DisableLog('rdApp.*')
    mol = MolFromSmiles(smiles)
    if mol is None:
        return False
    size = 0
    for atom in mol.GetAtoms():
        label = safe_index(valid_atomic_nums, atom.GetAtomicNum())
        if label is None:
            return False
        size += 1
    if size > max_size:
        return False
    edges_i = []
    edges_j = []
    for bond in mol.GetBonds():
        bondtype = str(bond.GetBondType())
        label = safe_index(valid_bond_types, bondtype)
        if label is None:
            return False
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edges_i.append(i)
        edges_j.append(j)
        edges_i.append(j)
        edges_j.append(i)
    adjacency_matrix = csr_matrix((np.ones(len(edges_i), dtype=np.uint8), (edges_i, edges_j)), shape=(size,size))
    SP_matrix = csgraph.shortest_path(adjacency_matrix, directed=False, unweighted=True)
    if np.max(SP_matrix) == np.inf:
        return False
    return True