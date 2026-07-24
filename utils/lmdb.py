import os
import lmdb
import pickle

### ---------------------------- LMDB utils ---------------------------- ###

def open_db(path, split, mapsize=1099511627776, delete=True):
    file = os.path.join(path, f"{split}.lmdb")
    if not os.path.exists(path):
        os.makedirs(path)
    if os.path.exists(file) and delete:
        os.remove(file)
    env = lmdb.open(
                    file,
                    subdir=False,
                    readonly=False,
                    lock=False,
                    readahead=False,
                    meminit=False,
                    map_size=mapsize
                    )
    return env

def write_to_db(txn, idx, graph):
    data = pickle.dumps(graph)
    key = str(idx).encode("ascii")
    txn.put(key, data)

def add_meta_data(env, node_labels, edge_labels, size):
    with env.begin(write=True) as txn:
        txn.put("node_labels".encode("ascii"), str(node_labels).encode("ascii"))
        txn.put("edge_labels".encode("ascii"), str(edge_labels).encode("ascii"))
        txn.put("size".encode("ascii"), str(size).encode("ascii"))
        