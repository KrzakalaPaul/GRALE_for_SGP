import torch
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx


def softmax_to_one_hot(logits):
    classes = torch.argmax(logits,dim=-1,keepdim=True)
    one_hot = torch.zeros_like(logits).scatter_(-1, classes, 1)
    return one_hot 

def plot_graph(node_labels,A,ax=None,pos='kamada',frame=False,edge_weight=False, node_size=200, colors=None):
    
    if isinstance(node_labels, torch.Tensor):
        node_labels = node_labels.detach().cpu().numpy()
    if isinstance(A, torch.Tensor):
        A = A.detach().cpu().numpy()
    
    if colors is None:
        colors = np.array([[1/4,1/4,3/4],
                            [1/4,3/4,1/4],
                            [3/4,1/4,1/4],
                            [1,4/5,2/5]])
    
    if not(edge_weight):
        A = (A > 0.5).astype(np.float32)
    
    if ax is None:
        ax = plt.gca()
        
    graph_nx = nx.from_numpy_array(A)
    
    if pos == 'kamada':
        pos = nx.kamada_kawai_layout(graph_nx)
    elif pos == 'spring':
        pos = nx.spring_layout(graph_nx)

    color_map = [colors[l.argmax()] for l in node_labels]
    
    nx.draw_networkx_nodes(graph_nx,node_color="k",ax=ax, pos=pos)
    nx.draw_networkx_nodes(graph_nx, pos, node_size=node_size, node_color=color_map,ax=ax,alpha=1)
    [nx.draw_networkx_edges(graph_nx,pos=pos,edgelist=[(u,v)],alpha=A[u,v],width=2,ax=ax) for u,v in graph_nx.edges] #loop through edges and draw the
        
    ax.axis('equal')
    if frame:
        pass
    else:
        ax.axis('off')
        
    return pos
        
def plot_img(img,ax=None,frame=False):
    if ax is None:
        ax = plt.gca()
    img = img.astype(np.float32)/255
    ax.imshow(np.transpose(img,(1,0,2)),vmin=0,vmax=1,origin='lower')
    if frame:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.set_axis_off()
        
        
