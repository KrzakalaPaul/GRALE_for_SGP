# Graph Autoencoder Upstream

This is the code used for Graph prediction section of GRALE. Hopefully I will one day have the time to clean it up and integrate it to the main GRALE repo (https://github.com/KrzakalaPaul/GRALE).

## Project Layout

| Path | Description |
| --- | --- |
| `autoencoder/` | Graph autoencoder model; the older implementation of GRALE. |
| `model/img_backbone.py` | Model that maps an input image to a set of vectors (maybe not same size as graph embedding). |
| `model/main.py` | Full model combining `img_backbone`, a transformer adapter, and the graph autoencoder. |
| `build_coloring.py` | Prepares the coloring dataset with precomputed graph embeddings from the autoencoder and saves it to disk. |
| `script_train_coloring.sh` | Training script for the coloring dataset. Training and fine-tuning parameters mostly use the defaults from `train.py` and `finetune.py` respectively. |

## Training Approaches

### Surrogate Embedding Training

Implemented in `trainers/trainer_embedding.py`.

This approach minimizes the mean squared error between image embeddings and
precomputed graph encoder embeddings:

```text
MSE(img_backbone(image), encoder(graph))
```

The `encoder(graph)` values are precomputed when preparing the dataset with
`build_coloring.py`.

### End-to-End Fine-Tuning

Implemented in `trainers/trainer_end2end.py`.

This approach fine-tunes the model by minimizing the graph reconstruction loss:

```text
GraphLoss(pred=decoder(img_backbone(image)), 
          target=graph,
          matching=matcher(pred, target))
```

This is the same loss used by GRALE.