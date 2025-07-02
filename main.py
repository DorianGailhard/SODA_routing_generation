import pickle
import random
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import torch as th
import torch.multiprocessing as mp
from omegaconf import DictConfig

import graph_generation as gg


def get_expansion_items(cfg: DictConfig):
    # Spectral Features
    spectrum_extractor = (
        gg.spectral.SpectrumExtractor(
            num_features=cfg.spectral.num_features,
            normalized=cfg.spectral.normalized_laplacian,
        )
        if cfg.spectral.num_features > 0
        else None
    )

    # Model
    if cfg.spectral.num_features > 0:
        sign_net = gg.model.SignNet(
            num_eigenvectors=cfg.spectral.num_features,
            hidden_features=cfg.sign_net.hidden_features,
            out_features=cfg.model.emb_features,
            num_layers=cfg.sign_net.num_layers,
        )
    else:
        sign_net = None

    if cfg.model.name == "ppgn":
        model = gg.model.SparsePPGN(
            init_in_features=2,
            target_in_features=2,
            switch_in_features=2,
            switch_out_features=1,
            edge_out_features=1,
            emb_features=cfg.model.emb_features,
            hidden_features=cfg.model.hidden_features,
            ppgn_features=cfg.model.ppgn_features,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout
        )
    else:
        raise ValueError(f"Unknown model name: {cfg.model.name}")

    # Method
    method = gg.method.Expansion(
        batch_size=cfg.training.batch_size,
        spectrum_extractor=spectrum_extractor,
        emb_features=cfg.model.emb_features,
    )
    
    # Placement
    if cfg.training.placement == "replace":
        placement = gg.placement.RePlAce()
    else:
        raise ValueError(f"Unknown placement name: {cfg.training.placement}")
    
    # Policy update
    if cfg.training.optimizer == "reinforce":
        policy_optimizer = gg.policy.Reinforce(gamma=cfg.optimizer.parameters.gamma)
    else:
        raise ValueError(f"Unknown policy optimizer name: {cfg.training.policy_optimizer}")
    
    return {
        "method": method,
        "placement": placement,
        "model": model,
        "sign_net": sign_net,
        "policy_optimizer" : policy_optimizer,
    }


@hydra.main(config_path="config", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    # Fix random seeds
    seed = 1
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)

    # routing
    if cfg.dataset.load:
        with open(Path("./data") / f"{cfg.dataset.name}.pkl", "rb") as f:
            routing = pickle.load(f)

    data = gg.data.Routing(routing)

    # Metrics
    validation_metrics = [
        #gg.metrics.Novelty(),
    ]

    # Method
    if cfg.method.name == "expansion":
        method_items = get_expansion_items(cfg)
    else:
        raise ValueError(f"Unknown method name: {cfg.method.name}")
    method_items = defaultdict(lambda: None, method_items)

    # Trainer
    th.set_float32_matmul_precision("high")
    trainer = gg.training.Trainer(
        sign_net=method_items["sign_net"],
        model=method_items["model"],
        method=method_items["method"],
        placement=method_items["placement"],
        policy_optimizer=method_items["policy_optimizer"],
        routing=data,
        metrics=validation_metrics,
        cfg=cfg,
    )
    
    trainer.train()


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()