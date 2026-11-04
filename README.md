# Validity-Preserving Hierarchical RL for Joint Routing and Switch Placement in EDA

This repository contains the reference implementation of the paper [Validity-Preserving Hierarchical RL for Joint Routing and Switch Placement in EDA](http://arxiv.org/abs/2609.39749).

## Setup

To get started, follow these steps:

+ Clone this repository

+ Create the specified [conda](https://docs.conda.io/en/latest/) environment named `routing-search` by running the following command:

    ```bash
    conda env create -f environment.yaml
    ```


## Usage

The main entry point is `main.py` with parameters managed by the [Hydra](https://hydra.cc/) framework.
To reproduce the results from the paper, run:

```bash
python main.py +experiment=XXX
```

where `XXX` follows one of these patterns:

- Pretraining: `{algo}_pretrain_24`, with `algo` in `{mcts, ppo, random_search, genetic_search}`.
- Fine-tuning: `{algo}_finetuning_instance_{id}_{init}`, with `algo` in `{mcts, ppo}`, `id` in `{01, 02, 03, 04}`, and `init` in `{pretrained, scratch}`.

For example, `mcts_finetuning_instance_01_pretrained` loads the MCTS pretrained checkpoint, while the corresponding `scratch` experiment starts from random weights. The heuristic baseline is run separately in `notebooks/heuristic.ipynb`.

Before committing to a full run, try a few short runs with `show_throughput=true` and tune the collection batch size (`training.collection_batch_size_per_gpu`) and the number of workers per rank (`algo.parameters.cpu_workers`) for your hardware.

New experiments can be added by adding a pickle file in `data/` and creating a new config file in `config/experiment/` or passing the parameters directly through the command line. Please refer to the [Hydra documentation](https://hydra.cc/docs/intro/) for more information.


### Checkpoints

When `training.save_checkpoint` in the configuration is set to `True`, checkpoints are saved. To resume training from a checkpoint, set `training.resume` to `True` to resume from the latest checkpoint.


### Wandb

To log the results to [Wandb](https://wandb.ai/), set `wandb.logging` to `True` in the configuration.


### Jupyter notebooks

Additionally, we provide two Jupyter notebooks: `heuristic.ipynb`, containing our heuristic baseline, and `create_dataset.ipynb`, containing the code to generate new floorplan datasets in our custom format.


## Citation

When using this code, please cite our paper:
```
@article{gailhard2026validity,
  title={Validity-Preserving Hierarchical RL for Joint Routing and Switch Placement in EDA},
  author={Gailhard, Dorian and Lecerf, Ugo and Tartaglione, Enzo and Conte, Donatello and Giraldo, Jhony H},
  journal={arXiv preprint arXiv:2609.39749},
  year={2026}
}
```


## Acknowledgments

This codebase was written almost entirely by OpenAI Codex.

We acknowledge the [ANR – FRANCE](https://anr.fr/) (French National Research Agency) for its financial support of the [System On Chip Design leveraging Artificial Intelligence (SODA)](https://anr.fr/Project-ANR-23-IAS3-0004) project under grant ANR-23-IAS3-0004. This project has also been partially funded by the [Hi!PARIS Center on Data Analytics and Artificial Intelligence](https://www.hi-paris.fr/).
