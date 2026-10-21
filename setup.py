from setuptools import find_packages, setup


# ===========================================================================
# Package metadata
# ===========================================================================

setup(
    name="routing-search",
    version="0.1.0",
    packages=find_packages(include=("routing_search", "routing_search.*")),
    python_requires=">=3.10",
    author="Dorian Gailhard",
    description="Obstacle-aware routing with Gumbel MCTS, PPO-EWMA, and classical baselines",
    install_requires=[
        "numpy>=1.24,<2",
        "torch>=2.0,<3",
        "torch-scatter>=2.1",
        "torch-sparse>=0.6",
        "networkx>=3,<4",
        "hydra-core>=1.3,<1.4",
        "omegaconf>=2.3,<2.4",
        "matplotlib>=3.7,<4",
        "numba>=0.59,<1",
    ],
    extras_require={
        "tracking": ["wandb>=0.16,<1"],
        "test": ["pytest>=8,<9"],
        "notebooks": ["jupyterlab>=4,<5", "ipykernel>=6,<7"],
    },
)
