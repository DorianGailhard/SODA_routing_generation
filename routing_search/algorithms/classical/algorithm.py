"""Random and genetic sequence search through the shared training pipeline."""

import torch as th
import torch.distributed as dist

from routing_search.runtime.types import CollectionOutput
from routing_search.runtime.workers import run_episode_workers
from routing_search.training.logging import reward_log_stats

from . import genetic
from .rollout import evaluate_population


# ===========================================================================
# Classical search
# ===========================================================================

class Classical:
    """Evaluate action sequences and retain each instance's best candidates."""

    def __init__(self):
        self.collection_count = 0
        self.incumbent_sequences = []
        self.incumbent_returns = []
        self.populations = []


    def initialize(self, trainer):
        """Create per-instance parent pools when no population has been restored."""
        instance_count = len(trainer.context)
        if not self.populations:
            self.populations = [[] for _ in range(instance_count)]
            self.incumbent_sequences = [None] * instance_count
            self.incumbent_returns = [-float("inf")] * instance_count


    def state_bank_capacity(self, trainer):
        """Reserve only the two live states needed by each assigned candidate."""
        population_size = int(trainer.cfg.algo.parameters.population_size)
        instance_count = len(trainer.context)
        candidates_per_instance = (
            population_size + instance_count - 1
        ) // instance_count
        return [2 * candidates_per_instance + 1] * instance_count


    # ===========================================================================
    # Checkpointing
    # ===========================================================================

    def state_dict(self):
        return {
            "collection_n": self.collection_count,
            "incumbent_sequences": self.incumbent_sequences,
            "incumbent_returns": self.incumbent_returns,
            "populations": self.populations,
        }


    def load_state_dict(self, state):
        self.collection_count = int(state.get("collection_n", 0))
        self.incumbent_sequences = list(state.get("incumbent_sequences", []))
        self.incumbent_returns = [
            float(value) for value in state.get("incumbent_returns", [])
        ]
        self.populations = [
            [
                (float(episode_return), [tuple(gene) for gene in sequence])
                for episode_return, sequence in population
            ]
            for population in state.get("populations", [])
        ]


    # ===========================================================================
    # Collection and validation
    # ===========================================================================

    def collect_data(self, trainer):
        """Evaluate one rank's candidates, update parent pools, and report rewards."""
        self.collection_count += 1
        params = trainer.cfg.algo.parameters
        population_size = int(params.population_size)
        strategy = str(params.strategy)
        instance_count = len(trainer.context)
        instance_offset = (
            (trainer.rank + self.collection_count - 1)
            * (population_size % instance_count)
        )
        instance_ids = [
            (instance_offset + index) % instance_count
            for index in range(population_size)
        ]
        sequences = (
            genetic.make_sequences(
                self.populations, instance_ids, params,
                seed=(
                    th.initial_seed() + self.collection_count * 1_000_003 + trainer.rank
                ),
            )
            if strategy == "genetic" else None
        )
        candidates = self._evaluate_candidates(
            trainer, instance_ids, sequences=sequences
        )
        self._update_population(trainer, candidates)

        returns_by_instance = [[] for _ in range(instance_count)]
        for candidate in candidates:
            returns_by_instance[candidate.instance_id].append(candidate.episode_return)
        logs = {
            trainer.context.name(instance_id): reward_log_stats(values)
            for instance_id, values in enumerate(returns_by_instance) if values
        }
        logs.update({
            "num_collected_states": 0,
            "evaluated_candidates": self.collection_count * population_size,
            "population_size": population_size,
            "parent_pool_size": (
                int(params.parent_pool_size) if strategy == "genetic" else 1
            ),
            "sequence_length": sum(len(candidate.sequence) for candidate in candidates)
            / population_size,
        })
        return CollectionOutput(
            logs=logs,
            candidates=[
                (candidate.instance_id, candidate.episode_return, candidate.state_ref)
                for candidate in candidates
            ],
        )


    def run_validation_episodes(self, trainer, instance_ids):
        """Replay each assigned instance's best sequence without mutation."""
        instance_ids = list(instance_ids)
        if not instance_ids:
            return []
        candidates = self._evaluate_candidates(
            trainer,
            instance_ids=instance_ids,
            validation=True,
        )
        return [
            (candidate.instance_id, candidate.episode_return, candidate.state_ref)
            for candidate in candidates
        ]


    # ===========================================================================
    # Candidate evaluation
    # ===========================================================================

    def _evaluate_candidates(
        self,
        trainer,
        instance_ids,
        validation=False,
        sequences=None,
    ):
        """Split candidates across this rank's workers and collect their results."""
        params = trainer.cfg.algo.parameters
        strategy = "replay" if validation else str(params.strategy)
        worker_count = int(params.cpu_workers)
        instance_groups = [
            list(instance_ids[worker_index::worker_count])
            for worker_index in range(worker_count)
        ]
        worker_options = [
            {
                "incumbent_sequences": self.incumbent_sequences,
                "strategy": strategy,
                "mutation_rate": 0.0 if validation else float(params.mutation_rate),
                "random_fraction": 0.0 if validation else float(params.random_fraction),
                "seed": (
                    th.initial_seed() + self.collection_count * 1_000_003
                    + trainer.rank * worker_count + worker_index
                ),
                "sequences": (
                    None if sequences is None else sequences[worker_index::worker_count]
                ),
            }
            for worker_index in range(worker_count)
        ]
        results = run_episode_workers(
            trainer, instance_groups, evaluate_population, worker_options,
        )
        return [candidate for records in results for candidate in records]


    # ===========================================================================
    # Population updates
    # ===========================================================================

    def _update_population(self, trainer, candidates):
        """Merge each rank's leading candidates into the per-instance parent pools."""
        params = trainer.cfg.algo.parameters
        parent_pool_size = (
            int(params.parent_pool_size) if params.strategy == "genetic" else 1
        )
        records_by_instance = {
            instance_id: [] for instance_id in range(len(trainer.context))
        }
        for candidate in candidates:
            records_by_instance[int(candidate.instance_id)].append(
                (float(candidate.episode_return), candidate.sequence)
            )
        local_proposals = {
            instance_id: sorted(records, key=lambda item: item[0], reverse=True)[
                :parent_pool_size
            ]
            for instance_id, records in records_by_instance.items()
        }

        proposals_by_rank = [local_proposals]
        if trainer.is_distributed:
            proposals_by_rank = [None] * trainer.world_size
            dist.all_gather_object(proposals_by_rank, local_proposals)

        # All ranks see the same proposals and make the same elitist selection.
        for instance_id in range(len(trainer.context)):
            records = list(self.populations[instance_id])
            for rank_proposals in proposals_by_rank:
                records.extend(rank_proposals[instance_id])
            population = genetic.select_survivors(records, parent_pool_size)
            self.populations[instance_id] = population
            if not population:
                continue
            episode_return, sequence = population[0]
            self.incumbent_returns[instance_id] = float(episode_return)
            self.incumbent_sequences[instance_id] = list(sequence)
