"""Tournament selection, sequence crossover, and elitist survivor selection."""

import numpy as np


# ===========================================================================
# Sequence generation
# ===========================================================================

def make_sequences(populations, instance_ids, params, *, seed):
    """Produce inherited sequences; None marks a candidate that starts fresh."""
    rng = np.random.default_rng(seed)
    random_fraction = float(params.random_fraction)
    crossover_rate = float(params.crossover_rate)
    tournament_size = int(params.tournament_size)
    sequences = []
    for instance_id in instance_ids:
        population = populations[int(instance_id)]
        if not population or rng.random() < random_fraction:
            sequences.append(None)
            continue
        first = select_parent(population, tournament_size, rng)
        if len(population) > 1 and rng.random() < crossover_rate:
            second = select_parent(population, tournament_size, rng)
            sequences.append(crossover(first, second, rng))
        else:
            sequences.append(list(first))
    return sequences


# ===========================================================================
# Parent selection and crossover
# ===========================================================================

def select_parent(population, tournament_size, rng):
    """Return the highest-reward sequence in a sampled tournament."""
    size = min(int(tournament_size), len(population))
    competitors = rng.choice(len(population), size=size, replace=False)
    winner = max(competitors, key=lambda index: population[int(index)][0])
    return population[int(winner)][1]


def crossover(first, second, rng):
    """Join a prefix from the first sequence to a suffix from the second."""
    overlap_length = min(len(first), len(second))
    if overlap_length < 2:
        return list(first)
    crossover_point = int(rng.integers(1, overlap_length))
    return list(first[:crossover_point]) + list(second[crossover_point:])


# ===========================================================================
# Survivor selection
# ===========================================================================

def select_survivors(records, population_size):
    """Keep the highest-reward distinct sequences up to the requested pool size."""
    unique = {}
    for episode_return, sequence in records:
        key = tuple(tuple(gene) for gene in sequence)
        previous = unique.get(key)
        if previous is None or float(episode_return) > previous[0]:
            unique[key] = (float(episode_return), list(key))
    return sorted(unique.values(), key=lambda item: item[0], reverse=True)[
        :population_size
    ]
