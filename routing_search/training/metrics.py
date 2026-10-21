"""Critic metrics computed separately for each task."""

import torch as th


# ===========================================================================
# Individual metrics
# ===========================================================================

@th.no_grad()
def explained_variance(prediction, target, eps=1e-12, *, statistics=None):
    """Measure the fraction of target variance explained by the prediction."""
    if statistics is None:
        target_variance = target.var(unbiased=False)
        error_variance = (prediction - target).var(unbiased=False)
    else:
        target_variance = statistics["target_variance"]
        error_variance = statistics["error_variance"]
    return th.where(
        target_variance > eps,
        1.0 - error_variance / target_variance.clamp_min(eps),
        th.zeros_like(target_variance),
    )


@th.no_grad()
def correlation(prediction, target, eps=1e-12, *, statistics=None):
    """Compute Pearson correlation between predictions and targets."""
    if statistics is None:
        centered_prediction = prediction - prediction.mean()
        centered_target = target - target.mean()
        covariance = (centered_prediction * centered_target).mean()
        prediction_variance = centered_prediction.square().mean()
        target_variance = centered_target.square().mean()
    else:
        covariance = statistics["covariance"]
        prediction_variance = statistics["prediction_variance"]
        target_variance = statistics["target_variance"]
    scale = (prediction_variance * target_variance).sqrt().clamp_min(eps)
    return th.nan_to_num(covariance / scale)


@th.no_grad()
def normalized_rmse(prediction, target, eps=1e-8, *, statistics=None):
    """Express prediction RMSE relative to the target standard deviation."""
    if statistics is None:
        mean_squared_error = (prediction - target).square().mean()
        target_variance = target.var(unbiased=False)
    else:
        mean_squared_error = statistics["mean_squared_error"]
        target_variance = statistics["target_variance"]
    target_std = target_variance.sqrt().clamp_min(eps)
    return mean_squared_error.sqrt() / target_std


# ===========================================================================
# Per-task aggregation
# ===========================================================================

@th.no_grad()
def value_metrics(prediction, target, task_ids, n_tasks):
    """Return equally weighted averages and per-task quality metrics."""
    prediction = prediction.reshape(-1)
    target = target.reshape(-1)
    task_ids = task_ids.reshape(-1).long()

    # Precompute per-task statistics once and reuse them across metrics.
    # Accumulate means in float64 and center before squaring to avoid cancellation.
    prediction = prediction.double()
    target = target.double()
    counts = th.bincount(task_ids, minlength=n_tasks)
    safe_counts = counts.clamp_min(1)

    def mean_by_task(values):
        sums = values.new_zeros(n_tasks)
        sums.scatter_add_(0, task_ids, values)
        return sums / safe_counts

    error = prediction - target
    centered_prediction = prediction - mean_by_task(prediction)[task_ids]
    centered_target = target - mean_by_task(target)[task_ids]
    centered_error = error - mean_by_task(error)[task_ids]
    statistics = {
        "counts": counts,
        "prediction_variance": mean_by_task(centered_prediction.square()),
        "target_variance": mean_by_task(centered_target.square()),
        "error_variance": mean_by_task(centered_error.square()),
        "covariance": mean_by_task(centered_prediction * centered_target),
        "mean_squared_error": mean_by_task(error.square()),
    }

    metric_names = ("explained_variance", "value_corr", "value_rmse_over_target_std")
    metrics = th.stack([
        explained_variance(prediction, target, statistics=statistics),
        correlation(prediction, target, statistics=statistics),
        normalized_rmse(prediction, target, statistics=statistics),
    ], dim=1)
    active = statistics["counts"] > 0
    averages = (metrics * active[:, None]).sum(dim=0) / active.sum().clamp_min(1)

    # Transfer all results together, rather than synchronizing for each metric.
    values_cpu = th.cat([metrics, averages[None, :]], dim=0).cpu().tolist()
    per_task = []
    for is_active, values in zip(active.cpu().tolist(), values_cpu[:-1]):
        if not is_active:
            per_task.append(None)
            continue
        per_task.append({
            "explained_variance": values[0],
            "value_corr": values[1],
        })
    return dict(zip(metric_names, values_cpu[-1])), per_task
