"""Load pretrained weights and save or resume a training run."""

import os
from pathlib import Path

import torch as th
import torch.distributed as dist


# ===========================================================================
# Model transfer and resumable checkpoints
# ===========================================================================

def load_pretrained_model(trainer):
    """Initialize only model weights for a fresh fine-tuning run."""
    checkpoint_name = trainer.cfg.algo.pretrained_checkpoint
    checkpoint_path = (
        Path(__file__).resolve().parents[2] / "checkpoints" / checkpoint_name
    )
    checkpoint = th.load(checkpoint_path, map_location="cpu")
    # Weight-only files identify the algorithm directly; run checkpoints also
    # contain its resumable state under the algorithm key.
    algorithm_name = checkpoint.get("algorithm_name", checkpoint["algorithm"])
    if algorithm_name != trainer.cfg.algo.name:
        raise ValueError(
            "Pretrained checkpoint algorithm does not match the selected algorithm"
        )
    model = (
        trainer.model.module
        if isinstance(trainer.model, th.nn.parallel.DistributedDataParallel)
        else trainer.model
    )
    instance_specific_parameters = getattr(model, "instance_specific_parameter_prefixes", ())
    model_weights = model.state_dict()
    incompatible_parameters = [
        name
        for name, value in model_weights.items()
        if not name.startswith(instance_specific_parameters)
        and (
            name not in checkpoint["model"]
            or checkpoint["model"][name].shape != value.shape
        )
    ]
    if incompatible_parameters:
        raise ValueError(
            "Pretrained shared architecture mismatch: "
            + ", ".join(incompatible_parameters)
        )
    shared_weights = {
        name: value
        for name, value in checkpoint["model"].items()
        if name in model_weights
        and value.shape == model_weights[name].shape
        and not name.startswith(instance_specific_parameters)
    }
    model.load_state_dict(shared_weights, strict=False)
    if hasattr(trainer, "server"):
        trainer.server.update_weights(
            {key: value.detach().cpu() for key, value in model.state_dict().items()}
        )
    if trainer.rank == 0:
        source_step = checkpoint.get("source_step", checkpoint.get("step", "unknown"))
        print(
            "Initialized model weights from "
            f"{checkpoint_path} (source step {source_step}; "
            f"transferred {len(shared_weights)}/{len(model_weights)} tensors)",
            flush=True,
        )


def resume_from_checkpoint(trainer):
    checkpoint_path = trainer.output_dir / "checkpoints" / "latest.pt"

    checkpoint = th.load(checkpoint_path, map_location=trainer.device)
    model = (
        trainer.model.module
        if isinstance(trainer.model, th.nn.parallel.DistributedDataParallel)
        else trainer.model
    )
    model.load_state_dict(checkpoint["model"])

    if trainer.optimizer is not None:
        trainer.optimizer.load_state_dict(checkpoint["optimizer"])
    trainer.algorithm.load_state_dict(checkpoint.get("algorithm", {}))
    if "environment" in checkpoint and hasattr(trainer.env, "load_state_dict"):
        trainer.env.load_state_dict(checkpoint["environment"])
    if hasattr(trainer, "server"):
        trainer.server.update_weights(
            {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )

    trainer.step = checkpoint["step"]
    trainer.run_id = checkpoint.get("run_id", None)
    trainer.best_return = checkpoint["best_return"]
    trainer.best_return = {
        instance_id: trainer.best_return.get(instance_id)
        for instance_id in range(len(trainer.context))
    }


def save_checkpoint(trainer):
    """Atomically replace the compact checkpoint before a collection."""
    if trainer.rank != 0:
        if trainer.is_distributed:
            dist.barrier()
        return

    model = (
        trainer.model.module
        if isinstance(trainer.model, th.nn.parallel.DistributedDataParallel)
        else trainer.model
    )

    checkpoint = {
        "format_version": 1,
        "algorithm_name": trainer.cfg.algo.name,
        "model": model.state_dict(),
        "optimizer": (
            trainer.optimizer.state_dict() if trainer.optimizer is not None else None
        ),
        "step": trainer.step,
        "run_id": trainer.run_id,
        "best_return": trainer.best_return,
        "algorithm": trainer.algorithm.state_dict(),
    }
    if hasattr(trainer.env, "state_dict"):
        checkpoint["environment"] = trainer.env.state_dict()

    checkpoint_dir = trainer.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "latest.pt"
    temporary_path = checkpoint_path.with_suffix(".tmp")
    th.save(checkpoint, temporary_path)
    os.replace(temporary_path, checkpoint_path)

    if trainer.is_distributed:
        dist.barrier()
