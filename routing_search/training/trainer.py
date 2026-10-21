"""Generic collection, optimization, validation, logging, and checkpoint loop."""

import math
import pickle
from pathlib import Path
from time import time

import torch as th
import torch.distributed as dist
import torch.nn as nn
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from routing_search.core.replay_buffer import ReplayBuffer
from routing_search.core.types import Environment, LogImage
from routing_search.models.popart import value_target_moments
from routing_search.runtime.inference_server import InferenceServer

from . import checkpointing, logging


# ===========================================================================
# Training lifecycle
# ===========================================================================

class Trainer:
    def __init__(
        self,
        model,
        env: Environment,
        context,
        metrics,
        cfg,
        algorithm,
        rank=0,
        world_size=1,
        device="cpu",
    ):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.context = context
        self.metrics = metrics
        self.cfg = cfg
        self.algorithm = algorithm

        model = model.to(device)
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        self.is_distributed = world_size > 1
        if self.is_distributed and trainable_parameters:
            device_id = int(self.device.split(":")[-1])
            self.model = nn.parallel.DistributedDataParallel(
                model,
                device_ids=[device_id],
                output_device=device_id,
                # A minibatch may not exercise every policy head.
                find_unused_parameters=True,
            )
        else:
            self.model = model
        self.value_normalizer = getattr(model, "value_normalizer", None)

        self.env = env.to(device)
        self.output_dir = Path(HydraConfig.get().runtime.output_dir)

        self.optimizer = (
            th.optim.AdamW(
                trainable_parameters, lr=cfg.training.lr, weight_decay=0.0
            )
            if trainable_parameters
            else None
        )

        self.replay_buffer = ReplayBuffer(
            max_collections=cfg.algo.get("replay_buffer", {}).get("memory"),
            device=device,
        )

        self.step = 0
        self.run_id = None
        self.updates_per_collection = None
        self.best_return = {
            instance_id: None for instance_id in range(len(self.context))
        }

        if cfg.training.resume:
            checkpointing.resume_from_checkpoint(self)
            if self.rank == 0:
                print(f"Resuming from step {self.step}", flush=True)
        elif cfg.get("pretrained", False):
            checkpointing.load_pretrained_model(self)

        self.algorithm.initialize(self)

        if cfg.wandb.logging and self.rank == 0:
            import wandb

            self.wandb_run = wandb.init(
                project="routing-search",
                config=OmegaConf.to_container(cfg, resolve=True),
                name=cfg.name,
                id=self.run_id,
                resume="allow" if self.run_id is not None else None,
            )
            self.run_id = self.wandb_run.id
        else:
            self.wandb_run = None

        # Start the service only after checkpoint validation and initialization.
        # Each rank sends its own inference requests to its local model.
        state_bank_capacity = self.algorithm.state_bank_capacity(self)
        model = (
            self.model.module
            if isinstance(self.model, nn.parallel.DistributedDataParallel)
            else self.model
        )
        self.server = InferenceServer(
            model,
            self.env,
            self.context,
            self.env.create_state_bank(state_bank_capacity, self.context, self.device),
            device=self.device,
            batch_size=self.cfg.training.collection_batch_size_per_gpu,
            timeout_ms=self.cfg.algo.parameters.timeout_ms,
            show_throughput=self.cfg.show_throughput,
        )

        if self.rank == 0:
            parameter_count = sum(p.numel() for p in model.parameters())
            print(f"Total number of parameters: {parameter_count / 1e6} Million.")


    # ===========================================================================
    # Collection and optimization
    # ===========================================================================

    def train(self):
        if self.rank == 0:
            print(f"{self.cfg.algo.name} training on {self.device}", flush=True)

        self.model.train()
        if self.cfg.training.save_checkpoint:
            checkpointing.save_checkpoint(self)

        start = time()
        logs = self.collect_data()
        logs["collecting_time"] = time() - start
        logging.log_metrics(self, {"training": logs})

        updates_since_collection = 0
        step_limit = int(self.cfg.training.num_steps)
        last_step = False

        while not last_step:
            self.step += 1
            # -1 leaves termination to the external time limit or interruption.
            last_step = step_limit != -1 and self.step >= step_limit

            if updates_since_collection >= self.updates_per_collection:
                if self.cfg.training.save_checkpoint:
                    checkpointing.save_checkpoint(self)
                start = time()
                logs = self.collect_data()
                logs["collecting_time"] = time() - start
                logging.log_metrics(self, {"training": logs})
                updates_since_collection = 0

            if updates_since_collection == 0:
                normalizer = self.value_normalizer
                if normalizer is not None:
                    newest_size = self.replay_buffer.collection_sizes[-1]
                    if newest_size <= 0:
                        raise RuntimeError(
                            "Cannot initialize PopArt from an empty collection"
                        )
                    storage = self.replay_buffer.storage
                    moments = value_target_moments(
                        storage.target.returns[-newest_size:],
                        storage.state.instance_id[-newest_size:],
                        len(self.context),
                    )
                    if self.is_distributed:
                        dist.all_reduce(moments, op=dist.ReduceOp.SUM)
                    normalizer.update(*moments.unbind(dim=1), optimizer=self.optimizer)

            start = time()
            logs = self.run_step()
            logs["update_time"] = time() - start
            updates_since_collection += 1

            if self.cfg.training.log_interval > 0 and (
                self.step % self.cfg.training.log_interval == 0 or last_step
            ):
                logging.log_metrics(self, {"training": logs})

            if (
                self.cfg.training.log_best_interval > 0
                and self.step % self.cfg.training.log_best_interval == 0
            ) or last_step:
                self.run_evaluation()

        if self.cfg.training.save_checkpoint:
            checkpointing.save_checkpoint(self)
        self.server.shutdown()


    def collect_data(self):
        # Update the GPU server's copy of the model.
        model = (
            self.model.module
            if isinstance(self.model, nn.parallel.DistributedDataParallel)
            else self.model
        )
        self.server.update_weights(
            {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )
        self.server.clear_state_bank()

        collection = self.algorithm.collect_data(self)
        logging.log_best_solutions(self, collection.candidates)

        logs = collection.logs
        if self.optimizer is None:
            self.updates_per_collection = 1
            return logs
        n_collected = int(logs["num_collected_states"])
        if self.is_distributed:
            # Every rank must run the same number of optimizer updates.
            # Use the smallest collection because episode lengths can differ.
            shared_n_collected = th.tensor(n_collected, device=self.device)
            dist.all_reduce(shared_n_collected, op=dist.ReduceOp.MIN)
            n_collected = int(shared_n_collected.item())
            logs["num_collected_states"] = n_collected
        if n_collected <= 0:
            raise RuntimeError("Collection did not produce any training states")

        reuse = self.algorithm.sample_reuse(self)
        if reuse <= 0:
            raise ValueError("Sample reuse must be greater than zero")

        local_batch_size = int(self.cfg.training.training_batch_size)
        self.updates_per_collection = max(
            1,
            math.ceil(n_collected * reuse / local_batch_size),
        )
        return logs


    def run_step(self):
        if self.optimizer is None:
            return {}

        # Split the training batch into passes that fit in GPU memory.
        accumulation_steps = int(self.cfg.training.n_gradient_accumulation_steps)
        local_target_batch_size = int(self.cfg.training.training_batch_size)
        max_microbatch_size = int(self.cfg.training.microbatch_size_per_gpu)

        self.optimizer.zero_grad()
        logs = {}
        normalizer = self.value_normalizer

        processed = 0
        for accumulation_step in range(accumulation_steps):
            remaining_steps = accumulation_steps - accumulation_step
            remaining = local_target_batch_size - processed
            batch_size = min(
                max_microbatch_size,
                math.ceil(remaining / remaining_steps),
            )
            if batch_size <= 0:
                break

            batch = self.replay_buffer.sample(batch_size)
            policy_out, value = self.env.evaluate_model(
                self.context,
                batch.state,
                self.model,
            )

            normalized_value = value
            normalized_target = batch.target.returns
            if normalizer is not None:
                normalized_value = normalizer.normalize(value, batch.state.instance_id)
                normalized_target = normalizer.normalize(
                    batch.target.returns, batch.state.instance_id
                )

            loss, logs = self.algorithm.compute_loss(
                trainer=self,
                batch=batch,
                policy_out=policy_out,
                value=value,
                normalized_value=normalized_value,
                normalized_target=normalized_target,
            )

            (loss * (batch_size / local_target_batch_size)).backward()
            processed += batch_size

        model_grad_norm = th.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.cfg.training.clip_grad_norm,
        ).item()
        logs["model_grad_norm"] = model_grad_norm

        self.optimizer.step()

        if normalizer is not None:
            logs["popart"] = {
                self.context.name(instance_id): {
                    "mean": normalizer.target_mean[
                        instance_id * normalizer.outputs_per_task
                    ].item(),
                    "std": normalizer.target_std[
                        instance_id * normalizer.outputs_per_task
                    ].item(),
                }
                for instance_id in range(len(self.context))
            }

        after_step = getattr(self.algorithm, "after_optimizer_step", None)
        if after_step is not None:
            after_step(self)

        return logs


    # ===========================================================================
    # Evaluation
    # ===========================================================================

    def run_evaluation(self):
        """Run validation, record improved solutions, and log evaluation metrics."""
        if self.rank == 0:
            print(f"Validation at step {self.step}", flush=True)

        # Update the GPU server's copy of the model.
        model = (
            self.model.module
            if isinstance(self.model, nn.parallel.DistributedDataParallel)
            else self.model
        )
        self.server.update_weights(
            {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )
        self.server.clear_state_bank()
        local_instance_ids = list(
            range(self.rank, len(self.context), self.world_size)
        )
        candidates = self.algorithm.run_validation_episodes(self, local_instance_ids)
        best_solutions = logging.log_best_solutions(self, candidates, source="validation")
        if self.rank != 0:
            return

        validation_results = {}
        rendered_artifacts = []
        try:
            for instance_id, episode_return, final_state in sorted(
                best_solutions,
                key=lambda episode: episode[0],
            ):
                instance_results = {
                    "reward": float(th.as_tensor(episode_return).item()),
                }
                if final_state is not None:
                    artifacts = self.env.evaluation_artifacts(final_state, self.context)
                    rendered_artifacts.append(artifacts)
                    instance_results["sample"] = artifacts.sample
                    instance_results.update(artifacts.metrics)
                    for metric in self.metrics:
                        instance_results[str(metric)] = metric(
                            predicted_samples=artifacts.sample
                        )
                    if artifacts.visualization is not None:
                        instance_results["example"] = LogImage(artifacts.visualization)
                validation_results[self.context.name(instance_id)] = instance_results

            logging.log_metrics(self, {"test": validation_results})

            if self.cfg.training.save_checkpoint:
                test_dir = self.output_dir / "test"
                test_dir.mkdir(exist_ok=True)
                for instance_results in validation_results.values():
                    instance_results.pop("example", None)
                with (test_dir / f"step_{self.step}.pkl").open("wb") as stream:
                    pickle.dump(validation_results, stream)
        finally:
            # Keep figures alive until logging finishes, including on failures.
            for artifacts in rendered_artifacts:
                if artifacts.cleanup is not None:
                    artifacts.cleanup()
