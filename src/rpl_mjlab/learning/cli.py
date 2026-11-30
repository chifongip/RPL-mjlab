"""Command-line overrides for settings used by the migrated trainers."""

import argparse
import math
from pathlib import Path


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("must be finite")
    return number


def _boolean(value: str) -> bool:
    value = value.lower()
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected True or False")
    return value == "true"


def _run_name(value: str) -> str:
    if not value.strip() or value in (".", "..") or "/" in value or "\\" in value:
        raise argparse.ArgumentTypeError("use a nonempty run name without path separators")
    return value


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--num-envs", "--training.num-envs", type=_positive_int, help="Total worlds across ranks",
    )
    parser.add_argument("--seed", "--training.seed", type=int)
    parser.add_argument("--name", "--training.name", type=_run_name, help="Name in the run directory")
    parser.add_argument("--resume", "--training.checkpoint", type=Path, help="Local .pt checkpoint")
    parser.add_argument("--output", type=Path, help="Parent directory for timestamped runs")
    parser.add_argument(
        "--mid-terrain-stop", action="store_true",
        help="Enable 4-6 s mid-episode command resampling and looped ACCAD motion for mid-terrain stopping",
    )


def add_algorithm_arguments(parser: argparse.ArgumentParser, *, student: bool) -> None:
    group = parser.add_argument_group("algorithm overrides", argument_default=argparse.SUPPRESS)
    group.add_argument(
        "--iterations", "--algo.config.num-learning-iterations", dest="algo.num_learning_iterations",
        type=_positive_int, help="Number of updates to run, including when resuming",
    )
    group.add_argument(
        "--save-interval", "--algo.config.save-interval", dest="algo.save_interval",
        type=_positive_int, help="Checkpoint interval in iterations",
    )
    group.add_argument(
        "--log-raw-episode", dest="algo.log_raw_episode", action="store_true",
        help="Log unweighted episode rewards",
    )

    fields_by_type = [
        (_positive_int, ("num_learning_epochs", "num_mini_batches", "num_steps_per_env")),
        (_boolean, ("init_at_random_ep_len", "load_optimizer", "log_raw_episode")),
        (_finite_float, (
            "actor_learning_rate", "max_grad_norm", "actor_optimizer.weight_decay",
            "init_noise_std_lower_body", "init_noise_std_upper_body",
        )),
    ]
    if student:
        fields_by_type += [
            (_positive_int, ("num_scheduler_iterations",)),
            (_nonnegative_int, ("warmup_params.warmup_steps",)),
            (_boolean, ("use_scheduler", "use_warmup")),
            (_finite_float, (
                "bc_loss_coef", "scheduler_params.eta_min",
                "warmup_params.warmup_start_factor", "warmup_params.warmup_end_factor",
            )),
        ]
        for body in ("lower_body", "upper_body"):
            group.add_argument(
                f"--algo.config.loss-types.{body.replace('_', '-')}", dest=f"algo.loss_types.{body}",
                choices=("mse", "mse_domain", "mae", "l1_norm", "l2_norm", "bce"),
            )
    else:
        fields_by_type += [
            (_boolean, ("use_symmetry",)),
            (_finite_float, (
                "critic_learning_rate", "critic_optimizer.weight_decay",
                "clip_param", "gamma", "lam", "value_loss_coef", "entropy_coef", "desired_kl",
                "symmetry_actor_coef", "symmetry_critic_coef",
                "min_actor_learning_rate", "max_actor_learning_rate",
                "min_critic_learning_rate", "max_critic_learning_rate",
            )),
        ]
        group.add_argument("--algo.config.schedule", dest="algo.schedule", choices=("fixed", "adaptive"))

    for converter, fields in fields_by_type:
        for field in fields:
            group.add_argument(
                "--algo.config." + field.replace("_", "-"), dest=f"algo.{field}", type=converter,
            )


def apply_algorithm_overrides(parser: argparse.ArgumentParser, args: argparse.Namespace, config: dict) -> None:
    """Apply explicit CLI values to a run's private copy of its preset."""
    for argument, value in vars(args).items():
        if not argument.startswith("algo."):
            continue
        field, _, nested = argument.removeprefix("algo.").partition(".")
        if nested:
            config[field][nested] = value
        else:
            config[field] = value

    for field in (
        "num_learning_iterations", "save_interval", "num_steps_per_env",
        "num_mini_batches", "num_learning_epochs",
    ):
        if config[field] < 1:
            parser.error(f"--algo.config.{field.replace('_', '-')} must be positive")
