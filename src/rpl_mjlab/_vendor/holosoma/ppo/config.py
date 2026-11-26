"""Configuration types used by the pinned expert PPO implementation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerConfig:
    hidden_dims: list[int]
    activation: str
    dropout_prob: float
    use_layer_norm: bool
    encoder_activation: str
    encoder_input_name: str
    input_channels: int
    input_height: int
    input_width: int
    hidden_channels: list[int] | None
    kernel_size: int
    stride: int
    padding: int | str
    module_input_name: list[str]


@dataclass(frozen=True)
class ModuleConfig:
    type: str
    input_dim: list[str]
    output_dim: list[str | int]
    layer_config: LayerConfig


@dataclass(frozen=True)
class PPOMultiModuleDictConfig:
    actor_lower_body: ModuleConfig
    critic_lower_body: ModuleConfig
    actor_upper_body: ModuleConfig
    critic_upper_body: ModuleConfig


@dataclass(frozen=True)
class PPOMAConfig:
    module_dict: PPOMultiModuleDictConfig
    body_keys: list[str]
    init_noise_std_lower_body: float
    init_noise_std_upper_body: float
    num_learning_epochs: int
    num_mini_batches: int
    clip_param: float
    gamma: float
    lam: float
    value_loss_coef: float
    entropy_coef: float
    actor_learning_rate: float
    actor_optimizer: dict
    critic_learning_rate: float
    critic_optimizer: dict
    max_grad_norm: float
    schedule: str
    desired_kl: float
    use_symmetry: bool
    symmetry_actor_coef: float
    symmetry_critic_coef: float
    num_steps_per_env: int
    save_interval: int
    load_optimizer: bool
    num_learning_iterations: int
    init_at_random_ep_len: bool
    max_actor_learning_rate: float | None
    min_actor_learning_rate: float | None
    max_critic_learning_rate: float | None
    min_critic_learning_rate: float | None
