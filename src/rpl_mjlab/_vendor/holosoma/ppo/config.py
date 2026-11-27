"""Configuration types used by the pinned RPL policy modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class LayerConfig:
    """Configuration for neural network layer settings."""

    hidden_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    """List of hidden layer dimensions."""

    activation: str = "ELU"
    """Activation function name."""

    dropout_prob: float = 0.0
    """Dropout probability."""

    use_layer_norm: bool = False
    """Whether to use layer normalization."""

    encoder_activation: str = "ELU"
    """Activation function name for encoder layers."""

    encoder_output_dim: int | None = None
    """Output dimension for encoder. Only used for encoder modules."""

    encoder_hidden_dims: List[int] | None = None
    """Hidden dimensions for encoder. Only used for encoder modules."""

    encoder_input_name: str = ""
    """Input name for encoder. Only used for encoder modules."""

    input_channels: int = 1
    """Number of input channels. Only used for CNN modules."""

    input_height: int = 1
    """Height of input feature maps. Only used for CNN modules."""

    input_width: int = 1
    """Width of input feature maps. Only used for CNN modules."""

    hidden_channels: tuple[int, ...] | None = None
    """Hidden channel dimensions. Only used for CNN modules."""

    kernel_size: int | tuple[int, ...] = 3
    """Kernel size for convolutions. Only used for CNN modules."""

    stride: int | tuple[int, ...] = 1
    """Stride for convolutions. Only used for CNN modules."""

    padding: str | int | tuple[str | int, ...] = "same"
    """Padding mode for convolutions. Only used for CNN modules."""

    module_input_name: tuple[str, ...] = ()
    """Input names for module. Only used for encoder modules."""

    # --- VisionTransformerEncoder fields ---

    embed_dim: int = 64
    """Embedding dimension for VisionTransformerEncoder."""

    num_heads: int = 4
    """Number of attention heads."""

    num_blocks: int = 1
    """Number of transformer blocks."""

    attention_type: str = "cross"
    """Attention type: 'self' or 'cross'."""

    use_ffn: bool = True
    """Whether to use feed-forward network in transformer blocks."""

    ffn_hidden_dim: int | None = None
    """Hidden dimension for FFN. None defaults to embed_dim * 4."""

    use_pos_encoding: bool = True
    """Whether to use learnable positional encodings."""

    use_final_ln: bool = False
    """Whether to apply final layer norm after transformer blocks."""

    aggregation_method: str = "last"
    """History aggregation: 'last', 'mean', 'max', or 'attention'."""

    # --- Multi-camera & vision mask fields ---

    num_cameras: int = 1
    """Number of camera views. >1 creates per-camera CNN branches."""

    use_vision_mask: bool = False
    """Enable velocity-conditioned masking of per-camera features."""

    vision_mask_input_name: str = ""
    """Observation key providing the velocity command for vision masking (e.g. 'command_lin_vel_obs')."""

    vision_mask_k: float = 4.0
    """Sigmoid steepness for vision mask."""

    vision_mask_v_th: float = 0.2
    """Velocity threshold for vision mask."""

    vision_mask_hard_cutoff: float = 0.0
    """Zero out camera scales below this value (0 = disabled)."""

    vision_tokens: str = "spatial"
    """Token layout of the multi-camera CNN tokeniser fed to the VisionTransformerEncoder.

    ``"spatial"``: one token per spatial cell (per camera), features = CNN output channels.
    ``"channel"``: one token per CNN output channel, features = spatial cells of all cameras
    concatenated (FAR-FALCON-Terrains layout; vision pos-encoding is ``[1, C_out, D]``).
    """

    independent_camera_init: bool = False
    """Initialise each camera's CNN branch independently (FAR-FALCON-Terrains).

    ``False`` deep-copies the first branch, so all cameras start from identical weights.
    """

    # --- Terrain MoE fields ---

    terrain_proportions: List[float] = field(default_factory=list)
    """Per-terrain-type proportions used to select which experts to instantiate in a MoE actor.
    Only terrain indices with a strictly positive proportion become experts.
    Used only by ``MoE*`` module types."""

    terrain_types: List[str] = field(default_factory=list)
    """Human-readable terrain type names indexed alongside ``terrain_proportions``.
    Used for loading per-terrain expert checkpoints and per-terrain loss logging."""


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
    log_raw_episode: bool = False
