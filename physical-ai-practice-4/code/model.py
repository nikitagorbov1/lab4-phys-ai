"""BC-модель (CNN + MLP) и RL-политика (MLP) для PandaPickCube."""

import torch
import torch.nn as nn
import timm



class BCPolicy(nn.Module):

    def __init__(
        self,
        action_dim=8,
        encoder_name="resnet18",
        proprio_dim=16,
        use_image=True,
        use_proprio=False,
        proprio_mean=None,
        proprio_std=None,
        proprio_encoder_type="mlp",
    ):
        super().__init__()

        if not use_image and not use_proprio:
            raise ValueError("Необходима хотя бы одна модальность")

        if proprio_encoder_type not in {"mlp", "identity"}:
            raise ValueError("Неизвестный proprio_encoder_type")

        self.use_image = use_image
        self.use_proprio = use_proprio
        self.proprio_encoder_type = proprio_encoder_type

        feat_dim = 0

        # Визуальная ветка
        if use_image:
            self.encoder = timm.create_model(
                encoder_name,
                pretrained=True,
                num_classes=0
            )

            feat_dim += self.encoder.num_features

        # Проприоцептивная ветка
        if use_proprio:

            if proprio_mean is None:
                proprio_mean = torch.zeros(proprio_dim)

            if proprio_std is None:
                proprio_std = torch.ones(proprio_dim)

            self.register_buffer(
                "proprio_mean",
                torch.as_tensor(proprio_mean, dtype=torch.float32)
            )

            self.register_buffer(
                "proprio_std",
                torch.as_tensor(proprio_std, dtype=torch.float32)
            )

            if proprio_encoder_type == "mlp":
                self.proprio_encoder = nn.Sequential(
                    nn.Linear(proprio_dim, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU()
                )

                feat_dim += 64

            else:
                self.proprio_encoder = nn.Identity()
                feat_dim += proprio_dim

        # Общий декодер
        self.decoder = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh()
        )

    def forward(self, obs=None, proprio=None):

        parts = []

        if self.use_image:

            if obs is None:
                raise ValueError("Отсутствует изображение")

            if obs.ndim == 3:
                obs = obs.unsqueeze(0)

            if obs.ndim != 4 or obs.shape[1] != 3:
                raise ValueError("Ожидается изображение BCHW")

            parts.append(self.encoder(obs))

        if self.use_proprio:

            if proprio is None:
                raise ValueError("Отсутствует проприоцепция")

            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)

            if (
                proprio.ndim != 2
                or proprio.shape[-1] != self.proprio_mean.numel()
            ):
                raise ValueError("Неверная размерность проприо")

            p = (
                (proprio - self.proprio_mean)
                / (self.proprio_std + 1e-6)
            )

            parts.append(self.proprio_encoder(p))

        z = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

        return self.decoder(z)


class RLPolicy(nn.Module):
    """MLP-политика для privileged state → action."""

    def __init__(self, state_dim: int = 29, action_dim: int = 8,
                 hidden_dims: tuple = (512, 256, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(in_dim, h), nn.ELU()])
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)
