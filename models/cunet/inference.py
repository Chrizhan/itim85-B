import pickle
import torch
from pathlib import Path
from cunet_model import ConditionalUNet


class PenPlacementInference:

    def __init__(self, model_path=None, device=None):

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Resolve the model path relative to this file.
        if model_path is None:
            model_path = Path(__file__).resolve().parent / "model.pkl"
        else:
            model_path = Path(model_path).resolve()

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found: {model_path}"
            )

        print(f"Loading ConditionalUNet from: {model_path}")
        print(f"Using device: {self.device}")

        # Only load trusted pickle files.
        with open(model_path, "rb") as f:
            self.bundle = pickle.load(f)

        required = ["config", "model_state_dict", "diffusion"]

        for key in required:
            if key not in self.bundle:
                raise KeyError(
                    f"Missing required bundle key: {key}"
                )

        config = self.bundle["config"]

        self.timesteps = config["timesteps"]
        self.image_size = config["image_size"]

        self.model = ConditionalUNet(
            condition_channels=config["condition_channels"],
            target_channels=config["target_channels"],
            base_channels=config["model_channels"]
        ).to(self.device)

        self.model.load_state_dict(
            self.bundle["model_state_dict"],
            strict=True
        )

        self.model.eval()

        diffusion = self.bundle["diffusion"]

        self.betas = diffusion["betas"].to(self.device)
        self.alphas = diffusion["alphas"].to(self.device)
        self.alpha_bars = diffusion["alpha_bars"].to(self.device)

        self.alpha_bars_prev = torch.cat([
            torch.ones(1, device=self.device),
            self.alpha_bars[:-1]
        ])

        self.posterior_variance = (
            self.betas
            * (1.0 - self.alpha_bars_prev)
            / (1.0 - self.alpha_bars)
        )

        print("ConditionalUNet loaded successfully.")
        print(f"Image size: {self.image_size}")
        print(f"Timesteps: {self.timesteps}")

    @torch.no_grad()
    def predict_mask(self, condition):

        if condition.ndim != 4:
            raise ValueError("Condition must have shape [B, 7, H, W].")

        if condition.shape[1] != 7:
            raise ValueError("Condition must contain exactly 7 channels.")

        if condition.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError("Condition must be 512 x 512.")

        condition = condition.to(self.device).float()

        batch_size = condition.shape[0]

        # Start from Gaussian noise.
        x = torch.randn(
            batch_size,
            1,
            self.image_size,
            self.image_size,
            device=self.device
        )

        # Reverse diffusion.
        for t in reversed(range(self.timesteps)):

            t_batch = torch.full(
                (batch_size,),
                t,
                device=self.device,
                dtype=torch.long
            )

            beta_t = self.betas[t]
            alpha_t = self.alphas[t]
            alpha_bar_t = self.alpha_bars[t]

            predicted_noise = self.model(
                x,
                condition,
                t_batch
            )

            x = (1.0 / torch.sqrt(alpha_t)) * (
                x
                - (beta_t / torch.sqrt(1.0 - alpha_bar_t))
                * predicted_noise
            )

            if t > 0:
                noise = torch.randn_like(x)

                x = x + torch.sqrt(
                    self.posterior_variance[t]
                ) * noise

        # Convert predicted mask from [-1, 1] to [0, 1].
        return ((x + 1.0) / 2.0).clamp(0.0, 1.0)
