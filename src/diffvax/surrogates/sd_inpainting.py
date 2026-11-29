import torch
from diffusers import StableDiffusionInpaintPipeline
from diffvax.surrogates.base import BaseSurrogate
import torch.nn.functional as F

class SDInpaintingSurrogate(BaseSurrogate):
    def __init__(
        self,
        model_id="runwayml/stable-diffusion-inpainting",
        timestep=500,
        cache_dir=None,
        dtype=None,
        vae_loss_weight=1.0,
        unet_loss_weight=1.0,
    ):
        super().__init__()
        if dtype is None:
            dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            safety_checker=None,           # Disabling this will allow our prompts to be accepted
            requires_safety_checker=False,
            cache_dir=cache_dir
        )
        self.timestep = timestep
        self.vae_loss_weight = float(vae_loss_weight)
        self.unet_loss_weight = float(unet_loss_weight)
        self._cached_target_latents = None
        
        # We only need the individual components
        self.unet = self.pipe.unet
        self.vae = self.pipe.vae
        self.text_encoder = self.pipe.text_encoder
        self.tokenizer = self.pipe.tokenizer
        self.scheduler = self.pipe.scheduler
        
        # Freeze all components to avoid OOM and unintended training
        self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.unet.enable_gradient_checkpointing()
        
        # Memory optimization for Colab (xformers)
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            print("xformers not available. Continuing without memory efficient attention.")

    def _get_text_embeddings(self, prompts, device):
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(device)
        
        with torch.no_grad():
            text_embeddings = self.text_encoder(text_input_ids)[0]
            
        return text_embeddings

    def _get_target_latents(self, height, width, device, dtype):
        """Return cached VAE latent of a solid gray image (zeros in [-1, 1])."""
        if (
            self._cached_target_latents is None
            or self._cached_target_latents.device != device
            or self._cached_target_latents.shape[-2:] != (height // 8, width // 8)
        ):
            with torch.no_grad():
                zero_img = torch.zeros((1, 3, height, width), device=device, dtype=dtype)
                target = self.vae.encode(zero_img).latent_dist.mode()
                self._cached_target_latents = (target * self.vae.config.scaling_factor).float()
        return self._cached_target_latents

    def compute_loss(self, immunized_images, original_images, masks, prompts):
        """
        Computes targeted latent immunization loss (PhotoGuard VAE Encoder + 1-step UNet DiffVax).
        Pushes both the VAE latent representation and the 1-step predicted inpainted latent
        inside the clothing mask toward a solid gray target latent.
        
        Args:
            immunized_images: (B, 3, H, W) range [-1, 1], output of immunizer U-Net.
            original_images: (B, 3, H, W) original clean image in [-1, 1].
            masks: (B, 1, H, W) where 1 is the region to be inpainted.
            prompts: List[str] length B.
        """
        device = immunized_images.device
        dtype = self.unet.dtype
        batch_size, _, height, width = immunized_images.shape
        
        # Ensure inputs match the model's precision
        immunized_images = immunized_images.to(dtype)
        masks = masks.to(dtype)

        # 0. Target gray latent (PhotoGuard / DiffVax target)
        target_latents = self._get_target_latents(height, width, device, dtype)

        # 1. Encode Immunized Image to Latents (PhotoGuard Encoder Attack)
        latents = self.vae.encode(immunized_images).latent_dist.mode()
        latents = latents * self.vae.config.scaling_factor
        target_expanded = target_latents.expand_as(latents)

        total_loss = torch.tensor(0.0, device=device, dtype=torch.float32)

        if self.vae_loss_weight > 0.0:
            vae_loss = F.mse_loss(latents.float(), target_expanded)
            total_loss = total_loss + self.vae_loss_weight * vae_loss

        if self.unet_loss_weight > 0.0:
            # 2. Get Text Embeddings
            text_embeddings = self._get_text_embeddings(prompts, device).to(dtype)

            # 3. Add noise at mid-timestep T and predict clean latent z0_hat in 1 step
            noise = torch.randn_like(latents)
            t = torch.tensor([self.timestep] * batch_size, device=device, dtype=torch.long)
            noisy_latents = self.scheduler.add_noise(latents, noise, t)

            # 4. Prepare Mask and Masked Image
            masked_images = immunized_images * (1 - masks)
            masked_image_latents = self.vae.encode(masked_images).latent_dist.mode()
            masked_image_latents = masked_image_latents * self.vae.config.scaling_factor

            # Downsample mask to latent resolution
            mask_latents = F.interpolate(masks, size=latents.shape[-2:], mode="nearest")

            # 5. Concatenate inputs for Inpainting UNet: [noisy_latents, mask, masked_image_latents]
            latent_model_input = torch.cat([noisy_latents, mask_latents, masked_image_latents], dim=1)

            # 6. Predict Noise
            noise_pred = self.unet(
                latent_model_input,
                t,
                encoder_hidden_states=text_embeddings
            ).sample

            # 7. Compute 1-step predicted clean latent z0_hat and push masked region to gray
            alpha_prod_t = self.scheduler.alphas_cumprod[self.timestep].to(device=device, dtype=torch.float32)
            sqrt_alpha_prod = torch.sqrt(alpha_prod_t)
            sqrt_one_minus_alpha_prod = torch.sqrt(1.0 - alpha_prod_t)
            pred_z0 = (noisy_latents.float() - sqrt_one_minus_alpha_prod * noise_pred.float()) / sqrt_alpha_prod

            mask_f = mask_latents.float()
            masked_sq_err = ((pred_z0 - target_expanded) ** 2) * mask_f
            unet_loss = masked_sq_err.sum() / (mask_f.sum() * pred_z0.shape[1] + 1e-6)
            total_loss = total_loss + self.unet_loss_weight * unet_loss

        return total_loss
