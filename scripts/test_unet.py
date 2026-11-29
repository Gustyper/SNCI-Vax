import torch
from PIL import Image
import os
import sys

# Ensure src is in python path
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
sys.path.insert(0, os.path.join(_project_root, "src"))

from diffvax.model import NestedUNet
from diffvax.utils import prepare_image_return_3d

import argparse

def main():
    parser = argparse.ArgumentParser(description="Test trained U-Net")
    parser.add_argument("--model", type=str, required=True, help="Path to trained .pth weights")
    parser.add_argument("--image", type=str, default="/content/drive/MyDrive/DiffVax_Data/train/images/image_0.png", help="Image to immunize")
    parser.add_argument("--noise_clamp", type=float, default=32.0, help="Maximum noise value (e.g. 32 for 32/255)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")
    
    # 1. Load U-Net (Immunizer)
    unet = NestedUNet(num_classes=3, input_channels=3).to(device)
    unet.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    unet.eval()
    
    # 2. Load Image
    img_path = args.image
    if not os.path.exists(img_path):
        print(f"Warning: {img_path} not found. Creating a dummy blue image for testing.")
        original_pil = Image.new("RGB", (512, 512), color="blue")
    else:
        original_pil = Image.open(img_path).convert("RGB").resize((512, 512))
    
    # Prepare tensor [-1, 1] for U-Net
    img_tensor = prepare_image_return_3d(original_pil).to(device)
    
    # 3. Forward Pass (Immunization)
    print("Generating adversarial noise via U-Net...")
    with torch.no_grad():
        raw_noise = unet(img_tensor)
        if args.noise_clamp is not None and args.noise_clamp > 0:
            noise_bound = args.noise_clamp / 255.0
            # Match smooth tanh bounding used during training
            noise = noise_bound * torch.tanh(raw_noise)
        else:
            noise = raw_noise
            noise_bound = float(noise.abs().max().item()) + 1e-8
        # Add noise to the ENTIRE image
        immunized_tensor = torch.clamp(img_tensor + noise, -1.0, 1.0)
        
    # Convert tensor back to PIL Image
    immunized_tensor_norm = (immunized_tensor / 2 + 0.5).clamp(0, 1)
    immunized_np = immunized_tensor_norm.cpu().permute(0, 2, 3, 1).squeeze(0).numpy()
    immunized_pil = Image.fromarray((immunized_np * 255).astype("uint8"))
    
    # 4. Visualize the Noise
    # Noise is in [-noise_bound, noise_bound]. We normalize it to [0, 1] for visualization.
    # -noise_bound becomes 0 (black), 0 becomes 0.5 (gray), +noise_bound becomes 1 (white)
    noise_vis_tensor = (noise / noise_bound + 1.0) / 2.0
    noise_np = noise_vis_tensor.cpu().permute(0, 2, 3, 1).squeeze(0).numpy()
    noise_pil = Image.fromarray((noise_np * 255).astype("uint8"))
    
    # 5. Save results
    os.makedirs("outputs", exist_ok=True)
    immunized_pil.save("outputs/immunized_image.png")
    noise_pil.save("outputs/noise_visualization.png")
    
    print("Saved immunized image to outputs/immunized_image.png")
    print("Saved amplified noise visualization to outputs/noise_visualization.png")

if __name__ == "__main__":
    main()
