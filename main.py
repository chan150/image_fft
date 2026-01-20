import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import requests
from io import BytesIO
import os

def download_lena():
    # Using a known reliable URL for Lena image
    url = "https://upload.wikimedia.org/wikipedia/en/7/7d/Lenna_%28test_image%29.png"
    print(f"Downloading Lena image from {url}...")
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
        # Disable certificate verification for common local issues, though headers usually suffice
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content))
        img.save("lena.png")
        print("Lena image downloaded saved as lena.png")
        return img
    except Exception as e:
        print(f"Failed to download image: {e}")
        # Fallback: create a dummy image if download fails for some reason
        print("Creating a dummy image as fallback...")
        img = Image.fromarray(np.uint8(np.random.rand(512, 512, 3) * 255))
        img.save("lena.png")
        return img

def get_fft_magnitude(channel_data):
    f = np.fft.fft2(channel_data)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    return 20 * np.log(magnitude + 1)

def process_channel_fft(channel_data):
    # 2D FFT
    f = np.fft.fft2(channel_data)
    fshift = np.fft.fftshift(f)
    
    # 1. Full Reconstruction (IFFT)
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    
    # 2. Magnitude Only Reconstruction
    magnitude = np.abs(fshift)
    f_magnitude_only = magnitude * np.exp(1j * 0) # Phase is set to 0
    f_mag_ishift = np.fft.ifftshift(f_magnitude_only)
    img_mag_only = np.fft.ifft2(f_mag_ishift)
    img_mag_only = np.abs(img_mag_only)
    
    # 3. Phase Only Reconstruction
    phase = np.angle(fshift)
    # Use a constant magnitude (1)
    f_phase_only = 1 * np.exp(1j * phase)
    f_phase_ishift = np.fft.ifftshift(f_phase_only)
    img_phase_only = np.fft.ifft2(f_phase_ishift)
    img_phase_only = np.abs(img_phase_only)
    
    # Magnitude Spectrum for visualization
    magnitude_spectrum = 20 * np.log(magnitude + 1)
    # Phase Spectrum for visualization
    phase_spectrum = phase
    
    # Normalize results to [0, 255] for image display
    def normalize(img):
        img_min = img.min()
        img_max = img.max()
        if img_max == img_min:
            return np.zeros_like(img, dtype=np.uint8)
        img = (img - img_min) / (img_max - img_min + 1e-8) * 255
        return img.astype(np.uint8)

    return (
        normalize(img_back),
        normalize(img_mag_only),
        normalize(img_phase_only),
        magnitude_spectrum,
        phase_spectrum
    )

def main():
    if not os.path.exists("lena.png"):
        img = download_lena()
    else:
        print("Using existing lena.png")
        img = Image.open("lena.png")
    
    # Ensure it's RGB
    img_rgb = img.convert('RGB')
    width, height = img_rgb.size
    img_np = np.array(img_rgb)
    
    # Downsample
    img_2x = img_rgb.resize((width // 2, height // 2), Image.Resampling.LANCZOS)
    img_4x = img_rgb.resize((width // 4, height // 4), Image.Resampling.LANCZOS)
    
    img_np_2x = np.array(img_2x)
    img_np_4x = np.array(img_4x)
    
    # Process original image for reconstructions
    channels = 3
    res_back = np.zeros_like(img_np)
    res_mag_only = np.zeros_like(img_np)
    res_phase_only = np.zeros_like(img_np)
    vis_magnitude = None
    vis_phase = None
    
    for i in range(channels):
        back, mag_only, phase_only, mag_spec, phase_spec = process_channel_fft(img_np[:, :, i])
        res_back[:, :, i] = back
        res_mag_only[:, :, i] = mag_only
        res_phase_only[:, :, i] = phase_only
        if i == 0:
            vis_magnitude = mag_spec
            vis_phase = phase_spec

    # Process downsampled images (take first channel for magnitude spectrum)
    vis_magnitude_2x = get_fft_magnitude(img_np_2x[:, :, 0])
    vis_magnitude_4x = get_fft_magnitude(img_np_4x[:, :, 0])
            
    # Visualization (3 rows, 3 columns)
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    
    # Row 0: Original, Reconstructed, 1/2 Magnitude
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title('Original Color Image')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(res_back)
    axes[0, 1].set_title('Reconstructed (IFFT)')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(vis_magnitude, cmap='gray')
    axes[0, 2].set_title('Magnitude (Full Image - Red)')
    axes[0, 2].axis('off')
    
    # Row 1: Mag Only, Phase Only, 1/2 Image Mag
    axes[1, 0].imshow(res_mag_only)
    axes[1, 0].set_title('Reconstructed (Mag Only)')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(res_phase_only)
    axes[1, 1].set_title('Reconstructed (Phase Only)')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(vis_magnitude_2x, cmap='gray')
    axes[1, 2].set_title('Magnitude (1/2 Scale - Red)')
    axes[1, 2].axis('off')
    
    # Row 2: Phase Spec, Blank, 1/4 Image Mag
    axes[2, 0].imshow(vis_phase, cmap='gray')
    axes[2, 0].set_title('Phase (Full Image - Red)')
    axes[2, 0].axis('off')

    # Show 1/2 and 1/4 images for reference in the middle
    # (Optional: create a combined subplot or just leave one empty)
    axes[2, 1].imshow(img_np_4x)
    axes[2, 1].set_title('1/4 Scale Image')
    axes[2, 1].axis('off')
    
    axes[2, 2].imshow(vis_magnitude_4x, cmap='gray')
    axes[2, 2].set_title('Magnitude (1/4 Scale - Red)')
    axes[2, 2].axis('off')
    
    plt.tight_layout()
    output_file = 'fft_multiscale_result.png'
    plt.savefig(output_file)
    print(f"Multi-scale visualization saved as {output_file}")
    
    try:
        plt.show()
    except Exception:
        print("Could not display plot window, result saved to file.")

if __name__ == "__main__":
    main()
