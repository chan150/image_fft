# Image FFT Visualization

This project visualizes the 2D Fast Fourier Transform (FFT) of the classic "Lena" test image. It includes color support, Inverse FFT (IFFT) reconstruction, and multi-scale frequency analysis.

## Features

- **Color FFT**: Processes RGB channels independently.
- **Reconstruction**:
    - **Full IFFT**: Demonstrates perfect reconstruction from frequency data.
    - **Magnitude Only**: Shows reconstruction with zero phase information.
    - **Phase Only**: Shows reconstruction with constant magnitude, highlighting the structural importance of phase.
- **Multi-Scale Analysis**: Compares the frequency spectra of the original image with 2x and 4x downsampled versions.
- **Automated Setup**: Downloads the Lena image automatically.

## Results

The script generates `fft_multiscale_result.png` which contains:
1. Original Color Image
2. Reconstructed (Full IFFT)
3. Magnitude Spectrum (Original Scale)
4. Magnitude-only Reconstruction
5. Phase-only Reconstruction
6. Magnitude Spectrum (2x Smaller)
7. Phase Spectrum (Original Scale)
8. 1/4 Scale Reference Image
9. Magnitude Spectrum (4x Smaller)

## Requirements

- Python 3.x
- numpy
- matplotlib
- requests
- Pillow

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## License

MIT
