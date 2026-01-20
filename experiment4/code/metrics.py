import numpy as np
from skimage.metrics import structural_similarity as ssim

def calculate_psnr(img1, img2):
    if img1.shape != img2.shape:
        raise ValueError("Images must have the same shape")

    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    
    pixel_max = 255.0
    # 原文公式里的2提到前面方便计算
    return 20 * np.log10(pixel_max / np.sqrt(mse))

def calculate_ssim(img1, img2):
    if img1.shape != img2.shape:
        raise ValueError("Images must have the same shape")

    is_multichannel = (img1.ndim == 3)
    
    if is_multichannel:
        return ssim(img1, img2, channel_axis=2, data_range=255)
    else:
        return ssim(img1, img2, data_range=255)