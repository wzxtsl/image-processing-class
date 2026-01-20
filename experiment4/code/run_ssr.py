import cv2
import numpy as np
import os
from metrics import calculate_psnr, calculate_ssim

SIGMA = 81 # 尺度因子选取在80到100之间
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOW_LIGHT_DIR = os.path.join(CURRENT_DIR, '../lol_dataset/eval15/low')
GT_DIR = os.path.join(CURRENT_DIR, '../lol_dataset/eval15/high')
RESULT_DIR = os.path.join(CURRENT_DIR, '../results/SSR')
 
def SSR_channel(img_channel, sigma):
    img_float = img_channel.astype(np.float64)
    img_processed = replaceZeroes(img_float) 
    l_blur = cv2.GaussianBlur(img_processed, (0, 0), sigma)
    l_blur = replaceZeroes(l_blur)
    log_img = cv2.log(img_processed)
    log_l_blur = cv2.log(l_blur)
    log_r = cv2.subtract(log_img, log_l_blur)
    max_val = np.max(log_r)
    min_val = np.min(log_r)
    log_r_normalized = (log_r - min_val) / (max_val - min_val) * 255.0
    
    return np.clip(log_r_normalized, 0, 255).astype(np.uint8)

def replaceZeroes(data):
    min_nonzero = min(data[np.nonzero(data)])
    data[data == 0] = min_nonzero
    return data
 
def ssr_process(image, size=SIGMA):
    b_channel, g_channel, r_channel = cv2.split(image)
    b_channel = SSR_channel(b_channel, size)
    g_channel = SSR_channel(g_channel, size)
    r_channel = SSR_channel(r_channel, size)
    result = cv2.merge([b_channel, g_channel, r_channel]) 
    return result

def main():
    if not os.path.exists(LOW_LIGHT_DIR):
        print(f"Low light image directory {LOW_LIGHT_DIR} does not exist.")
        return
    if not os.path.exists(GT_DIR):
        print(f"Ground truth image directory {GT_DIR} does not exist.")
        return
    if not os.path.exists(RESULT_DIR):
        os.makedirs(RESULT_DIR)

    files = [f for f in os.listdir(LOW_LIGHT_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    for file_name in files:
        low_path = os.path.join(LOW_LIGHT_DIR, file_name)
        gt_path = os.path.join(GT_DIR, file_name)
        
        img_low = cv2.imread(low_path, cv2.IMREAD_COLOR)
        img_gt = cv2.imread(gt_path)

        img_enhanced = ssr_process(img_low)

        metric_str = ""
        psnr_value = calculate_psnr(img_enhanced, img_gt)
        ssim_value = calculate_ssim(img_enhanced, img_gt)
        metric_str = f"-PSNR-{psnr_value:.2f}-SSIM-{ssim_value:.2f}"
        name_no_ext = os.path.splitext(file_name)[0]
        result_file_name = f"{name_no_ext}{metric_str}.png"
        result_path = os.path.join(RESULT_DIR, result_file_name)
        cv2.imwrite(result_path, img_enhanced)

    print("SSR processing completed!")
if __name__ == "__main__":
    main()