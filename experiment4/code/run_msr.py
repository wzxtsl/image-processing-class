import cv2
import numpy as np
import os
from metrics import calculate_psnr, calculate_ssim

SIGMA = 3 # 尺度因子选取在80到100之间
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOW_LIGHT_DIR = os.path.join(CURRENT_DIR, '../lol_dataset/eval15/low')
GT_DIR = os.path.join(CURRENT_DIR, '../lol_dataset/eval15/high')
RESULT_DIR = os.path.join(CURRENT_DIR, '../results/MSR')
 
# def MSR_channel(img, scales, weights):
#     scales_size = len(scales)
#     h, w = img.shape[:2]
#     log_R = np.zeros((h, w), dtype=np.float32)
 
#     for i in range(scales_size):
#         img = replaceZeroes(img)
#         L_blur = cv2.GaussianBlur(img, (scales[i], scales[i]), 0)
#         L_blur = replaceZeroes(L_blur)
#         dst_Img = cv2.log(img / 255.0)
#         dst_Lblur = cv2.log(L_blur / 255.0)
#         dst_Ixl = cv2.multiply(dst_Img, dst_Lblur)
#         log_R += weights[i] * cv2.subtract(dst_Img, dst_Ixl)
 
#     dst_R = cv2.normalize(log_R, None, 0, 255, cv2.NORM_MINMAX)
#     log_uint8 = cv2.convertScaleAbs(dst_R)
#     return log_uint8

def replaceZeroes(data):
    min_nonzero = min(data[np.nonzero(data)])
    data[data == 0] = min_nonzero
    return data

def MSR_channel(img_channel, sigmas, weights):
    msr_result = np.zeros_like(img_channel, dtype=np.float32)
    for sigma, weight in zip(sigmas, weights):
        img_float = img_channel.astype(np.float64)
        img_processed = replaceZeroes(img_float)
        l_blur = cv2.GaussianBlur(img_processed, (0, 0), sigma)
        l_blur = replaceZeroes(l_blur)

        log_img = cv2.log(img_processed)
        log_l_blur = cv2.log(l_blur)
        log_r = cv2.subtract(log_img, log_l_blur)

        msr_result += weight * log_r
    max_val = np.max(msr_result)
    min_val = np.min(msr_result)
    msr_normalized = (msr_result - min_val) / (max_val - min_val) * 255.0
    
    return np.clip(msr_normalized, 0, 255).astype(np.uint8)

def msr_process(image, sigmas=[31,91,171], weights=[1/3,1/3,1/3]):
    b_channel, g_channel, r_channel = cv2.split(image)
    b_channel = MSR_channel(b_channel, sigmas, weights)
    g_channel = MSR_channel(g_channel, sigmas, weights)
    r_channel = MSR_channel(r_channel, sigmas, weights)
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

        img_enhanced = msr_process(img_low)

        metric_str = ""
        psnr_value = calculate_psnr(img_enhanced, img_gt)
        ssim_value = calculate_ssim(img_enhanced, img_gt)
        metric_str = f"-PSNR-{psnr_value:.2f}-SSIM-{ssim_value:.2f}"
        name_no_ext = os.path.splitext(file_name)[0]
        result_file_name = f"{name_no_ext}{metric_str}.png"
        result_path = os.path.join(RESULT_DIR, result_file_name)
        cv2.imwrite(result_path, img_enhanced)

    print("MSR processing completed!")
if __name__ == "__main__":
    main()