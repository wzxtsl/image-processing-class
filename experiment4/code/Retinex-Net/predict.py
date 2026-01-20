import os
import torch
import cv2
import numpy as np
from torch.utils.data import DataLoader
from model import RetinexNet
from data_loader import LOLDataset
from metrics import calculate_psnr, calculate_ssim 

PROJECT_ROOT = '../../'
DATASET_DIR = os.path.join(PROJECT_ROOT, 'lol_dataset')
RESULT_DIR = os.path.join(PROJECT_ROOT, 'results', 'Retinex-Net')
MODEL_PATH = './checkpoints/retinex_model.pth'

def predict_and_evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(RESULT_DIR, exist_ok=True)

    test_dataset = LOLDataset(DATASET_DIR, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = RetinexNet().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("Model loaded successfully.")
    else:
        print("Error: Model checkpoint not found. Please train first.")
        return

    model.eval()
    
    print("WZX Starting evaluation")
    
    with torch.no_grad():
        for low_tensor, high_tensor, img_id in test_loader:
            low_tensor = low_tensor.to(device)

            enhanced_tensor, _, _, _ = model(low_tensor)

            enhanced_img = enhanced_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            enhanced_img = np.clip(enhanced_img * 255.0, 0, 255).astype(np.uint8)

            gt_img = high_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
            gt_img = np.clip(gt_img * 255.0, 0, 255).astype(np.uint8)
            
            try:
                psnr_val = calculate_psnr(enhanced_img, gt_img)
                ssim_val = calculate_ssim(enhanced_img, gt_img)
            except Exception as e:
                print(f"Metric calculation error for image {img_id}: {e}")
                psnr_val = 0.0
                ssim_val = 0.0

            img_id_str = img_id[0]
            save_name = f"{img_id_str}-PSNR-{psnr_val:.2f}-SSIM-{ssim_val:.2f}.png"
            save_path = os.path.join(RESULT_DIR, save_name)

            enhanced_bgr = cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(save_path, enhanced_bgr)
            
            print(f"Processed {img_id_str}: PSNR={psnr_val:.2f}, SSIM={ssim_val:.2f} -> Saved to {save_path}")

    print(f"All results saved in {RESULT_DIR}")

if __name__ == '__main__':
    predict_and_evaluate()