import os
import cv2
import numpy as np
import re
import glob

# ================= 配置路径 =================
PROJECT_ROOT = "../../" 
GT_LOW_DIR = os.path.join(PROJECT_ROOT, "lol_dataset/eval15/low")
# GT_HIGH_DIR = os.path.join(PROJECT_ROOT, "lol_dataset/eval15/high")
SSR_DIR = os.path.join(PROJECT_ROOT, "results/SSR")
MSR_DIR = os.path.join(PROJECT_ROOT, "results/MSR")
RETINEX_DIR = os.path.join(PROJECT_ROOT, "results/Retinex-Net")

QUALITATIVE_OUT_DIR = os.path.join(PROJECT_ROOT, "results/qualitative_comparison")
QUANTITATIVE_OUT_FILE = os.path.join(PROJECT_ROOT, "results/quantitative_report.txt")

# LABELS = ["GT low", "GT high", "SSR", "MSR", "Retinex-Net"]
LABELS = ["GT low", "SSR", "MSR", "Retinex-Net"]

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def parse_metrics_from_filename(filename):
    name_no_ext = os.path.splitext(filename)[0]
    match = re.search(r'(\d+)-PSNR-([\d\.]+)-SSIM-([\d\.]+)', name_no_ext)
    
    if match:
        img_id = int(match.group(1))
        psnr = float(match.group(2))
        ssim_str = match.group(3)
        if ssim_str.endswith('.'):
            ssim_str = ssim_str[:-1]
            
        ssim = float(ssim_str)
        return img_id, psnr, ssim
        
    return None, 0.0, 0.0

def find_file_by_id(directory, target_id):
    if not os.path.exists(directory):
        return None
    
    files = os.listdir(directory)
    for f in files:
        if f.startswith(f"{target_id}.") or f.startswith(f"{target_id}-"):
            return os.path.join(directory, f)
    return None

def create_header_row(labels, width_per_col, height=60):
    total_width = width_per_col * len(labels)
    header_img = np.ones((height, total_width, 3), dtype=np.uint8) * 255
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.5
    thickness = 2
    color = (0, 0, 0) 
    
    for idx, label in enumerate(labels):
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
        center_x = idx * width_per_col + (width_per_col - text_w) // 2
        center_y = (height + text_h) // 2
        
        cv2.putText(header_img, label, (center_x, center_y), font, font_scale, color, thickness)
        
    return header_img

def run_qualitative_analysis():
    print("生成定性对比图...")
    ensure_dir(QUALITATIVE_OUT_DIR)
    
    gt_files = sorted(glob.glob(os.path.join(GT_LOW_DIR, "*.png")))

    all_rows = []

    universal_w = 0 
    
    gt_files.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))

    for gt_path in gt_files:
        basename = os.path.basename(gt_path)
        img_id = int(os.path.splitext(basename)[0])
        
        print(f"  正在处理行 ID: {img_id}...")
        
        paths = [
            gt_path,                                  # GT Low
            # find_file_by_id(GT_HIGH_DIR, img_id),     # GT High
            find_file_by_id(SSR_DIR, img_id),         # SSR
            find_file_by_id(MSR_DIR, img_id),         # MSR
            find_file_by_id(RETINEX_DIR, img_id)      # Retinex-Net
        ]
        
        row_images = []
        base_h, base_w = 0, 0 
        
        for idx, p in enumerate(paths):
            if p and os.path.exists(p):
                img = cv2.imread(p)
                if img is None:
                    print(f"    警告: 无法读取 {p}")
                    img = np.zeros((384, 384, 3), dtype=np.uint8)

                if idx == 0:
                    base_h, base_w = img.shape[:2]
                    if universal_w == 0: universal_w = base_w 
                else:
                    if base_h > 0 and img.shape[:2] != (base_h, base_w):
                        img = cv2.resize(img, (base_w, base_h))

                row_images.append(img)
            else:
                print(f"    缺失文件: {LABELS[idx]} ID {img_id}")
                if base_h == 0: base_h, base_w = 384, 384
                if universal_w == 0: universal_w = 384
                
                black_img = np.zeros((base_h, base_w, 3), dtype=np.uint8)
                row_images.append(black_img)

        row_combined = np.hstack(row_images)
        all_rows.append(row_combined)

    if not all_rows:
        print("未找到任何图片，无法生成结果。")
        return

    header_img = create_header_row(LABELS, width_per_col=universal_w, height=80)

    content_combined = np.vstack(all_rows)
    final_result = np.vstack([header_img, content_combined])

    save_name = "merged_qualitative_result.png"
    save_path = os.path.join(QUALITATIVE_OUT_DIR, save_name)
    cv2.imwrite(save_path, final_result)
    
    print(f"定性对比图已保存至: {save_path}\n")

def run_quantitative_analysis():
    print("计算定量指标...")
    
    methods = {
        "SSR": SSR_DIR,
        "MSR": MSR_DIR,
        "Retinex-Net": RETINEX_DIR
    }
    stats = {}
    
    for method_name, dir_path in methods.items():
        if not os.path.exists(dir_path):
            continue
            
        files = os.listdir(dir_path)
        for f in files:
            if not f.endswith(".png") and not f.endswith(".jpg"):
                continue
            
            img_id, psnr, ssim = parse_metrics_from_filename(f)
            
            if img_id is not None:
                if img_id not in stats:
                    stats[img_id] = {}
                stats[img_id][method_name] = (psnr, ssim)

    lines = []
    header = f"{'ID':<5} | {'SSR (PSNR/SSIM)':<20} | {'MSR (PSNR/SSIM)':<20} | {'Retinex-Net (PSNR/SSIM)':<25}"
    lines.append(header)
    lines.append("-" * len(header))
    
    sums = {m: {"psnr": 0.0, "ssim": 0.0, "count": 0} for m in methods}
    sorted_ids = sorted(stats.keys())
    
    for img_id in sorted_ids:
        row_str = f"{img_id:<5} | "
        for method in ["SSR", "MSR", "Retinex-Net"]:
            if method in stats[img_id]:
                p, s = stats[img_id][method]
                row_str += f"{p:.2f} / {s:.2f}".ljust(20) + " | "

                sums[method]["psnr"] += p
                sums[method]["ssim"] += s
                sums[method]["count"] += 1
            else:
                row_str += "N/A".ljust(20) + " | "
        lines.append(row_str)
    
    lines.append("-" * len(header))

    avg_str = f"{'AVG':<5} | "
    for method in ["SSR", "MSR", "Retinex-Net"]:
        count = sums[method]["count"]
        if count > 0:
            avg_p = sums[method]["psnr"] / count
            avg_s = sums[method]["ssim"] / count
            avg_str += f"{avg_p:.2f} / {avg_s:.2f}".ljust(20) + " | "
        else:
            avg_str += "N/A".ljust(20) + " | "
    lines.append(avg_str)

    result_text = "\n".join(lines)
    print(result_text)
    
    with open(QUANTITATIVE_OUT_FILE, "w", encoding='utf-8') as f:
        f.write(result_text)
    print(f"定量指标报告已保存至: {QUANTITATIVE_OUT_FILE}")

if __name__ == "__main__":
    if not os.path.exists(GT_LOW_DIR):
        print(f"找不到数据集路径 {GT_LOW_DIR}")
    else:
        run_qualitative_analysis()
        run_quantitative_analysis()