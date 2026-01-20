import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import KDTree
from scipy.linalg import solve
from skimage.metrics import structural_similarity as ssim

def generate_random_pixel_mask(image_shape, ratio):
    mask = np.ones(image_shape[:2], dtype=np.uint8) * 255
    height, width = image_shape[:2]
    num_pixels = height * width
    num_missing = int(num_pixels * ratio)
    indices = np.random.choice(num_pixels, num_missing, replace=False)
    mask.ravel()[indices] = 0

    return mask

def img_nearest_process(img, mask):
    img_nearest = img.copy()
    channels = cv2.split(img_nearest)
    restored_channels = []
    known_y, known_x = np.where(mask != 0)
    known_coords = np.argwhere(mask != 0)
    missing_y, missing_x = np.where(mask == 0)
    missing_coords = np.argwhere(mask == 0)
    tree = KDTree(known_coords)
    _, idx = tree.query(missing_coords)   
    for ch in channels:
        h, w = ch.shape
        known_values = ch[known_y, known_x]
        if len(missing_x) == 0:
            res_ch = ch.copy()
        else:
            res_ch = ch.copy()
            # nearest_val = griddata((known_x, known_y), known_values, (missing_x, missing_y), method='nearest')
            nearest_val = known_values[idx]
            nearest_val = np.nan_to_num(nearest_val, nan=0)
            res_ch[missing_y, missing_x] = nearest_val
        restored_channels.append(res_ch)
    restored_img = cv2.merge(restored_channels)
    return restored_img

def img_bilinear_process(img, mask):
    img_bilinear = img.copy()
    known_y, known_x = np.where(mask != 0)
    known_coords = np.argwhere(mask != 0)
    missing_y, missing_x = np.where(mask == 0)
    missing_coords = np.argwhere(mask == 0)
    channels = cv2.split(img_bilinear)
    restored_channels = []
    tree = KDTree(known_coords)
    dists, idxs = tree.query(missing_coords, k=4)
    weights = 1 / (dists + 1e-8)
    weights /= weights.sum(axis=1, keepdims=True)
    for ch in channels:
        h, w = ch.shape
        known_values = ch[known_y, known_x]

        if len(missing_x) == 0:
            res_ch = ch.copy()
        else:
            res_ch = ch.copy()
            # bilinear_val = griddata((known_x, known_y), known_values, (missing_x, missing_y), method='linear')
            neighbor_vals = known_values[idxs]
            bilinear_vals = np.sum(neighbor_vals * weights, axis=1)            
            bilinear_vals = np.nan_to_num(bilinear_vals, nan=0)
            bilinear_vals = np.clip(np.round(bilinear_vals), 0, 255).astype(np.uint8) # 进行四舍五入和截断操作
            res_ch[missing_y, missing_x] = bilinear_vals
        restored_channels.append(res_ch)
    img_bilinear = cv2.merge(restored_channels)
    return img_bilinear

def img_rbf_process(img, mask, neighbor_count=20, epsilon=10.0):
    img_rbf = img.copy()
    known_coords = np.argwhere(mask != 0)
    missing_coords = np.argwhere(mask == 0) 
    if len(missing_coords) == 0:
        return img_rbf
    tree = KDTree(known_coords)
    dists_global, idxs_global = tree.query(missing_coords, k=neighbor_count)
    channels = cv2.split(img_rbf)
    restored_channel_data = [ch.copy() for ch in channels]
    batch_size = 5000 
    num_missing = len(missing_coords)
    for start_idx in range(0, num_missing, batch_size):
        end_idx = min(start_idx + batch_size, num_missing)
        batch_len = end_idx - start_idx
        batch_neighbors_coords = known_coords[idxs_global[start_idx:end_idx]]
        diff = batch_neighbors_coords[:, :, np.newaxis, :] - batch_neighbors_coords[:, np.newaxis, :, :]
        dist_sq = np.sum(diff**2, axis=-1)
        dist_matrix = np.sqrt(dist_sq)
        A = np.exp(-dist_sq / (epsilon**2))
        eye_matrix = np.eye(neighbor_count) * 1e-3
        A += eye_matrix
        r_sq_target = dists_global[start_idx:end_idx]**2
        phi_r = np.exp(-r_sq_target / (epsilon**2))

        try:
            # w shape: (Batch, K)
            w_geo = np.linalg.solve(A, phi_r)
        except np.linalg.LinAlgError:
            # 如果出错，退化为平均权重
            w_geo = np.ones((batch_len, neighbor_count)) / neighbor_count
        
        for i, ch in enumerate(channels):
            flat_known = ch[known_coords[:, 0], known_coords[:, 1]]
            neighbor_vals = flat_known[idxs_global[start_idx:end_idx]]
            # 计算插值结果: sum(weights * values)
            interp_vals = np.sum(w_geo * neighbor_vals, axis=1)
            target_y = missing_coords[start_idx:end_idx, 0]
            target_x = missing_coords[start_idx:end_idx, 1]
            restored_channel_data[i][target_y, target_x] = interp_vals
    # 合并结果并截断
    for i in range(3):
        restored_channel_data[i] = np.clip(np.round(restored_channel_data[i]), 0, 255).astype(np.uint8)
        
    return cv2.merge(restored_channel_data)

def calculate_metrics(img_true, img_restored):
    ssim_value = ssim(img_true, img_restored, channel_axis=2)
    l2_value = np.linalg.norm(img_true.astype(np.float32) - img_restored.astype(np.float32))
    return ssim_value, l2_value

def plot_results(ratios, metrics, file_name, output_folder):
    methods = list(metrics.keys())
    
    # 1. 绘制并保存 SSIM 曲线
    plt.figure(figsize=(8, 6)) # 单张图的大小
    for method in methods:
        plt.plot(ratios, metrics[method]['ssim'], marker='o', label=method, markersize=4)
    plt.title(f'SSIM Comparison ({file_name})')
    plt.xlabel('Perturbation Ratio (%)')
    plt.ylabel('SSIM')
    plt.xticks(ratios, [f"{int(r*100)}" for r in ratios])
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    # 保存 SSIM 图片
    save_path_ssim = os.path.join(output_folder, f"{file_name}_ssim_comparison.jpg")
    plt.savefig(save_path_ssim, dpi=300)
    plt.close() # 关闭画布，防止重叠

    # 2. 绘制并保存 L2 Loss 曲线
    plt.figure(figsize=(8, 6)) # 单张图的大小
    for method in methods:
        plt.plot(ratios, metrics[method]['l2'], marker='x', label=method, markersize=4)
    plt.title(f'L2 Loss Comparison ({file_name})')
    plt.xlabel('Perturbation Ratio (%)')
    plt.ylabel('L2 Norm')
    plt.xticks(ratios, [f"{int(r*100)}" for r in ratios])
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()
    # 保存 L2 图片
    save_path_l2 = os.path.join(output_folder, f"{file_name}_l2_loss_comparison.jpg")
    plt.savefig(save_path_l2, dpi=300)
    plt.close() # 关闭画布

def img_process(img, file_name, output_folder_path):
    # 随机丢失比率
    ratios = np.arange(0.1, 1.0, 0.1)
    # 存储结果数据的容器
    results = {
        'Nearest': {'ssim': [], 'l2': []},
        'Bilinear': {'ssim': [], 'l2': []},
        'RBF': {'ssim': [], 'l2': []}
    }
    file_base = os.path.splitext(file_name)[0]        

    # 生成并保存mask
    for ratio in ratios:
        # ratio = 0.9
        mask = generate_random_pixel_mask(img.shape, ratio)
        # cv2.imwrite(os.path.join(output_folder_path, f"{file_base}_mask.jpg"), mask)
        img_masked = img.copy()
        img_masked[mask == 0] = 0

        # 最近邻
        res_nearest = img_nearest_process(img_masked, mask)
        s_n, l_n  = calculate_metrics(img, res_nearest)
        results['Nearest']['ssim'].append(s_n)
        results['Nearest']['l2'].append(l_n)

        # 双线性
        res_bilinear = img_bilinear_process(img_masked, mask)
        s_n, l_n  = calculate_metrics(img, res_bilinear)
        results['Bilinear']['ssim'].append(s_n)
        results['Bilinear']['l2'].append(l_n)

        # RBF
        res_rbf = img_rbf_process(img_masked, mask)
        s_n, l_n  = calculate_metrics(img, res_rbf)
        results['RBF']['ssim'].append(s_n)
        results['RBF']['l2'].append(l_n)

    plot_results(ratios, results, file_base, output_folder_path)

def main():
    input_folder_path = '/home/wzx/Image-processing-class/experiment2/photo'
    output_folder_path = '/home/wzx/Image-processing-class/experiment2/results'
    file_names = os.listdir(input_folder_path)
    for file_name in file_names:
        full_path = os.path.join(input_folder_path, file_name)
        img = cv2.imread(full_path)
        if img is not None:
            img_process(img, file_name,output_folder_path)
    
if __name__ == '__main__':
    main()