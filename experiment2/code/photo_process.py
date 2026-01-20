import os
import cv2
import numpy as np
from scipy.spatial import KDTree
from scipy.linalg import solve

def generate_random_line_mask(image_shape, line_count=5, line_thickness=3):
    mask = np.ones(image_shape[:2], dtype=np.uint8) * 255  # Start with a white mask
    height, width = image_shape[:2]

    for _ in range(line_count):
        x1 = np.random.randint(0, width)
        y1 = np.random.randint(0, height)
        x2 = np.random.randint(0, width)
        y2 = np.random.randint(0, height)
        cv2.line(mask, (x1, y1), (x2, y2), color=0, thickness=line_thickness)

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
    img_bilnear = img.copy()
    known_y, known_x = np.where(mask != 0)
    known_coords = np.argwhere(mask != 0)
    missing_y, missing_x = np.where(mask == 0)
    missing_coords = np.argwhere(mask == 0)
    channels = cv2.split(img_bilnear)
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
    known_y, known_x = np.where(mask != 0)
    known_coords = np.argwhere(mask != 0)
    missing_y, missing_x = np.where(mask == 0)
    missing_coords = np.argwhere(mask == 0)
    channels = cv2.split(img_rbf)
    restored_channels = []
    tree = KDTree(known_coords)
    dists, idxs = tree.query(missing_coords, k=neighbor_count) # 这里选择取20个点来进行构建
    # 定义径向基函数
    def rbf_gaussian(dist, eps):
        return np.exp(-(dist / eps) ** 2)
    for ch in channels:
        h, w = ch.shape
        known_values = ch[known_y, known_x]

        if len(missing_x) == 0:
            res_ch = ch.copy()
        else:
            restored_vals = np.zeros(len(missing_coords))
            for i in range(len(missing_coords)):
                local_known_coords = known_coords[idxs[i]]
                local_known_values = known_values[idxs[i]]
                d_vec = local_known_coords[:, np.newaxis, :] - local_known_coords[np.newaxis, :, :]
                dist_matrix = np.sqrt(np.sum(d_vec**2, axis=-1))
                A = rbf_gaussian(dist_matrix, epsilon)  # 使用径向基函数
                B = local_known_values
                # 加上一个极小的正则化项防止矩阵奇异
                try:
                    w = solve(A + 1e-6 * np.eye(neighbor_count), B, assume_a='sym')
                except np.linalg.LinAlgError:
                    # 如果矩阵奇异，退化为平均值
                    w = np.ones(neighbor_count) / neighbor_count
                r = dists[i]
                phi_r = rbf_gaussian(r, epsilon)
                interp_val = np.dot(w, phi_r)
                restored_vals[i] = interp_val
            restored_vals = np.clip(np.round(restored_vals), 0, 255).astype(np.uint8)
            res_ch = ch.copy()
            res_ch[missing_y, missing_x] = restored_vals
        restored_channels.append(res_ch)
    img_rbf = cv2.merge(restored_channels)
    return img_rbf

def img_process(img, file_name, output_folder_path):
    # Convert to grayscale
    # gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #转化为彩色图像防止彩色干扰检测
    # img_sobel = process_sobel(gray_img)
    
    # file_name = os.path.splitext(file_name)[0]
    # cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_sobel.jpg"), img_sobel)

    # 生成并保存mask
    mask = generate_random_line_mask(img.shape)
    file_name = os.path.splitext(file_name)[0]
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_mask.jpg"), mask)

    # 将mask应用到每张图像上
    img_mask = img.copy()
    img_mask[mask == 0] = [0, 0, 0]
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_with_line.jpg"), img_mask)

    # -----开始图像插值处理----- #

    # 最近邻插值
    img_nearest = img_nearest_process(img_mask, mask)
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_nearest.jpg"), img_nearest)

    # 双线性插值
    img_bilinear = img_bilinear_process(img_mask, mask)
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_bilinear.jpg"), img_bilinear)

    # RBF插值
    img_rbf = img_rbf_process(img_mask, mask)
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_rbf.jpg"), img_rbf)

    # -----插值处理结束----- #

def main():
    input_folder_path = '/home/wzx/Image-processing-class/experiment2/photo'
    file_names = os.listdir(input_folder_path)
    for file_name in file_names:
        full_path = os.path.join(input_folder_path, file_name)
        img = cv2.imread(full_path)
        if img is not None:
            img_process(img, file_name,output_folder_path='/home/wzx/Image-processing-class/experiment2/results')
    
if __name__ == '__main__':
    main()