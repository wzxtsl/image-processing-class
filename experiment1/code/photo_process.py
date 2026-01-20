import os
import cv2
import numpy as np

def process_sobel(img):
    img_sobel = img.copy()
    x = cv2.Sobel(img, cv2.CV_16S, 1, 0)
    y = cv2.Sobel(img, cv2.CV_16S, 0, 1)
    # 计算梯度幅值
    absX = cv2.convertScaleAbs(x)
    absY = cv2.convertScaleAbs(y)
    img_sobel = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)
    return img_sobel

def process_prewitt(img):
    img_prewitt = img.copy()
    #kernelx 检测垂直边缘
    kernelx = np.array([[1,0,-1],
                        [1,0,-1],
                        [1,0,-1]], dtype=np.float32)
    x = cv2.filter2D(img, cv2.CV_16S, kernelx)
    #kernely 检测水平边缘
    kernely = np.array([[1,1,1],
                        [0,0,0],
                        [-1,-1,-1]], dtype=np.float32)
    y = cv2.filter2D(img, cv2.CV_16S, kernely)
    # 计算梯度幅值
    absX = cv2.convertScaleAbs(x)
    absY = cv2.convertScaleAbs(y)
    img_prewitt = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)
    return img_prewitt

def get_sliding_window_view(arr, ksize):
    """
    修正后的滑动窗口提取。
    输入 arr 必须是已经 Padding 过的。
    返回形状: (C, H_out, W_out, ksize, ksize) 或 (H_out, W_out, ksize, ksize)
    """
    if arr.ndim == 3:
        C, H, W = arr.shape
        # 输出的 H 和 W 应该是减去核大小加 1
        out_H = H - ksize + 1
        out_W = W - ksize + 1
        shape = (C, out_H, out_W, ksize, ksize)
        strides = (arr.strides[0], arr.strides[1], arr.strides[2], arr.strides[1], arr.strides[2])
    else:
        H, W = arr.shape
        out_H = H - ksize + 1
        out_W = W - ksize + 1
        shape = (out_H, out_W, ksize, ksize)
        strides = (arr.strides[0], arr.strides[1], arr.strides[0], arr.strides[1])
    
    return np.lib.stride_tricks.as_strided(arr, shape=shape, strides=strides, writeable=False)

def initialze_flow(img, sobel_size):
    # 归一化输入
    img = cv2.normalize(img, dst=None, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    
    img_blur = cv2.GaussianBlur(img, (5, 5), 0)
    # 计算梯度
    grad_x = cv2.Sobel(img_blur, cv2.CV_32F, 1, 0, ksize=sobel_size)
    grad_y = cv2.Sobel(img_blur, cv2.CV_32F, 0, 1, ksize=sobel_size)
    
    mag = np.sqrt(grad_x**2 + grad_y**2)
    
    # 防止除零
    mask = mag != 0
    grad_x[mask] /= mag[mask]
    grad_y[mask] /= mag[mask]
    
    mag = cv2.normalize(mag, None, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    
    # 旋转梯度得到切向流 (Tangent Flow): (-dy, dx)
    flow_x = -grad_y
    flow_y = grad_x
    
    flow = np.stack((flow_x, flow_y), axis=0)
    mag = mag[np.newaxis, ...]
    
    return flow, mag

def refine_flow(flow, mag, ksize):
    C, H, W = flow.shape
    p = ksize // 2
    
    # Padding: 之后进行 sliding window 就能恢复回 (H, W) 的大小
    flow_pad = np.pad(flow, ((0,0), (p,p), (p,p)), mode='reflect')
    mag_pad = np.pad(mag, ((0,0), (p,p), (p,p)), mode='reflect')
    
    # 获取邻居
    # flow_pad shape: (2, H+2p, W+2p) -> window -> (2, H, W, k, k)
    flow_neighbors = get_sliding_window_view(flow_pad, ksize) 
    mag_neighbors = get_sliding_window_view(mag_pad, ksize)

    # 这里的维度已经是 (H, W) 了，不需要再像原来那样切片 [p:p+H]
    
    # 中心向量
    # flow_neighbors 是 (2, H, W, k, k)，中心点在 k 的中间，即 index p
    flow_me = flow_neighbors[..., p, p] # (2, H, W)
    flow_me = flow_me[..., np.newaxis, np.newaxis] # (2, H, W, 1, 1)
    
    mag_me = mag_neighbors[..., p, p]
    mag_me = mag_me[..., np.newaxis, np.newaxis]
    
    # 计算点积
    dots = np.sum(flow_neighbors * flow_me, axis=0) # (H, W, k, k)
    
    # phi
    phi = np.where(dots > 0, 1, -1)
    
    # ws: 空间权重
    grid = np.arange(ksize) - p
    xx, yy = np.meshgrid(grid, grid)
    dist2 = xx**2 + yy**2
    sigma_s = ksize / 2.0
    ws = np.exp(-dist2 / (2 * sigma_s**2))
    ws = ws[np.newaxis, np.newaxis, :, :] 
    
    # wm: 幅值权重
    wm = (1 + np.tanh(mag_neighbors - mag_me)) / 2.0
    
    # wd: 方向权重
    wd = np.abs(dots)
    
    # 更新流场
    new_flow = np.sum(phi[np.newaxis,...] * flow_neighbors * ws * wm * wd, axis=(3,4))
    
    # 归一化
    norm = np.sqrt(np.sum(new_flow**2, axis=0))
    mask = norm != 0
    new_flow[:, mask] /= norm[mask]
    
    return new_flow.astype(np.float32)

def get_gauss_kernel(sigma):
    ksize = int(np.ceil(3 * sigma))
    x = np.arange(-ksize, ksize + 1)
    g = np.exp(-(x**2) / (2 * sigma**2))
    g /= np.sum(g) 
    return g, x

def detect_edge(img, flow, img_gauss_c, img_gauss_s, sigma_m, tau, phi):
    H, W = img.shape
    dog_response = img_gauss_c - tau * img_gauss_s
    
    gauss_m, t_indices = get_gauss_kernel(sigma_m)
    
    edge_accum = np.zeros_like(dog_response)
    
    grid_y, grid_x = np.mgrid[0:H, 0:W].astype(np.float32)
    
    for i in range(len(gauss_m)):
        t_offset = t_indices[i]
        weight = gauss_m[i]
        
        if t_offset == 0:
            shifted_val = dog_response
        else:
            # flow[0] 是 dx (column 变化), flow[1] 是 dy (row 变化)
            map_x = (grid_x + t_offset * flow[0]).astype(np.float32)
            map_y = (grid_y + t_offset * flow[1]).astype(np.float32)
            shifted_val = cv2.remap(dog_response, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            
        edge_accum += shifted_val * weight

    edge = edge_accum
    
    edge_draw = np.ones_like(edge)
    mask = edge > 0 
    edge_draw[mask] = 1.0 - np.tanh(phi * edge[mask])
    
    return edge_draw

def process_fDoG(img):
    img_float = img.astype(np.float32) / 255.0

    sobel_size = 5
    etf_iter = 3
    sigma_m = 3.0 
    sigma_s = 1.6
    sigma_c = 1.0
    tau = 0.98
    phi = 10.0 
    ksize = 5

    flow, mag = initialze_flow(img_float, sobel_size)

    for i in range(etf_iter):
        flow = refine_flow(flow, mag, ksize)

    img_gauss_c = cv2.GaussianBlur(img_float, (0,0), sigma_c)
    img_gauss_s = cv2.GaussianBlur(img_float, (0,0), sigma_s)
    
    edge = detect_edge(img_float, flow, img_gauss_c, img_gauss_s, sigma_m, tau, phi)

    # --- 修正输出格式 ---
    # 确保范围在 0-255 并转为 uint8
    edge = np.clip(edge * 255, 0, 255).astype(np.uint8)
    return edge

def process_canny(img):
    img_canny = img.copy()
    img_canny = cv2.Canny(img, 100, 200)
    # img_canny = cv2.Canny(img, 30, 100)
    return img_canny

def img_process(img, file_name, output_folder_path):
    # Convert to grayscale
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) #转化为彩色图像防止彩色干扰检测
    img_sobel = process_sobel(gray_img)
    img_prewitt = process_prewitt(gray_img)
    img_fDoG = process_fDoG(gray_img)
    img_canny = process_canny(gray_img)
    
    file_name = os.path.splitext(file_name)[0]
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_sobel.jpg"), img_sobel)
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_prewitt.jpg"), img_prewitt)
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_fDoG.jpg"), img_fDoG)
    cv2.imwrite(os.path.join(output_folder_path, f"{file_name}_canny_deiiferent.jpg"), img_canny)
    

def main():
    input_folder_path = '/home/wzx/Image-processing-class/experiment1/photo'
    file_names = os.listdir(input_folder_path)
    for file_name in file_names:
        full_path = os.path.join(input_folder_path, file_name)
        img = cv2.imread(full_path)
        if img is not None:
            img_process(img, file_name,output_folder_path='/home/wzx/Image-processing-class/experiment1/results')
    
if __name__ == '__main__':
    main()