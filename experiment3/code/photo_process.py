import cv2
import numpy as np
import os
import sys

# ================= 路径配置 =================
BASE_DIR = "/home/wzx/Image-processing-class/experiment3"
LEFT_DIR = os.path.join(BASE_DIR, "photo/left")
RIGHT_DIR = os.path.join(BASE_DIR, "photo/right")
RESULT_DIR = os.path.join(BASE_DIR, "results")

if not os.path.exists(RESULT_DIR):
    os.makedirs(RESULT_DIR)

# ================= 辅助函数 =================

def load_image(image_name):
    left_path = os.path.join(LEFT_DIR, image_name)
    right_path = os.path.join(RIGHT_DIR, image_name)

    left_img = cv2.imread(left_path)
    right_img = cv2.imread(right_path)

    return left_img, right_img

def get_harris_keypoints(img, max_points=2000):
    """
    Harris角点检测 (保留响应最强的 max_points 个点)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. 计算 Harris 响应
    dst = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
    
    # 2. 选取最强特征点
    prob_values = dst.ravel()
    sort_indices = np.argsort(prob_values)
    top_indices = sort_indices[-max_points:] # 取最后 N 个（最大的）
    
    keypoints = []
    rows, cols = dst.shape
    
    # 最小响应阈值 (过滤纯色背景中的噪点)
    min_threshold = 0.01 * dst.max()

    for idx in top_indices:
        if prob_values[idx] < min_threshold:
            continue
        y, x = divmod(idx, cols)
        keypoints.append(cv2.KeyPoint(float(x), float(y), 1))
        
    return keypoints

def match_images(img_query, img_train, method='sift'):
    """
    特征匹配核心函数
    """
    gray_q = cv2.cvtColor(img_query, cv2.COLOR_BGR2GRAY)
    gray_t = cv2.cvtColor(img_train, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create(nfeatures=2000)
    
    kp_q, kp_t = [], []
    des_q, des_t = None, None
    
    # 1. 检测
    if method == 'sift':
        kp_q, des_q = sift.detectAndCompute(gray_q, None)
        kp_t, des_t = sift.detectAndCompute(gray_t, None)
    elif method == 'harris':
        kp_q = get_harris_keypoints(img_query)
        kp_t = get_harris_keypoints(img_train)
        
        if not kp_q or not kp_t:
            return kp_q, kp_t, []

        kp_q, des_q = sift.compute(gray_q, kp_q)
        kp_t, des_t = sift.compute(gray_t, kp_t)

    # 2. 安全检查
    if (des_q is None or len(des_q) < 2 or 
        des_t is None or len(des_t) < 2):
        print(f"[{method}] 描述符太少")
        return kp_q, kp_t, []

    # 3. KNN 匹配
    bf = cv2.BFMatcher()
    try:
        matches = bf.knnMatch(des_q, des_t, k=2)
    except cv2.error:
        return kp_q, kp_t, []
    
    good_matches = []
    for match_pair in matches:
        if len(match_pair) < 2: continue
        m, n = match_pair

        ratio = 0.5 if method == 'sift' else 0.6
        if m.distance < ratio * n.distance: 
            good_matches.append(m)
            
    print(f"[{method}] 原始点数: {len(kp_q)}/{len(kp_t)} -> 匹配数: {len(good_matches)}")
    return kp_q, kp_t, good_matches

def draw_matches_left_to_right(img_left, kp_left, img_right, kp_right, matches_right_to_left):
    """
    画图专用：反转匹配关系，让左图在左，右图在右
    """
    flipped_matches = []
    for m in matches_right_to_left:
        new_m = cv2.DMatch(m.trainIdx, m.queryIdx, m.distance)
        flipped_matches.append(new_m)
        
    vis = cv2.drawMatches(img_left, kp_left, img_right, kp_right, flipped_matches, None, flags=2)
    return vis

def stitch_images(img_left, img_right, kp_left, kp_right, good_matches, method_name):
    """
    拼接：将 img_right 变换到 img_left 视角
    """

    src_pts = np.float32([kp_right[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_left[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None:
        return None

    h1, w1 = img_left.shape[:2]
    h2, w2 = img_right.shape[:2]
    width_total = w1 + w2
    height_total = max(h1, h2)
    
    dst = cv2.warpPerspective(img_right, H, (width_total, height_total))
    dst[0:h1, 0:w1] = img_left
    
    # 裁剪
    gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        dst = dst[y:y+h, x:x+w]

    return dst

def process_photo(filename):
    print(f"\n========== 处理图片: {filename} ==========")
    img_left, img_right = load_image(filename)
    if img_left is None: return

    base_name = os.path.splitext(filename)[0]
    
    # ================= 1.Harris =================
    print("-> 执行 Harris...")
    kp_r_h, kp_l_h, matches_h = match_images(img_right, img_left, method='harris')
    
    vis_harris = draw_matches_left_to_right(img_left, kp_l_h, img_right, kp_r_h, matches_h)
    cv2.imwrite(os.path.join(RESULT_DIR, f"{base_name}_1_harris_match.jpg"), vis_harris)
    
    res_harris = stitch_images(img_left, img_right, kp_l_h, kp_r_h, matches_h, "Harris")
    if res_harris is not None:
        cv2.imwrite(os.path.join(RESULT_DIR, f"{base_name}_2_harris_stitched.jpg"), res_harris)

    # ================= 2.SIFT =================
    print("-> 执行 SIFT...")
    kp_r_s, kp_l_s, matches_s = match_images(img_right, img_left, method='sift')

    vis_sift = draw_matches_left_to_right(img_left, kp_l_s, img_right, kp_r_s, matches_s)
    cv2.imwrite(os.path.join(RESULT_DIR, f"{base_name}_3_sift_match.jpg"), vis_sift)
    
    res_sift = stitch_images(img_left, img_right, kp_l_s, kp_r_s, matches_s, "SIFT")
    if res_sift is not None:
        cv2.imwrite(os.path.join(RESULT_DIR, f"{base_name}_4_sift_stitched.jpg"), res_sift)


def main():
    if not os.path.exists(LEFT_DIR) or not os.path.exists(RIGHT_DIR):
        print("错误：左图或右图文件夹不存在。")
        sys.exit(1)
    
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    files = [f for f in os.listdir(LEFT_DIR) if f.lower().endswith(valid_extensions)]

    for file in files:
        process_photo(file)

    print("\n所有图片处理完成！")

if __name__ == "__main__":
    main()