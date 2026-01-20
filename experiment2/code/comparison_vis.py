import matplotlib.pyplot as plt
import cv2
import os

def create_comparison_grid():
    # 1. 定义文件路径和对应的标题
    base_results_path = '/home/wzx/Image-processing-class/experiment2/results'
    base_photo_path = '/home/wzx/Image-processing-class/experiment2/photo'

    # 定义图像列表，顺序为：第一行(3张), 第二行(3张)
    images_config = [
        # 第一行
        {
            "path": os.path.join(base_photo_path, "4.jpg"),
            "title": "Original"
        },
        {
            "path": os.path.join(base_results_path, "4_mask.jpg"),
            "title": "Mask"
        },
        {
            "path": os.path.join(base_results_path, "4_masked.jpg"),
            "title": "Masked"
        },
        # 第二行
        {
            "path": os.path.join(base_results_path, "4_nearest.jpg"),
            "title": "Nearest"
        },
        {
            "path": os.path.join(base_results_path, "4_bilinear.jpg"),
            "title": "Bilinear"
        },
        {
            "path": os.path.join(base_results_path, "4_rbf.jpg"),
            "title": "RBF"
        }
    ]

    # 2. 创建画布 (2行 3列)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10)) # figsize 可以根据需要调整大小
    
    # 展平 axes 数组以便遍历
    axes = axes.flatten()

    for i, config in enumerate(images_config):
        img_path = config["path"]
        title = config["title"]
        
        # 读取图像
        if not os.path.exists(img_path):
            print(f"错误: 找不到文件 {img_path}")
            # 如果找不到图，创建一个空白图占位
            import numpy as np
            img = np.zeros((100, 100, 3), dtype=np.uint8)
        else:
            img = cv2.imread(img_path)
            # OpenCV 默认是 BGR，Matplotlib 需要 RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 显示图像
        axes[i].imshow(img)
        
        # 设置标题和字体大小
        axes[i].set_title(title, fontsize=16, fontweight='bold', pad=10)
        
        # 移除坐标轴刻度
        axes[i].axis('off')

    # 3. 调整布局，防止标签重叠
    plt.tight_layout()

    # 4. 保存结果图
    output_path = os.path.join(base_results_path, "4_final_comparison.jpg")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"对比图已成功保存至: {output_path}")
    
    # 如果你在 Jupyter Notebook 环境中，取消下面这行的注释以直接显示
    # plt.show()

if __name__ == "__main__":
    create_comparison_grid()