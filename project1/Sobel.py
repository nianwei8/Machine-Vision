import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os


def load_image(image_path):
    """加载图像"""
    img = Image.open(image_path)
    return np.array(img)


def save_image(image_array, filename):
    """保存图像"""
    # 确保图像在0-255范围内
    if image_array.dtype != np.uint8:
        image_array = np.clip(image_array, 0, 255).astype(np.uint8)
    img = Image.fromarray(image_array)
    img.save(filename)


def sobel_filter(image):
    """Sobel算子滤波（完全手动实现）"""
    if len(image.shape) == 3:
        height, width, channels = image.shape
        # 手动转换为灰度图
        gray = np.zeros((height, width))
        for i in range(height):
            for j in range(width):
                r, g, b = image[i, j, :3] if channels >= 3 else (image[i, j, 0], image[i, j, 0], image[i, j, 0])
                gray[i, j] = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        gray = image.copy()
        height, width = gray.shape

    # 转换为float类型
    gray = gray.astype(np.float32)

    # 初始化输出图像
    sobel_output = np.zeros((height, width))

    # Sobel算子
    sobel_x = np.array([[1, 0, -1],
                        [2, 0, -2],
                        [1, 0, -1]])

    sobel_y = np.array([[1, 2, 1],
                        [0, 0, 0],
                        [-1, -2, -1]])

    # 手动实现镜像填充
    padded = np.zeros((height + 2, width + 2))
    padded[1:-1, 1:-1] = gray
    # 填充边界
    padded[0, 1:-1] = gray[0, :]  # 上边界
    padded[-1, 1:-1] = gray[-1, :]  # 下边界
    padded[1:-1, 0] = gray[:, 0]  # 左边界
    padded[1:-1, -1] = gray[:, -1]  # 右边界
    # 填充四个角
    padded[0, 0] = gray[0, 0]
    padded[0, -1] = gray[0, -1]
    padded[-1, 0] = gray[-1, 0]
    padded[-1, -1] = gray[-1, -1]

    # 应用Sobel算子
    for i in range(height):
        for j in range(width):
            # 获取3x3区域
            region = padded[i:i + 3, j:j + 3]

            # 手动计算卷积
            gx = 0
            gy = 0
            for m in range(3):
                for n in range(3):
                    gx += region[m, n] * sobel_x[m, n]
                    gy += region[m, n] * sobel_y[m, n]

            # 计算梯度幅度
            gradient = np.sqrt(gx ** 2 + gy ** 2)
            sobel_output[i, j] = gradient

    # 手动归一化到0-255
    min_val = sobel_output.min()
    max_val = sobel_output.max()
    if max_val > min_val:
        sobel_output = (sobel_output - min_val) * 255.0 / (max_val - min_val)

    return sobel_output.astype(np.uint8)


def custom_filter(image):
    """使用给定的卷积核滤波（完全手动实现）"""
    if len(image.shape) == 3:
        height, width, channels = image.shape
        result = np.zeros((height, width, channels))
        kernel = np.array([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]])

        # 对每个通道分别处理
        for c in range(min(channels, 3)):  # 只处理前3个通道
            channel_img = image[:, :, c].astype(np.float32)

            # 手动实现镜像填充
            padded = np.zeros((height + 2, width + 2))
            padded[1:-1, 1:-1] = channel_img
            padded[0, 1:-1] = channel_img[0, :]
            padded[-1, 1:-1] = channel_img[-1, :]
            padded[1:-1, 0] = channel_img[:, 0]
            padded[1:-1, -1] = channel_img[:, -1]
            padded[0, 0] = channel_img[0, 0]
            padded[0, -1] = channel_img[0, -1]
            padded[-1, 0] = channel_img[-1, 0]
            padded[-1, -1] = channel_img[-1, -1]

            for i in range(height):
                for j in range(width):
                    region = padded[i:i + 3, j:j + 3]
                    # 手动计算卷积
                    conv_sum = 0
                    for m in range(3):
                        for n in range(3):
                            conv_sum += region[m, n] * kernel[m, n]
                    result[i, j, c] = conv_sum

            # 手动归一化
            channel_min = result[:, :, c].min()
            channel_max = result[:, :, c].max()
            if channel_max > channel_min:
                result[:, :, c] = (result[:, :, c] - channel_min) * 255.0 / (channel_max - channel_min)
    else:
        height, width = image.shape
        result = np.zeros((height, width))
        kernel = np.array([[1, 0, -1],
                           [2, 0, -2],
                           [1, 0, -1]])

        # 手动实现镜像填充
        padded = np.zeros((height + 2, width + 2))
        padded[1:-1, 1:-1] = image.astype(np.float32)
        padded[0, 1:-1] = image[0, :]
        padded[-1, 1:-1] = image[-1, :]
        padded[1:-1, 0] = image[:, 0]
        padded[1:-1, -1] = image[:, -1]
        padded[0, 0] = image[0, 0]
        padded[0, -1] = image[0, -1]
        padded[-1, 0] = image[-1, 0]
        padded[-1, -1] = image[-1, -1]

        for i in range(height):
            for j in range(width):
                region = padded[i:i + 3, j:j + 3]
                # 手动计算卷积
                conv_sum = 0
                for m in range(3):
                    for n in range(3):
                        conv_sum += region[m, n] * kernel[m, n]
                result[i, j] = conv_sum

        # 手动归一化
        min_val = result.min()
        max_val = result.max()
        if max_val > min_val:
            result = (result - min_val) * 255.0 / (max_val - min_val)

    return result.astype(np.uint8)


def compute_color_histogram(image, bins=256):
    """手动计算颜色直方图（不使用np.histogram）"""
    if len(image.shape) == 3:
        height, width, channels = image.shape
        histograms = []

        # 对每个颜色通道计算直方图
        for c in range(min(channels, 3)):  # 只处理前3个通道
            channel_data = image[:, :, c].flatten()
            # 手动计算直方图
            hist = np.zeros(bins, dtype=np.int32)
            for pixel_value in channel_data:
                bin_idx = min(int(pixel_value * bins / 256), bins - 1)
                hist[bin_idx] += 1
            histograms.append(hist)

        return histograms
    else:
        # 灰度图像
        flat_image = image.flatten()
        bins = 256
        hist = np.zeros(bins, dtype=np.int32)
        for pixel_value in flat_image:
            bin_idx = min(int(pixel_value * bins / 256), bins - 1)
            hist[bin_idx] += 1
        return [hist]


def extract_texture_features(image, window_size=7):
    """手动提取纹理特征"""
    if len(image.shape) == 3:
        # 手动转换为灰度图
        height, width, channels = image.shape
        gray = np.zeros((height, width))
        for i in range(height):
            for j in range(width):
                if channels >= 3:
                    r, g, b = image[i, j, 0], image[i, j, 1], image[i, j, 2]
                else:
                    r = g = b = image[i, j, 0]
                gray[i, j] = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        gray = image.copy()

    height, width = gray.shape
    gray = gray.astype(np.float32)

    # 初始化特征矩阵
    half_window = window_size // 2
    feature_height = height - 2 * half_window
    feature_width = width - 2 * half_window

    # 四个特征：方差、梯度、对比度、能量
    features = np.zeros((feature_height, feature_width, 4))

    for i in range(half_window, height - half_window):
        for j in range(half_window, width - half_window):
            # 获取局部窗口
            window = gray[i - half_window:i + half_window + 1, j - half_window:j + half_window + 1]

            # 1. 计算局部方差（手动计算）
            window_mean = np.mean(window)
            variance = 0
            for m in range(window_size):
                for n in range(window_size):
                    variance += (window[m, n] - window_mean) ** 2
            variance /= (window_size * window_size)

            # 2. 计算局部梯度（中心差分法）
            if window_size >= 3:
                grad_x = window[half_window, half_window + 1] - window[half_window, half_window - 1]
                grad_y = window[half_window + 1, half_window] - window[half_window - 1, half_window]
                local_grad = np.sqrt(grad_x ** 2 + grad_y ** 2)
            else:
                local_grad = 0

            # 3. 计算局部对比度
            min_val = window[0, 0]
            max_val = window[0, 0]
            for m in range(window_size):
                for n in range(window_size):
                    val = window[m, n]
                    if val < min_val:
                        min_val = val
                    if val > max_val:
                        max_val = val
            local_contrast = max_val - min_val

            # 4. 计算局部能量（平方和）
            local_energy = 0
            for m in range(window_size):
                for n in range(window_size):
                    local_energy += window[m, n] ** 2

            # 保存特征
            idx_i = i - half_window
            idx_j = j - half_window
            features[idx_i, idx_j, 0] = variance
            features[idx_i, idx_j, 1] = local_grad
            features[idx_i, idx_j, 2] = local_contrast
            features[idx_i, idx_j, 3] = local_energy

    return features


def plot_and_save_histogram(histograms, filename):
    """绘制并保存直方图"""
    plt.figure(figsize=(10, 6))

    if len(histograms) == 3:
        # RGB图像
        colors = ['red', 'green', 'blue']
        channel_names = ['Red', 'Green', 'Blue']
        for i, hist in enumerate(histograms):
            plt.plot(hist, color=colors[i], alpha=0.7, label=channel_names[i])
        plt.title("Color Histogram (RGB Channels)")
    else:
        # 灰度图像
        plt.plot(histograms[0], color='black')
        plt.title("Grayscale Histogram")

    plt.xlabel("Pixel Value (0-255)")
    plt.ylabel("Frequency")
    if len(histograms) > 1:
        plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"直方图已保存为: {filename}")


def main():
    # 图像路径
    image_path = r"D:\Machine Vision\project1\show.jpg"

    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"错误：找不到图像文件 {image_path}")
        print("请检查路径是否正确")
        return

    try:
        print("=" * 60)
        print("开始图像处理实验")
        print("=" * 60)

        # 1. 加载图像
        print("\n1. 加载图像...")
        original_image = load_image(image_path)
        print(f"   图像形状: {original_image.shape}")
        print(f"   数据类型: {original_image.dtype}")
        print(f"   数值范围: [{original_image.min()}, {original_image.max()}]")

        # 2. Sobel算子滤波（输出1）
        print("\n2. 进行Sobel算子滤波...")
        sobel_result = sobel_filter(original_image)
        print(f"   Sobel结果形状: {sobel_result.shape}")

        # 保存Sobel滤波图像
        output_dir = r"D:\Machine Vision\project1\output"
        os.makedirs(output_dir, exist_ok=True)

        sobel_filename = os.path.join(output_dir, "sobel_filtered.png")
        save_image(sobel_result, sobel_filename)
        print(f"   输出1: Sobel滤波图像 -> {sobel_filename}")

        # 3. 给定卷积核滤波（输出2）
        print("\n3. 进行给定卷积核滤波...")
        custom_result = custom_filter(original_image)
        print(f"   自定义滤波结果形状: {custom_result.shape}")

        custom_filename = os.path.join(output_dir, "custom_kernel_filtered.png")
        save_image(custom_result, custom_filename)
        print(f"   输出2: 给定卷积核滤波图像 -> {custom_filename}")

        # 4. 计算颜色直方图（输出3）
        print("\n4. 计算颜色直方图...")
        color_hist = compute_color_histogram(original_image)
        print(f"   直方图数量: {len(color_hist)}")

        histogram_filename = os.path.join(output_dir, "color_histogram.png")
        plot_and_save_histogram(color_hist, histogram_filename)
        print(f"   输出3: 颜色直方图 -> {histogram_filename}")

        # 5. 提取纹理特征并保存（输出4）
        print("\n5. 提取纹理特征...")
        texture_features = extract_texture_features(original_image)
        print(f"   纹理特征形状: {texture_features.shape}")

        texture_filename = os.path.join(output_dir, "texture_features.npy")
        np.save(texture_filename, texture_features)
        print(f"   输出4: 纹理特征 -> {texture_filename}")

        # 6. 显示验证图像
        print("\n" + "=" * 60)
        print("处理完成！验证输出结果...")
        print("=" * 60)

        # 创建验证图
        plt.figure(figsize=(15, 10))

        # 原始图像
        plt.subplot(2, 3, 1)
        plt.imshow(original_image)
        plt.title(f"Original Image\n{original_image.shape}")
        plt.axis('off')

        # Sobel滤波结果
        plt.subplot(2, 3, 2)
        plt.imshow(sobel_result, cmap='gray')
        plt.title("Output 1: Sobel Filtered")
        plt.axis('off')

        # 自定义卷积核滤波结果
        plt.subplot(2, 3, 3)
        if len(custom_result.shape) == 3:
            plt.imshow(custom_result)
        else:
            plt.imshow(custom_result, cmap='gray')
        plt.title("Output 2: Custom Kernel Filtered")
        plt.axis('off')

        # 颜色直方图预览
        plt.subplot(2, 3, 4)
        if len(color_hist) == 3:
            colors = ['red', 'green', 'blue']
            for i, hist in enumerate(color_hist):
                plt.plot(hist[:100], color=colors[i], alpha=0.7)
            plt.title("Output 3: Color Histogram\n(First 100 bins)")
        else:
            plt.plot(color_hist[0][:100], color='black')
            plt.title("Output 3: Grayscale Histogram\n(First 100 bins)")
        plt.xlabel("Pixel Value")
        plt.grid(True, alpha=0.3)

        # 纹理特征预览
        plt.subplot(2, 3, 5)
        plt.imshow(texture_features[:, :, 0], cmap='hot')
        plt.title("Output 4: Texture Features\n(Variance Channel)")
        plt.colorbar()
        plt.axis('off')

        # 文件信息
        plt.subplot(2, 3, 6)
        plt.text(0.1, 0.9, "Output Files:", fontsize=12, fontweight='bold')
        plt.text(0.1, 0.7, f"1. {sobel_filename}", fontsize=10)
        plt.text(0.1, 0.6, f"2. {custom_filename}", fontsize=10)
        plt.text(0.1, 0.5, f"3. {histogram_filename}", fontsize=10)
        plt.text(0.1, 0.4, f"4. {texture_filename}", fontsize=10)
        plt.text(0.1, 0.2, f"Texture shape: {texture_features.shape}", fontsize=10)
        plt.axis('off')

        plt.suptitle("Image Processing Experiment Results", fontsize=16, fontweight='bold')
        plt.tight_layout()

        summary_filename = os.path.join(output_dir, "experiment_summary.png")
        plt.savefig(summary_filename, dpi=150, bbox_inches='tight')
        plt.show()

        print("\n" + "=" * 60)
        print("实验总结:")
        print("=" * 60)
        print(f"1. Sobel滤波图像: {sobel_filename}")
        print(f"2. 给定卷积核滤波图像: {custom_filename}")
        print(f"3. 颜色直方图: {histogram_filename}")
        print(f"4. 纹理特征文件: {texture_filename}")
        print(f"5. 实验总结图: {summary_filename}")
        print("\n所有处理均为手动实现，未调用图像处理函数包。")
        print("=" * 60)

    except Exception as e:
        print(f"\n处理过程中出现错误: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()