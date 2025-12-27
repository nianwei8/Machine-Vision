import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from PIL import Image
import cv2
import os
import matplotlib.pyplot as plt
import warnings

# ========== 环境配置 ==========
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore', category=UserWarning)
torch.manual_seed(42)
np.random.seed(42)


# ========== 模型定义 ==========
class MNIST_CNN(nn.Module):
    def __init__(self):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.drop1 = nn.Dropout2d(0.25)
        self.drop2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.drop1(x)
        x = x.view(-1, 64 * 7 * 7)
        x = torch.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)


# ========== 识别器 ==========
class HandwrittenDigitRecognizer:
    def __init__(self, model_path='mnist_cnn_model.pth'):
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])

    # -------------------- 训练/加载 --------------------
    def load_model(self):
        if not os.path.exists(self.model_path):
            print('模型文件不存在，开始训练新模型...')
            self.train_model(epochs=10)
        else:
            print(f'从 {self.model_path} 加载模型...')
            ckpt = torch.load(self.model_path, map_location=self.device)
            self.model = ckpt['model_architecture'].to(self.device)
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.model.eval()

    def train_model(self, epochs=10, batch_size=128):
        print(f'使用设备: {self.device}')
        train_set = torchvision.datasets.MNIST(root='./data', train=True,
                                               download=True, transform=self.transform)
        test_set = torchvision.datasets.MNIST(root='./data', train=False,
                                              download=True, transform=self.transform)
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

        self.model = MNIST_CNN().to(self.device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=1e-3)

        for epoch in range(epochs):
            self.model.train()
            running_loss, correct, total = 0.0, 0, 0
            for img, lbl in train_loader:
                img, lbl = img.to(self.device), lbl.to(self.device)
                out = self.model(img)
                loss = criterion(out, lbl)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                _, pred = torch.max(out, 1)
                total += lbl.size(0)
                correct += (pred == lbl).sum().item()

            train_acc = 100 * correct / total
            test_acc = self.evaluate_model(test_loader)
            print(f'Epoch {epoch + 1}/{epochs}  '
                  f'Loss {running_loss / len(train_loader):.4f}  '
                  f'TrainAcc {train_acc:.2f}%  TestAcc {test_acc:.2f}%')

        torch.save({'model_state_dict': self.model.state_dict(),
                    'model_architecture': MNIST_CNN()}, self.model_path)
        print('模型已保存.')

    def evaluate_model(self, test_loader):
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for img, lbl in test_loader:
                img, lbl = img.to(self.device), lbl.to(self.device)
                out = self.model(img)
                _, pred = torch.max(out, 1)
                total += lbl.size(0)
                correct += (pred == lbl).sum().item()
        return 100 * correct / total

    # -------------------- 预处理 --------------------
    def preprocess_image_simple(self, image_path):
        print('=' * 50)
        print('处理白底黑字图片')
        print('=' * 50)

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.array(Image.open(image_path).convert('L'))

        print(f'图片尺寸: {img.shape}  像素范围: [{img.min()}, {img.max()}]')

        # OTSU 反二值化（数字变白）
        _, bin_img = cv2.threshold(img, 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # 提取数字
        digit_images, digit_rects = self.extract_digits_square(bin_img)
        print(f'找到 {len(digit_images)} 个数字')

        # ========== 新增：可视化分割结果 ==========
        self.visualize_segmentation(img, bin_img, digit_rects)

        # 可视化提取的数字
        if digit_images:
            cols = min(10, len(digit_images))
            rows = (len(digit_images) + cols - 1) // cols
            plt.figure(figsize=(cols * 2, rows * 2))
            for i, d in enumerate(digit_images):
                plt.subplot(rows, cols, i + 1)
                plt.imshow(d, cmap='gray')
                plt.title(f'Digit {i + 1}'), plt.axis('off')
            plt.tight_layout()
            plt.savefig('extracted_digits.png', dpi=150, bbox_inches='tight')
            plt.show()

        return digit_images, bin_img, digit_rects

    # ========== 修改：增强窄数字检测函数，加入框间距判断 ==========
    def detect_narrow_digits(self, binary_img, existing_rects):
        """
        在已检测到的数字之间寻找窄数字（如数字1）
        改进：根据框间距判断是否可能存在漏掉的数字

        Args:
            binary_img: 二值图像
            existing_rects: 已检测到的数字矩形框列表 [(x, y, w, h), ...]

        Returns:
            新增的窄数字矩形框列表 [(x, y, w, h), ...]
        """
        if len(existing_rects) < 2:
            return []

        height, width = binary_img.shape
        new_rects = []

        # 按x坐标排序
        sorted_rects = sorted(existing_rects, key=lambda r: r[0])

        print("\n开始窄数字检测...")

        # 计算平均数字宽度作为参考
        avg_width = np.mean([w for _, _, w, _ in existing_rects]) if existing_rects else 30
        print(f"平均数字宽度参考值: {avg_width:.1f}px")

        for i in range(len(sorted_rects) - 1):
            rect1 = sorted_rects[i]
            rect2 = sorted_rects[i + 1]

            # 计算两个框之间的间隙
            gap_start = rect1[0] + rect1[2] + 1
            gap_end = rect2[0] - 1

            # 确保边界有效
            gap_start = max(0, gap_start)
            gap_end = min(width - 1, gap_end)

            # 计算间隙宽度
            gap_width = gap_end - gap_start + 1 if gap_end >= gap_start else 0

            # 重要修改：如果间隙宽度大于平均宽度的1.2倍，则很可能存在漏掉的数字
            potential_missing_digit = gap_width > avg_width * 1.2

            print(f"\n检查数字{i + 1}和{i + 2}之间的间隙:")
            print(f"  数字{i + 1}右边界: {rect1[0] + rect1[2]}")
            print(f"  数字{i + 2}左边界: {rect2[0]}")
            print(f"  间隙范围: [{gap_start}, {gap_end}], 宽度: {gap_width}px")
            print(f"  平均宽度参考: {avg_width:.1f}px")
            print(f"  是否可能存在漏掉的数字: {potential_missing_digit} (gap_width > {avg_width * 1.2:.1f})")

            # 如果间隙足够大（可能包含数字1），或者间隙宽度明显大于平均宽度
            if gap_width >= 5 or potential_missing_digit:
                # 提取间隙区域的图像
                gap_region = binary_img[:, gap_start:gap_end + 1]

                # 在垂直方向投影，寻找连续的前景像素
                vertical_projection = np.sum(gap_region, axis=0)

                # 寻找窄的连续前景区域（可能是数字1）
                in_region = False
                start_x = 0
                regions_found = 0

                for x in range(len(vertical_projection)):
                    if vertical_projection[x] > 0 and not in_region:
                        in_region = True
                        start_x = x
                    elif vertical_projection[x] == 0 and in_region:
                        in_region = False
                        region_width = x - start_x

                        # 放宽宽度条件：1-12像素都可能
                        if 1 <= region_width <= 12:
                            candidate_x = gap_start + start_x

                            # 获取这个窄区域的垂直范围
                            candidate_col = binary_img[:, candidate_x:candidate_x + region_width]
                            horizontal_projection = np.sum(candidate_col, axis=1)
                            foreground_rows = np.where(horizontal_projection > 0)[0]

                            if len(foreground_rows) > 0:
                                candidate_y1 = np.min(foreground_rows)
                                candidate_y2 = np.max(foreground_rows)
                                candidate_height = candidate_y2 - candidate_y1 + 1

                                # 计算高宽比和填充率
                                aspect_ratio = candidate_height / region_width if region_width > 0 else 0
                                region_area = np.sum(candidate_col[candidate_y1:candidate_y2 + 1, :]) / 255
                                fill_ratio = region_area / (
                                        region_width * candidate_height) if candidate_height > 0 else 0

                                # 放宽条件：只要有足够的高度和合理的填充率
                                if (candidate_height >= 12 and  # 降低最小高度要求
                                        aspect_ratio >= 1.5 and  # 降低高宽比要求
                                        fill_ratio > 0.1):  # 降低填充率要求

                                    # 创建矩形框，稍微扩展边界
                                    new_rect = (
                                        max(0, candidate_x - 1),
                                        max(0, candidate_y1 - 1),
                                        region_width + 2,
                                        candidate_height + 2
                                    )
                                    new_rects.append(new_rect)
                                    regions_found += 1
                                    print(f"  发现窄区域 {regions_found}: 位置({new_rect[0]},{new_rect[1]}), "
                                          f"尺寸{new_rect[2]}x{new_rect[3]}, 高宽比{aspect_ratio:.2f}, "
                                          f"填充率{fill_ratio:.2f}")

                # 处理最后一个区域
                if in_region:
                    region_width = len(vertical_projection) - start_x
                    if 1 <= region_width <= 12:
                        candidate_x = gap_start + start_x
                        candidate_col = binary_img[:, candidate_x:candidate_x + region_width]
                        horizontal_projection = np.sum(candidate_col, axis=1)
                        foreground_rows = np.where(horizontal_projection > 0)[0]

                        if len(foreground_rows) > 0:
                            candidate_y1 = np.min(foreground_rows)
                            candidate_y2 = np.max(foreground_rows)
                            candidate_height = candidate_y2 - candidate_y1 + 1

                            aspect_ratio = candidate_height / region_width if region_width > 0 else 0
                            region_area = np.sum(candidate_col[candidate_y1:candidate_y2 + 1, :]) / 255
                            fill_ratio = region_area / (region_width * candidate_height) if candidate_height > 0 else 0

                            if (candidate_height >= 12 and
                                    aspect_ratio >= 1.5 and
                                    fill_ratio > 0.1):
                                new_rect = (
                                    max(0, candidate_x - 1),
                                    max(0, candidate_y1 - 1),
                                    region_width + 2,
                                    candidate_height + 2
                                )
                                new_rects.append(new_rect)
                                regions_found += 1
                                print(f"  发现窄区域 {regions_found}: 位置({new_rect[0]},{new_rect[1]}), "
                                      f"尺寸{new_rect[2]}x{new_rect[3]}, 高宽比{aspect_ratio:.2f}, "
                                      f"填充率{fill_ratio:.2f}")

                # 如果间隙很大但没有找到区域，尝试更宽松的搜索
                if potential_missing_digit and regions_found == 0:
                    print(f"  警告：大间隙({gap_width}px)未找到数字，尝试更宽松的搜索...")
                    # 在间隙中间位置尝试搜索
                    gap_center = (gap_start + gap_end) // 2
                    search_width = min(15, gap_width // 2)

                    search_start = max(0, gap_center - search_width // 2)
                    search_end = min(width - 1, gap_center + search_width // 2)

                    for x_offset in range(-2, 3):  # 尝试中心附近的几个位置
                        test_x = gap_center + x_offset
                        if search_start <= test_x <= search_end:
                            # 检查这个位置是否有垂直的前景像素
                            col = binary_img[:, test_x:test_x + 1]
                            if np.sum(col) > 0:
                                # 找到垂直范围
                                horizontal_projection = np.sum(col, axis=1)
                                foreground_rows = np.where(horizontal_projection > 0)[0]

                                if len(foreground_rows) >= 10:  # 至少有10个像素高度
                                    candidate_y1 = np.min(foreground_rows)
                                    candidate_y2 = np.max(foreground_rows)
                                    candidate_height = candidate_y2 - candidate_y1 + 1

                                    # 创建一个窄矩形
                                    new_rect = (
                                        max(0, test_x - 2),
                                        max(0, candidate_y1 - 1),
                                        5,  # 固定宽度5
                                        candidate_height + 2
                                    )
                                    new_rects.append(new_rect)
                                    print(f"  通过宽松搜索找到数字: 位置({new_rect[0]},{new_rect[1]}), "
                                          f"尺寸{new_rect[2]}x{new_rect[3]}")
                                    break

        print(f"\n窄数字检测完成，新增 {len(new_rects)} 个窄数字")
        return new_rects

    # ========== 修改：改进数字提取函数 ==========
    def extract_digits_square(self, binary_img):
        contours, _ = cv2.findContours(binary_img,
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        print(f"找到 {len(contours)} 个轮廓")

        digits, rects = [], []
        valid_contours = 0

        # 第一步：检测常规数字，使用更宽松的条件
        for i, cnt in enumerate(contours):
            x, y, w, h = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            aspect_ratio = w / h if h > 0 else 0

            print(f"\n轮廓 {i + 1}:")
            print(f"  位置: ({x},{y})  尺寸: {w}x{h}")
            print(f"  面积: {area:.1f}  宽高比: {aspect_ratio:.2f}")

            # 更宽松的过滤条件
            if w < 3 or h < 15 or w > 300 or h > 300:  # 最小宽度进一步降低到3
                print(f"  → 过滤: 尺寸不合适")
                continue
            if area < 80:  # 进一步降低面积要求
                print(f"  → 过滤: 面积太小")
                continue
            if not (0.1 <= aspect_ratio <= 3.0):  # 进一步放宽宽高比范围
                print(f"  → 过滤: 宽高比 {aspect_ratio:.2f} 超出范围 [0.1, 3.0]")
                continue

            print(f"  → 接受: 符合所有条件")
            valid_contours += 1

            roi = binary_img[y:y + h, x:x + w]
            # 等比例居中
            side = max(w, h)
            square = np.zeros((side, side), dtype=np.uint8)
            top = (side - h) // 2
            left = (side - w) // 2
            square[top:top + h, left:left + w] = roi
            # resize
            square = cv2.resize(square, (28, 28))
            # 可选细边框
            square = cv2.copyMakeBorder(square, 2, 2, 2, 2,
                                        cv2.BORDER_CONSTANT, value=0)
            square = cv2.resize(square, (28, 28))
            digits.append(square)
            rects.append((x, y, w, h))

        print(f"\n第一步检测结果: 总共 {len(contours)} 个轮廓, 通过过滤 {valid_contours} 个")

        # 如果检测到的数字太少，可能是条件太严格
        if len(rects) < 5:
            print(f"\n警告: 只检测到 {len(rects)} 个数字，尝试更宽松的检测...")
            # 重新检测，使用更宽松的条件
            digits, rects = [], []
            for i, cnt in enumerate(contours):
                x, y, w, h = cv2.boundingRect(cnt)
                area = cv2.contourArea(cnt)

                # 极度宽松的条件
                if w >= 2 and h >= 10 and area >= 50:
                    roi = binary_img[y:y + h, x:x + w]
                    side = max(w, h)
                    square = np.zeros((side, side), dtype=np.uint8)
                    top = (side - h) // 2
                    left = (side - w) // 2
                    square[top:top + h, left:left + w] = roi
                    square = cv2.resize(square, (28, 28))
                    square = cv2.copyMakeBorder(square, 2, 2, 2, 2,
                                                cv2.BORDER_CONSTANT, value=0)
                    square = cv2.resize(square, (28, 28))
                    digits.append(square)
                    rects.append((x, y, w, h))
            print(f"宽松检测结果: 找到 {len(rects)} 个数字")

        # 第二步：在已检测数字之间寻找窄数字
        narrow_rects = self.detect_narrow_digits(binary_img, rects)

        # 处理新增的窄数字
        for narrow_rect in narrow_rects:
            x, y, w, h = narrow_rect
            # 检查是否与已有矩形重叠太多
            overlap_too_much = False
            for ex_rect in rects:
                ex_x, ex_y, ex_w, ex_h = ex_rect
                # 简单重叠检查
                if (abs(x - ex_x) < max(w, ex_w) and
                        abs(y - ex_y) < max(h, ex_h)):
                    overlap_ratio = min(w, ex_w) / max(w, ex_w)
                    if overlap_ratio > 0.7:
                        overlap_too_much = True
                        break

            if not overlap_too_much:
                roi = binary_img[y:y + h, x:x + w]
                # 等比例居中
                side = max(w, h)
                square = np.zeros((side, side), dtype=np.uint8)
                top = (side - h) // 2
                left = (side - w) // 2
                square[top:top + h, left:left + w] = roi
                # resize
                square = cv2.resize(square, (28, 28))
                # 可选细边框
                square = cv2.copyMakeBorder(square, 2, 2, 2, 2,
                                            cv2.BORDER_CONSTANT, value=0)
                square = cv2.resize(square, (28, 28))
                digits.append(square)
                rects.append((x, y, w, h))
                print(f"  添加窄数字: 位置({x},{y}), 尺寸{w}x{h}")

        print(f"第二步窄数字检测: 新增 {len(narrow_rects)} 个窄数字")
        print(f"最终总共检测到 {len(rects)} 个数字")

        # 从左到右排序
        if rects:
            idx = np.argsort([r[0] for r in rects])
            digits = [digits[i] for i in idx]
            rects = [rects[i] for i in idx]

            # 打印排序后的结果
            print("\n排序后的数字位置:")
            for i, rect in enumerate(rects):
                x, y, w, h = rect
                gap_info = ""
                if i < len(rects) - 1:
                    next_x = rects[i + 1][0]
                    gap = next_x - (x + w)
                    gap_info = f", 与下一个数字间距: {gap}px"
                print(f"  数字 {i + 1}: 位置({x},{y}), 尺寸{w}x{h}, 宽高比{w / h:.2f}{gap_info}")

        return digits, rects

    # ========== 修改：可视化函数，将所有中文改为英文 ==========
    def visualize_segmentation(self, original_img, binary_img, digit_rects):
        """
        可视化数字分割结果，在原始图片上绘制框选区域
        """
        # 创建彩色图像用于可视化
        if len(original_img.shape) == 2:
            color_img = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)
        else:
            color_img = original_img.copy()

        # 创建二值图像的可视化版本
        if len(binary_img.shape) == 2:
            color_binary = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
        else:
            color_binary = binary_img.copy()

        print(f"\n分割结果可视化:")
        print(f"找到 {len(digit_rects)} 个数字区域")

        # 分析每个数字的宽度，区分常规数字和窄数字
        widths = [w for _, _, w, _ in digit_rects]
        avg_width = np.mean(widths) if widths else 0

        print(f"平均宽度: {avg_width:.1f}px")

        # 在原始图片上绘制框选区域
        for i, (x, y, w, h) in enumerate(digit_rects):
            # 根据宽度判断数字类型
            if w < avg_width * 0.5:  # 窄数字（如数字1）
                color = (0, 0, 255)  # 红色表示窄数字
                digit_type = "Narrow"
            else:
                color = (0, 255, 0)  # 绿色表示常规数字
                digit_type = "Normal"

            # 绘制矩形框
            cv2.rectangle(color_img, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(color_binary, (x, y), (x + w, y + h), color, 2)

            # 添加标签 - 使用英文
            label = f'D{i + 1}'
            cv2.putText(color_img, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(color_binary, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            print(f"  数字 {i + 1}: {digit_type}, 位置({x},{y}), "
                  f"尺寸{w}x{h}, 宽高比{w / h:.2f}")

        # 显示对比图 - 全部使用英文
        fig = plt.figure(figsize=(15, 8))

        # 原始图片+框选
        plt.subplot(2, 3, 1)
        plt.imshow(cv2.cvtColor(color_img, cv2.COLOR_BGR2RGB))
        plt.title(f'Original Image with Boxes\n{len(digit_rects)} digits found')
        plt.axis('off')

        # 二值图像+框选
        plt.subplot(2, 3, 2)
        plt.imshow(cv2.cvtColor(color_binary, cv2.COLOR_BGR2RGB))
        plt.title('Binary Image with Boxes\n(Red: Narrow, Green: Normal)')
        plt.axis('off')

        # 原始图片
        plt.subplot(2, 3, 3)
        plt.imshow(original_img, cmap='gray')
        plt.title('Original (Grayscale)')
        plt.axis('off')

        # 二值图像
        plt.subplot(2, 3, 4)
        plt.imshow(binary_img, cmap='gray')
        plt.title('Binary (OTSU)')
        plt.axis('off')

        # 显示每个框选区域的细节
        if digit_rects:
            # 计算所有区域的统计信息
            widths = [w for _, _, w, _ in digit_rects]
            heights = [h for _, _, _, h in digit_rects]
            aspect_ratios = [w / h for _, _, w, h in digit_rects]

            # 统计图表 - 使用英文
            plt.subplot(2, 3, 5)
            positions = np.arange(len(digit_rects))
            plt.bar(positions - 0.2, widths, 0.4, label='Width', alpha=0.8)
            plt.bar(positions + 0.2, heights, 0.4, label='Height', alpha=0.8)
            plt.xlabel('Digit Index')
            plt.ylabel('Pixels')
            plt.title('Width/Height of Each Digit')
            plt.legend()
            plt.grid(True, alpha=0.3)

            # 宽高比图表 - 使用英文
            plt.subplot(2, 3, 6)
            # 用不同颜色标记窄数字
            colors = ['red' if w < avg_width * 0.5 else 'blue'
                      for w in widths]
            plt.bar(range(len(aspect_ratios)), aspect_ratios,
                    alpha=0.7, color=colors)
            plt.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Ratio=0.5')
            plt.xlabel('Digit Index')
            plt.ylabel('Aspect Ratio (W/H)')
            plt.title('Aspect Ratios of Digits\n(Red: Narrow digits)')
            plt.legend()
            plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('segmentation_visualization.png', dpi=150, bbox_inches='tight')
        plt.show()

        # 单独保存框选图片
        cv2.imwrite('segmented_original.jpg', color_img)
        cv2.imwrite('segmented_binary.jpg', color_binary)
        print("分割可视化已保存为: segmentation_visualization.png")
        print("框选图片已保存为: segmented_original.jpg, segmented_binary.jpg")

    # -------------------- 识别 --------------------
    def recognize_student_id(self, image_path):
        print(f'\n识别图片: {image_path}')
        self.load_model()
        digit_images, _, _ = self.preprocess_image_simple(image_path)
        if not digit_images:
            print('错误: 未能提取数字')
            return [], []
        digits, confs = self.recognize_digits_batch(digit_images)
        self.display_final_result(digits, confs, digit_images)
        return digits, confs

    def recognize_digits_batch(self, digit_images):
        self.model.eval()
        digits, confs = [], []
        with torch.no_grad():
            for i, d in enumerate(digit_images):
                tensor = self.transform(Image.fromarray(d)).unsqueeze(0).to(self.device)
                out = self.model(tensor)
                prob = torch.softmax(out, dim=1)
                conf, pred = torch.max(prob, 1)
                digits.append(pred.item())
                confs.append(conf.item())
                print(f'数字 {i + 1}: 预测={pred.item()}  置信度={conf.item():.4f}')
        return digits, confs

    # ========== 修改：最终结果显示函数，将中文改为英文 ==========
    def display_final_result(self, digits, confs, digit_images):
        n = len(digits)
        if n == 0:
            return
        cols = min(10, n)
        rows = (n + cols - 1) // cols
        plt.figure(figsize=(max(15, cols * 2), rows * 2 + 3))
        for i in range(n):
            plt.subplot(rows + 1, cols, i + 1)
            plt.imshow(digit_images[i], cmap='gray')
            plt.title(f'{i + 1}: {digits[i]}  {confs[i]:.2f}'), plt.axis('off')

        plt.subplot(rows + 1, 1, rows + 1)
        plt.axis('off')
        stu_id = ''.join(map(str, digits))
        avg_conf = np.mean(confs) if confs else 0

        # 修改为英文显示
        text = f'Recognized Student ID: {stu_id}\nDigits Count: {n}\nAverage Confidence: {avg_conf:.4f}'
        if n != 10:
            text += f'\nNote: Student ID usually has 10 digits, found {n}'

        plt.text(0.5, 0.5, text, fontsize=14, fontweight='bold', ha='center', va='center')
        plt.tight_layout()
        plt.savefig('final_result.png', dpi=150, bbox_inches='tight')
        plt.show()
        print('=' * 50)
        print(f'最终学号: {stu_id}  平均置信度: {avg_conf:.4f}')
        if n != 10:
            print(f'警告: 期望10位数字，实际找到{n}位')
        print('=' * 50)


# ========== 入口 ==========
def main():
    recognizer = HandwrittenDigitRecognizer()
    img_file = 'id.jpg'
    out_file = 'out.txt'

    if not os.path.exists(img_file):
        print(f'错误: 找不到 {img_file}')
        print('当前目录图片:')
        for f in os.listdir('.'):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                print('  -', f)
        return

    try:
        digits, confs = recognizer.recognize_student_id(img_file)
        stu_id = ''.join(map(str, digits))

        # out.txt文件保持英文不变（根据你原来的要求）
        with open(out_file, 'w', encoding='utf-8') as f:
            f.write(f'Recognized Student ID: {stu_id}\n\n')
            f.write('Digit\tPred\tConfidence\n')
            f.write('--------------------------\n')
            for i, (d, c) in enumerate(zip(digits, confs), 1):
                f.write(f'{i}\t{d}\t{c:.4f}\n')
            f.write(f'\nAverage Confidence: {np.mean(confs):.4f}\n')
            f.write(f'Total Digits: {len(digits)}\n')

        print(f'结果已写入 {out_file}')
        with open(out_file, encoding='utf-8') as f:
            print(f'\n{out_file} 内容:\n' + f.read())
    except Exception as e:
        print('错误:', e)
        import traceback
        traceback.print_exc()
        with open(out_file, 'w', encoding='utf-8') as f:
            f.write(f'Error: {e}\nNo student ID recognized.\n')


if __name__ == '__main__':
    main()