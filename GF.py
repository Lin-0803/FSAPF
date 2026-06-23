import cv2
import numpy as np
import matplotlib.pyplot as plt


def compute_gradient(image):
    # 转为灰度图像
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 使用 Sobel 算子计算 X 方向和 Y 方向的梯度
    grad_x = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)

    # 计算梯度的幅度
    grad_magnitude = cv2.magnitude(grad_x, grad_y)

    return grad_x, grad_y, grad_magnitude


def blend_gradients(grad1, grad2, alpha=0.5):
    # 融合梯度（加权平均）
    blended_grad = alpha * grad1 + (1 - alpha) * grad2
    return blended_grad


def reconstruct_image_from_gradient(grad_x, grad_y):
    # 从梯度重建图像
    grad_magnitude = cv2.magnitude(grad_x, grad_y)

    # 归一化到 0-255
    grad_magnitude = np.uint8(np.clip(grad_magnitude, 0, 255))

    return grad_magnitude


# 读取两张图片
image1 = cv2.imread('image1.jpg')
image2 = cv2.imread('image2.jpg')

# 确保两张图片尺寸一致
if image1.shape != image2.shape:
    raise ValueError("两张图片的尺寸不相同，请使用相同尺寸的图片")

# 计算第一张图片的梯度
grad_x1, grad_y1, grad_mag1 = compute_gradient(image1)

# 计算第二张图片的梯度
grad_x2, grad_y2, grad_mag2 = compute_gradient(image2)

# 对两张图片的梯度进行融合
blended_grad_x = blend_gradients(grad_x1, grad_x2)
blended_grad_y = blend_gradients(grad_y1, grad_y2)

# 使用融合后的梯度重建图像
blended_image = reconstruct_image_from_gradient(blended_grad_x, blended_grad_y)

# 显示结果
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image1, cv2.COLOR_BGR2RGB))
plt.title('Image 1')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(cv2.cvtColor(image2, cv2.COLOR_BGR2RGB))
plt.title('Image 2')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(blended_image, cmap='gray')
plt.title('Blended Gradients')
plt.axis('off')

plt.show()

# 保存结果
cv2.imwrite('blended_image.jpg', blended_image)
