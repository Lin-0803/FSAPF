
import torch

def svd_reconstruct_image_by_energy(image_tensor, energy_threshold):
    """
    基于奇异值能量累积贡献率重建图像
    
    Args:
        image_tensor: 输入图像张量
        energy_threshold: 能量累积阈值 (如 0.90, 0.99, 0.999)
    
    Returns:
        reconstructed_image: 重建的图像张量
        k: 使用的奇异值数量
    """
    # 转换为 2D 张量
    image_flat = image_tensor.view(image_tensor.size(0), -1)
    
    # 进行奇异值分解（SVD）
    U, S, V = torch.svd(image_flat)
    
    # 计算每个奇异值的能量贡献（奇异值的平方）
    energy = S ** 2
    
    # 计算总能量
    total_energy = torch.sum(energy)
    
    # 计算累积能量贡献率
    cumulative_energy = torch.cumsum(energy, dim=0)
    cumulative_ratio = cumulative_energy / total_energy
    
    # 找到达到能量阈值的 k 值（确保设备一致）
    threshold_tensor = torch.tensor([energy_threshold], device=image_tensor.device)
    k = torch.searchsorted(cumulative_ratio, threshold_tensor).item() + 1
    
    # 确保 k 不超过奇异值的数量
    k = min(k, len(S))
    
    # 使用选定的 k 值重建图像
    reconstructed_flat = torch.mm(U[:, :k] * S[:k], V[:, :k].t())
    reconstructed_image = reconstructed_flat.view_as(image_tensor)
    
    # 调整值范围并转换为整数张量
    reconstructed_image = torch.clamp(reconstructed_image, 0, 1)
    reconstructed_image = (reconstructed_image * 255).byte()
    
    return reconstructed_image, k


def get_labelsvd(img):
    """
    基于能量累积贡献率获取不同阈值下的 SVD重建图像
    
    Args:
        img: 输入图像张量
    
    Returns:
        labels: 包含不同能量阈值下重建图像的列表
        k_values: 使用的 k 值列表
    """
    # 定义能量累积阈值
    energy_thresholds = [0.90, 0.99, 0.999]
    
    labels = []
    k_values = []
    
    for threshold in energy_thresholds:
        reconstructed_image, k = svd_reconstruct_image_by_energy(img, threshold)
        labels.append(reconstructed_image)
        k_values.append(k)
    
    return labels, k_values


def get_labelsvd_with_k_info(img):
    """
    获取 SVD重建图像及详细的 k 值信息
    
    Args:
        img: 输入图像张量
    
    Returns:
        result_dict: 包含重建图像和详细信息的字典
    """
    energy_thresholds = [0.90, 0.99, 0.999]
    
    result_dict = {
        'images': [],
        'thresholds': energy_thresholds.copy(),
        'k_values': [],
        'energy_info': {}
    }
    
    # 先进行 SVD 分解获取能量信息
    image_flat = img.view(img.size(0), -1)
    U, S, V = torch.svd(image_flat)
    energy = S ** 2
    total_energy = torch.sum(energy)
    cumulative_energy = torch.cumsum(energy, dim=0)
    
    for threshold in energy_thresholds:
        reconstructed_image, k = svd_reconstruct_image_by_energy(img, threshold)
        result_dict['images'].append(reconstructed_image)
        result_dict['k_values'].append(k)
        
        # 记录能量信息
        actual_ratio = cumulative_energy[k-1] / total_energy if k > 0 else 0
        result_dict['energy_info'][f'{threshold*100:.1f}%'] = {
            'threshold': threshold,
            'k_used': k.item() if isinstance(k, torch.Tensor) else k,
            'actual_cumulative_ratio': actual_ratio.item()
        }
    
    return result_dict


# if __name__ == '__main__':
#     # 测试示例
#     # 创建一个模拟的图像张量 (假设是单通道 256x256)
#     test_img = torch.rand(1, 256, 256)
#
#     # 方法 1: 简单调用
#     labels, k_values = get_labelsvd(test_img)
#     print(f"使用 k 值：{k_values}")
#     print(f"重建图像数量：{len(labels)}")
#
#     # 方法 2: 获取详细信息
#     result = get_labelsvd_with_k_info(test_img)
#     print("\n详细信息:")
#     for threshold, info in result['energy_info'].items():
#         print(f"{threshold}: k={info['k_used']}, 实际累积比={info['actual_cumulative_ratio']:.4f}")
