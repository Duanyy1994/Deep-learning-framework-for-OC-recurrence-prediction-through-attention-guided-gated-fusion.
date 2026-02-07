import torch
import numpy as np
import cv2
from data.dataset import build_dataloader
from model.survival_model import OvarianSurvivalModel
from model.grad_cam import GradCAM, overlay_cam_on_image

# 配置参数（与run.py保持一致）
DATA_CFG = {
    'clinical_path': './data/clinical.csv',
    'wsi_dir': './data/wsi_features',
    'us_dir': './data/ultrasound_images'
}

MODEL_CFG = {
    'us_dim': 512,
    'wsi_dim': 768,
    'clinical_dim': 256
}

TRAIN_CFG = {
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'batch_size': 1  # 单样本推理
}

def main():
    # 加载数据加载器（取验证集第一个样本）
    val_loader = build_dataloader(mode='val', batch_size=1, **DATA_CFG)
    sample_batch = next(iter(val_loader))
    sample_batch = {k: v.to(TRAIN_CFG['device']) for k, v in sample_batch.items()}
    
    # 加载训练好的模型
    model = OvarianSurvivalModel(**MODEL_CFG)
    model.load_state_dict(torch.load('best_model.pth', map_location=TRAIN_CFG['device']))
    model.to(TRAIN_CFG['device'])
    
    # 初始化GRAD-CAM
    target_layer = model.get_cam_target_layer()
    grad_cam = GradCAM(model, target_layer)
    
    # 生成CAM热力图
    cam = grad_cam(sample_batch)
    cam = cam.squeeze().cpu().numpy()  # (512, 512)
    
    # 处理原始超声图像（反归一化）
    us_img = sample_batch['us'].squeeze().cpu().numpy()  # (3, 512, 512)
    us_img = np.transpose(us_img, (1, 2, 0))  # 转成HWC
    us_img = (us_img - us_img.min()) / (us_img.max() - us_img.min())  # 归一化到0-1
    us_img = np.uint8(255 * us_img)
    
    # 叠加CAM到原始图像
    overlay_img = overlay_cam_on_image(us_img, cam)
    
    # 保存结果
    cv2.imwrite('us_original.png', us_img)
    cv2.imwrite('us_cam.png', cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET))
    cv2.imwrite('us_overlay.png', overlay_img)
    print("GRAD-CAM结果已保存：")
    print("- 原始超声图像: us_original.png")
    print("- CAM热力图: us_cam.png")
    print("- 叠加后图像: us_overlay.png")

if __name__ == '__main__':
    main()