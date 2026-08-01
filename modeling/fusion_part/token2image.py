# import torch
# import torch.nn as nn
# from torchvision.utils import make_grid
# # from torch.utils.tensorboard import SummaryWriter
# import cv2
# import numpy as np


# # import matplotlib.pyplot as plt
# from PIL import Image


import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn

class TokenToHeatmap(nn.Module):
    def __init__(self, dim=512, patch_size=16, img_size=(256, 128), method="max"):
        """
        初始化 TokenToHeatmap 模块。
        :param dim: token 的嵌入维度 (D)
        :param patch_size: 每个 patch 的大小
        :param img_size: 原始图像的尺寸 (H, W)
        :param method: 聚合方法 ("max" 或 "mean")
        """
        super(TokenToHeatmap, self).__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.method = method

        # 计算 patch 数量
        self.num_patches_h = img_size[0] // patch_size
        self.num_patches_w = img_size[1] // patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w

    def forward(self, x):
        """
        输入:
            x: 形状为 (b, n, d)，即 (batch_size, num_patches, embedding_dim)
        输出:
            heatmap: 形状为 (b, 1, h, w)，即 (batch_size, 1, img_height, img_width)
        """
        b, n, d = x.shape
        assert n == self.num_patches, "Token数量与图像patch数量不匹配"

        # Step 1: 对每个 token 的 512 维特征进行聚合（最大值或平均值）
        if self.method == "max":
            aggregated = torch.max(x, dim=-1).values  # (b, n)
        elif self.method == "mean":
            aggregated = torch.mean(x, dim=-1)  # (b, n)
        else:
            raise ValueError("Unsupported aggregation method. Use 'max' or 'mean'.")

        # Step 2: 将聚合结果恢复为图像空间形状 (b, num_patches_h, num_patches_w)
        aggregated = aggregated.view(b, self.num_patches_h, self.num_patches_w)

        # Step 3: 插值到原始图像分辨率 (img_size)
        aggregated = aggregated.unsqueeze(1)  # (b, 1, num_patches_h, num_patches_w)
        heatmap = nn.functional.interpolate(
            aggregated,
            size=self.img_size,
            mode="bilinear",
            align_corners=False
        )  # (b, 1, img_height, img_width)

        return heatmap

#visualize_heatmap_with_transparency
def visualize_token_attention(images, features, mode, pre_fix, writer=None, epoch=None): #Person
    """
    将特征转换为透明的蓝红渐变热力图并覆盖在原图上。
    :param images: 原始图像路径列表
    :param features: 输入的特征张量 (b, n, d)
    :param mode: 可视化模式
    :param pre_fix: 图像路径前缀
    :param writer: TensorBoard writer
    :param epoch: 当前训练轮次
    """
    # 初始化 TokenToHeatmap 模块
    device = features.device
    token_to_heatmap = TokenToHeatmap(dim=512, patch_size=16, img_size=(256, 128), method="max").to(device)

    num_images_to_display = min(12, features.size(0))  # 最多显示 12 张图片
    features = features[:num_images_to_display]
    images = images[:num_images_to_display]

    num_rows = 2  # 显示网格的行数
    num_cols = 6  # 显示网格的列数
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 6))

    # 将特征转换为热力图
    heatmaps = token_to_heatmap(features)  # (b, 1, h, w)

    for i in range(num_images_to_display):
        # 加载原始图像
        if mode == 1 or mode == 0  or mode == 4 or mode == 7:
            prefix = pre_fix + 'RGB/'
        elif mode == 2 or mode == 10 or mode == 5 or mode == 8:
            prefix = pre_fix + 'NI/'
        elif mode == 3 or mode == 11 or mode == 6 or mode == 9:
            prefix = pre_fix + 'TI/'
        image = Image.open(prefix + images[i])
        original_image = image.resize((128, 256))  # 调整大小为 128x256
        original_np = np.array(original_image) / 255.0  # 归一化到 [0, 1]

        # 获取热力图
        # heatmap = heatmaps[i].squeeze().cpu().numpy()  # (h, w)
        heatmap = heatmaps[i].squeeze().detach().cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())  # 归一化到 [0, 1]

        # # 创建热力图的颜色映射（蓝红渐变）
        # cmap = plt.cm.get_cmap('coolwarm')
        # heatmap_colored = cmap(heatmap)[:, :, :3]  # (h, w, 3)，去掉 alpha 通道
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # 创建热力图的颜色映射（蓝绿黄红渐变）
        cmap = plt.cm.get_cmap('jet')  # 使用 jet 颜色映射，它提供了从蓝到绿到黄再到红的变化
        heatmap_colored = cmap(heatmap)[:, :, :3]  # (h, w, 3)，去掉 alpha 通道
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        # 将热力图覆盖到原图上，并设置透明度
        alpha = 0.5  # 热力图透明度
        overlaid_image = (1 - alpha) * original_np + alpha * heatmap_colored
        if mode == 0 or mode == 10 or mode == 11:
            # overlaid_image = original_np
            overlaid_image = np.array(original_image)
        else:
            overlaid_image = np.clip(overlaid_image, 0, 1)  # 确保像素值在 [0, 1] 范围内

        # 显示结果
        row = i // num_cols
        col = i % num_cols
        axes[row, col].imshow(overlaid_image)
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.show()
    

    # 如果提供了 TensorBoard writer，则保存图像
    if writer is not None:
        if mode == 0:
            sign = 'Original_rgb'
        elif mode == 1:
            sign = 'RGB'
        elif mode == 2:
            sign = 'NIR'
        elif mode == 3:
            sign = 'TIR'
        elif mode == 4:
            sign = 'RGB after SEM'
        elif mode == 5:
            sign = 'NIR after SEM'
        elif mode == 6:
            sign = 'TIR after SEM'
        elif mode == 7:
            sign = 'RGB after MVP'
        elif mode == 8:
            sign = 'NIR after MVP'
        elif mode == 9:
            sign = 'TIR after MVP'
        elif mode == 10:
            sign = 'Original_NI'
        elif mode == 11:
            sign = 'Original_TI'
        writer.add_figure('Person_Token_Select_' + sign, fig, global_step=epoch)

    plt.close()



#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
def visualize_token_attention_c(images, features, mode, pre_fix, writer=None, epoch=None): #CAR
    """
    将特征转换为透明的蓝红渐变热力图并覆盖在原图上。
    :param images: 原始图像路径列表
    :param features: 输入的特征张量 (b, n, d)
    :param mode: 可视化模式
    :param pre_fix: 图像路径前缀
    :param writer: TensorBoard writer
    :param epoch: 当前训练轮次
    """
    # 初始化 TokenToHeatmap 模块
    device = features.device
    token_to_heatmap = TokenToHeatmap(dim=512, patch_size=16, img_size=(128, 256), method="max").to(device)

    num_images_to_display = min(12, features.size(0))  # 最多显示 12 张图片
    features = features[:num_images_to_display]
    images = images[:num_images_to_display]

    

    num_rows = 2  # 显示网格的行数
    num_cols = 6  # 显示网格的列数
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 6))

    # 将特征转换为热力图
    heatmaps = token_to_heatmap(features)  # (b, 1, h, w)


    
    for i in range(num_images_to_display):
        # 加载原始图像
        #~~~~~~~~~~~~~~~~~~~~~~~~~~
        regions = {
            "RGB": (0, 0, 256, 128),        # 第一个子图
            "NIR": (256, 0, 512, 128),      # 第二个子图
            "TIR": (512, 0, 768, 128)       # 第三个子图
        }
        #~~~~~~~~~~~~~~~~~~~~~~~~~~
        image = Image.open(pre_fix + images[i])
        if mode == 1 or mode == 0  or mode == 4 or mode == 7:
            original_image = image.crop(regions["RGB"])
        elif mode == 2 or mode == 5 or mode == 10 or mode == 8:
            original_image = image.crop(regions["NIR"])
        elif mode == 3 or mode == 11 or mode == 6 or mode == 9:
            original_image = image.crop(regions["TIR"])
        
        original_np = np.array(original_image) / 255.0  # 归一化到 [0, 1]
        #~~~~~~~~~~~~~~~~~~~~~~~~~~


        # print("mode= ",mode)
        # if mode == 1 or mode == 0 or mode ==10 or mode == 4:
        #     prefix = pre_fix + 'RGB/'
        # elif mode == 2 or mode == 10 or mode == 5:
        #     prefix = pre_fix + 'NI/'
        # elif mode == 3 or mode == 11 or mode == 6:
        #     prefix = pre_fix + 'TI/'
        # image = Image.open(prefix + images[i])
        # original_image = image.resize((128, 256))  # 调整大小为 128x256
        # original_np = np.array(original_image) / 255.0  # 归一化到 [0, 1]

        # 获取热力图
        # heatmap = heatmaps[i].squeeze().cpu().numpy()  # (h, w)
        heatmap = heatmaps[i].squeeze().detach().cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())  # 归一化到 [0, 1]

        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # # 创建热力图的颜色映射（蓝红渐变）
        # cmap = plt.cm.get_cmap('coolwarm')
        # heatmap_colored = cmap(heatmap)[:, :, :3]  # (h, w, 3)，去掉 alpha 通道
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # 创建热力图的颜色映射（蓝绿黄红渐变）
        cmap = plt.cm.get_cmap('jet')  # 使用 jet 颜色映射，它提供了从蓝到绿到黄再到红的变化
        heatmap_colored = cmap(heatmap)[:, :, :3]  # (h, w, 3)，去掉 alpha 通道
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # from matplotlib.colors import LinearSegmentedColormap
        # # 定义一个更鲜艳的自定义颜色映射
        # # 使用更亮的蓝色、绿色、黄色和红色
        # bright_cmap = LinearSegmentedColormap.from_list('bright_cmap', 
        #                                             [(0, '#0000FF'),    # 亮蓝
        #                                                 (0.33, '#00FF00'),  # 亮绿
        #                                                 (0.66, '#FFFF00'),  # 亮黄
        #                                                 (1, '#FF0000')],    # 亮红
        #                                             N=256)

        # cmap = bright_cmap
        # heatmap_colored = cmap(heatmap)[:, :, :3]
        #~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

        # 将热力图覆盖到原图上，并设置透明度
        alpha = 0.5  # 热力图透明度
        overlaid_image = (1 - alpha) * original_np + alpha * heatmap_colored
        if mode == 0 or mode == 10 or mode == 11:
            overlaid_image = original_np
        else:
            overlaid_image = np.clip(overlaid_image, 0, 1)  # 确保像素值在 [0, 1] 范围内

        # 显示结果
        row = i // num_cols
        col = i % num_cols
        axes[row, col].imshow(overlaid_image)
        axes[row, col].axis('off')

    plt.tight_layout()
    plt.show()
    

    # # 如果提供了 TensorBoard writer，则保存图像
    # if writer is not None:
    #     if mode == 0:
    #         sign = 'Original'
    #     elif mode == 1:
    #         sign = 'RGB'
    #     elif mode == 2:
    #         sign = 'NIR'
    #     elif mode == 3:
    #         sign = 'TIR'
    #     elif mode == 4:
    #         sign = 'RGB after sfts'
    #     elif mode == 5:
    #         sign = 'NIR after sfts'
    #     elif mode == 6:
    #         sign = 'TIR after sfts'
    #     elif mode == 10:
    #         sign = 'NIR_o'
    #     elif mode == 11:
    #         sign = 'TIR_o'
    #     writer.add_figure('Car_Token_Select_' + sign, fig, global_step=epoch)

    # plt.close()
    # 如果提供了 TensorBoard writer，则保存图像
    if writer is not None:
        if mode == 0:
            sign = 'Original_rgb'
        elif mode == 1:
            sign = 'RGB'
            # print("@$$$$$")
        elif mode == 2:
            sign = 'NIR'
        elif mode == 3:
            sign = 'TIR'
        elif mode == 4:
            sign = 'RGB after SEM'
        elif mode == 5:
            sign = 'NIR after SEM'
        elif mode == 6:
            sign = 'TIR after SEM'
        elif mode == 7:
            sign = 'RGB after MVP'
            # print("@@@@@@@@")
        elif mode == 8:
            sign = 'NIR after MVP'
        elif mode == 9:
            sign = 'TIR after MVP'
        elif mode == 10:
            sign = 'Original_NI'
        elif mode == 11:
            sign = 'Original_TI'
        writer.add_figure('CAR_Token_Select_' + sign, fig, global_step=epoch)

    plt.close()


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# class TokenToHeatmap(nn.Module):
#     def __init__(self, dim=512, patch_size=16, img_size=(256, 128), method="max"):
#         """
#         初始化 TokenToHeatmap 模块。
#         :param dim: token 的嵌入维度 (D)
#         :param patch_size: 每个 patch 的大小
#         :param img_size: 原始图像的尺寸 (H, W)
#         :param method: 聚合方法 ("max" 或 "mean")
#         """
#         super(TokenToHeatmap, self).__init__()
#         self.patch_size = patch_size
#         self.img_size = img_size
#         self.method = method

#         # 计算 patch 数量
#         self.num_patches_h = img_size[0] // patch_size
#         self.num_patches_w = img_size[1] // patch_size
#         self.num_patches = self.num_patches_h * self.num_patches_w

#     def forward(self, x):
#         """
#         输入:
#             x: 形状为 (b, n, d)，即 (batch_size, num_patches, embedding_dim)
#         输出:
#             heatmap: 形状为 (b, 1, h, w)，即 (batch_size, 1, img_height, img_width)
#         """
#         b, n, d = x.shape
#         assert n == self.num_patches, "Token数量与图像patch数量不匹配"

#         # Step 1: 对每个 token 的 512 维特征进行聚合（最大值或平均值）
#         if self.method == "max":
#             aggregated = torch.max(x, dim=-1).values  # (b, n)
#         elif self.method == "mean":
#             aggregated = torch.mean(x, dim=-1)  # (b, n)
#         else:
#             raise ValueError("Unsupported aggregation method. Use 'max' or 'mean'.")

#         # Step 2: 将聚合结果恢复为图像空间形状 (b, num_patches_h, num_patches_w)
#         aggregated = aggregated.view(b, self.num_patches_h, self.num_patches_w)

#         # Step 3: 插值到原始图像分辨率 (img_size)
#         aggregated = aggregated.unsqueeze(1)  # (b, 1, num_patches_h, num_patches_w)
#         heatmap = nn.functional.interpolate(
#             aggregated,
#             size=self.img_size,
#             mode="bilinear",
#             align_corners=False
#         )  # (b, 1, img_height, img_width)

#         return heatmap
    



###################################################################################################################
# def visualize_token_attention(RGB_feat, NIR_feat=None, TIR_feat=None, mask_processed=None, img_path=None,
#                               writer=None, epoch=None):
#     """
#     可视化模型关注的 token。
#     """
#     device = RGB_feat.device
#     # 初始化 TokenToImage 模块
#     # token_to_image = TokenToHeatmap(dim=512, patch_size=16, img_size=(256, 128), channels=3).to(device)
#     # token_to_image = TokenToHeatmap(dim=512, patch_size=16, img_size=(256, 128), method="max").to(device)
#     token_to_image = TokenToHeatmap(dim=512, patch_size=16, img_size=(256, 128), method="max").to(device)
#     # 选取前几个样本进行可视化
#     num_samples_to_display = min(12, RGB_feat.size(0))  # 最多显示 12 个样本
#     RGB_feat = RGB_feat[:num_samples_to_display]
#     if NIR_feat is not None:
#         NIR_feat = NIR_feat[:num_samples_to_display]
#     if TIR_feat is not None:
#         TIR_feat = TIR_feat[:num_samples_to_display]

#     # Step 1: 将 token 转换为图像
#     RGB_images = token_to_image(RGB_feat)  # (b, c, w, h)
#     if NIR_feat is not None:
#         NIR_images = token_to_image(NIR_feat)
#     if TIR_feat is not None:
#         TIR_images = token_to_image(TIR_feat)

#     # Step 2: 将图像合并成网格
#     grid_RGB = make_grid(RGB_images, nrow=6, normalize=True, scale_each=True)
#     if NIR_feat is not None:
#         grid_NIR = make_grid(NIR_images, nrow=6, normalize=True, scale_each=True)
#     if TIR_feat is not None:
#         grid_TIR = make_grid(TIR_images, nrow=6, normalize=True, scale_each=True)

#     # Step 3: 将结果写入 TensorBoard
#     if writer is not None:
#         writer.add_image('RGB_Visualization_ps6', grid_RGB, global_step=epoch)
#         if NIR_feat is not None:
#             writer.add_image('NIR_Visualization_ps6', grid_NIR, global_step=epoch)
#         if TIR_feat is not None:
#             writer.add_image('TIR_Visualization_ps6', grid_TIR, global_step=epoch)
######################################################################################################
# # 假设 RGB_feat 是形状为 (64, 128, 512) 的特征张量
# RGB_feat = torch.randn(64, 128, 512)
# NIR_feat = torch.randn(64, 128, 512)
# TIR_feat = torch.randn(64, 128, 512)

# # 初始化 TensorBoard writer
# writer = SummaryWriter(log_dir='./logs')

# # 调用可视化函数
# visualize_token_attention(
#     RGB_feat=RGB_feat,
#     NIR_feat=NIR_feat,
#     TIR_feat=TIR_feat,
#     writer=writer,
#     epoch=10
# )

# # 关闭 writer
# writer.close()


# import torch
# import numpy as np
# import cv2
# from pytorch_grad_cam import GradCAM
# from pytorch_grad_cam.utils.image import show_cam_on_image

# # 假设您已经有一个 (B, N, D) 形状的特征张量
# # features: (B, N, D)
# # rgb_img: 输入图像 (H, W, 3)，归一化到 [0, 1]

# def reshape_transform_vit(features, height=16, width=8):
#     """
#     将 (B, N, D) 形状的特征转换为适合 Grad-CAM 的形状 (B, D, H, W)。
#     :param features: 输入特征 (B, N, D)
#     :param height: 特征图的高度（例如 16）
#     :param width: 特征图的宽度（例如 8）
#     :return: 转换后的特征 (B, D, H, W)
#     """
#     B, N, D = features.shape
#     # 去掉 class token
#     if N==129:
#         features = features[:, 1:, :]
#     # 恢复空间形状
#     features = features.reshape(B, height, width, D)
#     # 调整通道顺序
#     features = features.permute(0, 3, 1, 2)  # (B, D, H, W)
#     return features


# # 示例：加载预训练模型和目标层
# class YourModel(torch.nn.Module):
#     def __init__(self):
#         super(YourModel, self).__init__()
#         # 假设您的模型是一个简单的线性层
#         self.fc = torch.nn.Linear(768, 10)  # 示例

#     def forward(self, x):
#         return self.fc(x[:, 0, :])  # 使用 class token 进行分类


# model = YourModel()
# model.eval()

# # 定义目标层（假设是模型的最后一层）
# target_layer = [model.fc]  # 替换为您模型的实际目标层

# # 初始化 Grad-CAM
# cam = GradCAM(model=model, target_layers=target_layer, reshape_transform=reshape_transform_vit)

# # 输入图像（示例）
# rgb_img = cv2.imread("your_image_path")[:, :, ::-1]  # 读取图像并转换为 RGB 格式
# rgb_img = cv2.resize(rgb_img, (128, 256))  # 调整为 256x128
# rgb_img = np.float32(rgb_img) / 255  # 归一化到 [0, 1]

# # 假设您已经有了 (B, N, D) 形状的特征
# features = torch.randn(1, 129, 768)  # 示例 (B=1, N=129, D=768)

# # 生成热力图
# grayscale_cam = cam(input_tensor=features, target_category=None)

# # 可视化结果
# cam_image = show_cam_on_image(rgb_img, grayscale_cam[0, :], use_rgb=True)
# cv2.imwrite('vit_gradcam.jpg', cam_image[:, :, ::-1])  # 保存为 BGR 格式


