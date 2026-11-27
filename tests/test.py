import torch
from models.flow import rescale_flow, upsample2d

f = torch.full((1, 2, 2, 2), 10.)      # 2×2 的光流，每个位移都是 10
ref = torch.zeros(1, 1, 4, 4)           # 目标尺寸 4×4，即放大一倍

print(rescale_flow(upsample2d(f, ref), ref.size(3), ref.size(2))[0, 0])  # 现在的写法：全是 10
print(upsample2d(rescale_flow(f, ref.size(3), ref.size(2)), ref)[0, 0])  # 换顺序后：全是 20