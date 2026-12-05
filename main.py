import torch
from pymilvus.model.hybrid import BGEM3EmbeddingFunction

print("torch 版本：", torch.__version__)
print("是否支持 MPS：", torch.backends.mps.is_available())
print("MPS 是否构建成功：", torch.backends.mps.is_built())

if torch.backends.mps.is_available():
    device = torch.device("mps")
    x = torch.randn(3, 3).to(device)
    print("测试 tensor 设备：", x.device)
else:
    print("MPS 不可用，将使用 CPU")

ef = BGEM3EmbeddingFunction(
    model_name="/Users/kele/models/bge-m3-mlx-fp16",
    device="mps",
    use_fp16=True,
)
print("load ok")
