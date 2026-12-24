import torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
HERE = Path(__file__).parent

class Block(nn.Module):
    def __init__(s, i, o, stride):
        super().__init__()
        s.conv1 = nn.Conv2d(i, o, 3, stride, 1, bias=False); s.bn1 = nn.BatchNorm2d(o)
        s.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.bn2 = nn.BatchNorm2d(o)
        s.downsample = None if (stride == 1 and i == o) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(s, x):
        y = s.bn2(s.conv2(F.relu(s.bn1(s.conv1(x)))))
        return F.relu(y + (x if s.downsample is None else s.downsample(x)))

class ResUNet(nn.Module):
    """U-Net with a ResNet-34 encoder (ImageNet weights). First layer for N channels = mean RGB filter copied N times, scaled 3/N."""
    def __init__(s, cin, ncls, pretrained=True):
        super().__init__()
        s.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); s.bn1 = nn.BatchNorm2d(64)
        def layer(i, o, n, st): return nn.Sequential(Block(i, o, st), *[Block(o, o, 1) for _ in range(n - 1)])
        s.layer1 = layer(64, 64, 3, 1); s.layer2 = layer(64, 128, 4, 2); s.layer3 = layer(128, 256, 6, 2); s.layer4 = layer(256, 512, 3, 2)
        if pretrained:
            sd = torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/resnet34-b627a593.pth", model_dir=str(HERE / "weights"))
            miss = s.load_state_dict({k: v for k, v in sd.items() if not k.startswith("fc.")}, strict=True)
        if cin != 3:
            w = s.conv1.weight.data.mean(1, keepdim=True).repeat(1, cin, 1, 1) * (3.0 / cin)
            s.conv1 = nn.Conv2d(cin, 64, 7, 2, 3, bias=False); s.conv1.weight.data = w
        def up(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                           nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        s.d4 = up(512 + 256, 256); s.d3 = up(256 + 128, 128); s.d2 = up(128 + 64, 64); s.d1 = up(64 + 64, 64); s.d0 = up(64, 32)
        s.head = nn.Conv2d(32, ncls, 1)
    def forward(s, x):
        c1 = F.relu(s.bn1(s.conv1(x))); c2 = s.layer1(F.max_pool2d(c1, 3, 2, 1)); c3 = s.layer2(c2); c4 = s.layer3(c3); c5 = s.layer4(c4)
        u = lambda a: F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False)
        y = s.d4(torch.cat([u(c5), c4], 1)); y = s.d3(torch.cat([u(y), c3], 1)); y = s.d2(torch.cat([u(y), c2], 1)); y = s.d1(torch.cat([u(y), c1], 1))
        return s.head(s.d0(u(y)))

