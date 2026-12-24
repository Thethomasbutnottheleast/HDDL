"""Le seul modèle du projet : ResNet-20 sur CIFAR (Frankle & Carbin 2019, section 4)."""
import torch.nn as nn


class BasicBlock(nn.Module):
    """Bloc résiduel : conv3x3-BN-ReLU-conv3x3-BN, + raccourci (conv 1x1 + BN si la taille change)."""

    def __init__(self, f_in, f_out, downsample):
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv2d(f_in, f_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(f_out)
        self.conv2 = nn.Conv2d(f_out, f_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(f_out)
        if downsample or f_in != f_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(f_in, f_out, 1, stride=stride, bias=False), nn.BatchNorm2d(f_out))
        else:
            self.shortcut = nn.Sequential()
        self.act = nn.ReLU()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ResNet20(nn.Module):
    """ResNet-20 pour CIFAR (He et al. 2016), celui que Frankle & Carbin appellent « ResNet-18 ».

    1 conv (16 filtres), puis 3 étages de 3 blocs (16, 32, 64 filtres), average pooling, sortie num_classes.
    Environ 270 000 poids, presque tous dans les convolutions. Initialisation de He (kaiming normal),
    comme dans le code de Frankle (open_lth). Les paramètres de batch norm ne sont jamais élagués.
    """

    def __init__(self, num_classes=10, widths=(16, 32, 64), blocks_per_stage=3):
        super().__init__()
        self.conv = nn.Conv2d(3, widths[0], 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(widths[0])
        layers, f_in = [], widths[0]
        for s, w in enumerate(widths):
            for b in range(blocks_per_stage):
                layers.append(BasicBlock(f_in, w, downsample=(s > 0 and b == 0)))
                f_in = w
        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out = nn.Linear(widths[-1], num_classes)
        self.act = nn.ReLU()
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        x = self.act(self.bn(self.conv(x)))
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.out(x)


MODELS = {"resnet20": ResNet20}


def build_model(name, num_classes=10):
    return MODELS[name](num_classes=num_classes)


def prunable_names(model):
    """Noms des poids élagables : les poids (pas les biais) des couches Linear et Conv2d."""
    names = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, (nn.Linear, nn.Conv2d)):
            names.append(f"{mod_name}.weight")
    return names


def output_layer_name(model):
    return prunable_names(model)[-1]
