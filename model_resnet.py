import torch
import torch.nn as nn
import torchvision.models as models


class ResNetClassifier(nn.Module):
    def __init__(self, num_classes=5, pretrained=True, freeze_backbone=False, freeze_until=None):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            self._freeze_backbone()
        elif freeze_until is not None:
            self._freeze_until(freeze_until)

        self._init_fc()

    def _freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def _freeze_until(self, layer_name):
        freeze = True
        for name, param in self.backbone.named_parameters():
            if name.startswith(layer_name):
                freeze = False
            param.requires_grad = not freeze

    def _init_fc(self):
        nn.init.xavier_uniform_(self.backbone.fc.weight)
        nn.init.zeros_(self.backbone.fc.bias)

    def forward(self, x):
        return self.backbone(x)

    def get_param_groups(self, lr_backbone, lr_fc):
        backbone_params = []
        fc_params = []
        for name, param in self.backbone.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith('fc.'):
                fc_params.append(param)
            else:
                backbone_params.append(param)
        return [
            {'params': backbone_params, 'lr': lr_backbone},
            {'params': fc_params, 'lr': lr_fc},
        ]


def build_resnet(num_classes=5, pretrained=True, fine_tune='full'):
    if fine_tune == 'freeze_all':
        return ResNetClassifier(num_classes, pretrained=pretrained, freeze_backbone=True)
    elif fine_tune == 'freeze_partial':
        return ResNetClassifier(num_classes, pretrained=pretrained, freeze_until='layer4')
    else:
        return ResNetClassifier(num_classes, pretrained=pretrained, freeze_backbone=False)