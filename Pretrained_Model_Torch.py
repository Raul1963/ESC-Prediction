import torch
import torch.nn as nn
from torchvision import models

class AudioEfficientNet(nn.Module):
    def __init__(self, num_classes, freeze_base=True):
        super(AudioEfficientNet, self).__init__()

        # 1. Load Pretrained EfficientNetV2-M
        # Weights='DEFAULT' is equivalent to weights='imagenet'
        weights = models.EfficientNet_V2_S_Weights.DEFAULT
        self.base_model = models.efficientnet_v2_s(weights=weights)

        # The 'features' part is the body (without the classifier)
        # EfficientNetV2-M output channels = 1280
        self.backbone_dim = 1280

        # 2. Dual Pooling Layers
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))

        # 3. Custom Head (Matches your Keras structure)
        # Concatenated dimension = 1280 (avg) + 1280 (max) = 2560

        self.bn1 = nn.BatchNorm1d(self.backbone_dim * 2)

        self.dense1 = nn.Linear(self.backbone_dim * 2, 512)
        self.swish1 = nn.SiLU() # SiLU is Swish
        self.dropout1 = nn.Dropout(0.3)

        self.dense2 = nn.Linear(512, 256)
        self.swish2 = nn.SiLU()
        self.dropout2 = nn.Dropout(0.2)

        self.output_layer = nn.Linear(256, num_classes)

        # Initialize custom layers
        self._init_weights()

        if freeze_base:
            self.freeze_backbone()

    def _init_weights(self):
        for m in [self.dense1, self.dense2, self.output_layer]:
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Base Model
        x = self.base_model.features(x) # (Batch, 1280, 7, 7)

        # Dual Pooling
        x_avg = self.avg_pool(x).flatten(1)
        x_max = self.max_pool(x).flatten(1)
        x = torch.cat([x_avg, x_max], dim=1) # (Batch, 2560)

        # Head
        x = self.bn1(x)

        x = self.dense1(x)
        x = self.swish1(x)
        x = self.dropout1(x)

        x = self.dense2(x)
        x = self.swish2(x)
        x = self.dropout2(x)

        return self.output_layer(x) # Return logits (CrossEntropyLoss handles softmax)

    def get_feature_extractor(self):
        """Returns the output of the dual pooling layer (before head)"""
        return FeatureExtractor(self)

    def freeze_backbone(self):
        for param in self.base_model.features.parameters():
            param.requires_grad = False

    def unfreeze_blocks(self, num_blocks_to_unfreeze=None):
        """
        Unfreezes the last N blocks of the EfficientNet features.
        If num_blocks_to_unfreeze is None, unfreezes everything.
        """
        total_blocks = len(self.base_model.features)

        if num_blocks_to_unfreeze is None:
            start_index = 0
        else:
            start_index = total_blocks - num_blocks_to_unfreeze
            if start_index < 0: start_index = 0

        # Enable grads for the selected blocks
        for i, child in enumerate(self.base_model.features.children()):
            if i >= start_index:
                for param in child.parameters():
                    param.requires_grad = True
            else:
                for param in child.parameters():
                    param.requires_grad = False

    def freeze_batch_norm(self):
        """Keeps Batch Normalization layers frozen (stat usage) during fine-tuning"""
        for module in self.base_model.features.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval() # Fixes running mean/var
                for param in module.parameters():
                    param.requires_grad = False

class FeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        x = self.model.base_model.features(x)
        x_avg = self.model.avg_pool(x).flatten(1)
        x_max = self.model.max_pool(x).flatten(1)
        x = torch.cat([x_avg, x_max], dim=1)

        # 3. Pass through the Trained Head layers
        # (We want the "thought vectors" right before the final decision)
        x = self.model.bn1(x)
        x = self.model.dense1(x)
        x = self.model.swish1(x)
        x = self.model.dropout1(x)

        x = self.model.dense2(x)
        x = self.model.swish2(x)
        # We stop here! Returns 256 highly semantic features.
        return x

def create_pretrained_spectrogram_model(num_classes):
    model = AudioEfficientNet(num_classes=num_classes, freeze_base=True)
    return model