
import torch
import torch.nn as nn
from torchvision import models


class MultimodalModel(nn.Module):

    def __init__(
        self,
        pretrained=True,
        num_classes=4,
        finetune_strategy="full"
    ):

        super().__init__()

        # =====================================
        # 1. IMAGE ENCODER: DenseNet121
        # =====================================

        weights = (
            models.DenseNet121_Weights.DEFAULT
            if pretrained else None
        )

        self.image_encoder = models.densenet121(
            weights=weights
        )

        self.image_encoder.classifier = nn.Identity()

        # =====================================
        # 2. IMAGE PROJECTION
        # =====================================

        self.image_projection = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU()
        )

        # =====================================
        # 3. DEMOGRAPHIC ENCODER
        # =====================================

        self.demographic_encoder = nn.Sequential(

            nn.Linear(2, 32),
            nn.ReLU(),

            nn.Linear(32, 64),
            nn.ReLU()
        )

        # =====================================
        # 4. FEATURE FUSION
        # =====================================

        self.fusion = nn.Sequential(

            nn.Linear(320, 128),
            nn.ReLU(),

            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU()
        )

        # =====================================
        # 5. CLASSIFICATION HEAD
        # =====================================

        self.classifier = nn.Linear(
            64,
            num_classes
        )

        # =====================================
        # 6. FINE-TUNING CONFIGURATION
        # =====================================

        self.set_finetuning_strategy(
            finetune_strategy
        )

    def set_finetuning_strategy(self, strategy):

        valid_strategies = [
            "frozen",
            "partial",
            "full"
        ]

        if strategy not in valid_strategies:
            raise ValueError(
                f"Invalid strategy: {strategy}. "
                f"Choose from {valid_strategies}"
            )

        self.finetune_strategy = strategy

        # First freeze all image encoder parameters
        for parameter in self.image_encoder.parameters():
            parameter.requires_grad = False

        if strategy == "frozen":

            # Keep entire image encoder frozen
            pass

        elif strategy == "partial":

            # Unfreeze Dense Block 4
            for parameter in (
                self.image_encoder.features.denseblock4.parameters()
            ):
                parameter.requires_grad = True

            # Unfreeze final normalization
            for parameter in (
                self.image_encoder.features.norm5.parameters()
            ):
                parameter.requires_grad = True

        elif strategy == "full":

            # Unfreeze entire image encoder
            for parameter in self.image_encoder.parameters():
                parameter.requires_grad = True

    def train(self, mode=True):

        super().train(mode)

        # Prevent frozen BatchNorm layers from updating
        # their running statistics.

        if self.finetune_strategy == "frozen":

            self.image_encoder.eval()

        elif self.finetune_strategy == "partial":

            # Freeze the behaviour of all early blocks
            for name, module in (
                self.image_encoder.features.named_children()
            ):

                if name not in ["denseblock4", "norm5"]:
                    module.eval()

        return self

    def forward(self, images, demographics):

        # Image feature extraction
        image_features = self.image_encoder(images)

        image_features = self.image_projection(
            image_features
        )

        # Demographic feature extraction
        demographic_features = self.demographic_encoder(
            demographics
        )

        # Feature concatenation
        combined_features = torch.cat(
            [image_features, demographic_features],
            dim=1
        )

        # Feature fusion
        fused_features = self.fusion(
            combined_features
        )

        # Four raw logits
        logits = self.classifier(fused_features)

        return logits
