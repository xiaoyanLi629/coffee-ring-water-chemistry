"""
U-Net baseline for element distribution map prediction (Step 2 comparison).

Uses segmentation_models_pytorch for a clean encoder-decoder U-Net with
ResNet-34 encoder pretrained on ImageNet.

Note: Step 2 targets are continuous EDS intensity maps (float32, [0,1]),
NOT binary masks. Loss is MSELoss/HuberLoss, NOT BCELoss.

Input : SEM image       (B, 3, 224, 224)
Output: element maps    (B, 7, 224, 224)  in [0, 1]
"""

import torch
import torch.nn as nn

try:
    import segmentation_models_pytorch as smp
    SMP_AVAILABLE = True
except ImportError:
    SMP_AVAILABLE = False


class UNetBaseline(nn.Module):
    """
    U-Net with ResNet-34 encoder for element map regression (Step 2 comparison).
    Input : SEM image       (B, 3, 224, 224)
    Output: element maps    (B, 7, 224, 224)  in [0, 1]
    """

    def __init__(self, pretrained: bool = True, num_elements: int = 7, encoder: str = 'resnet34', in_channels: int = 3):
        super().__init__()
        if not SMP_AVAILABLE:
            raise ImportError(
                "segmentation_models_pytorch is required for UNetBaseline. "
                "Install with: pip install segmentation-models-pytorch"
            )

        # encoder: 'resnet34' (smp) or a timm encoder via 'tu-<name>' (e.g. tu-resnet50, tu-tf_efficientnetv2_s)
        encoder_weights = "imagenet" if pretrained else None
        self.encoder_name = encoder
        self.unet = smp.Unet(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=num_elements,
            activation=None,        # raw output; sigmoid applied in forward
        )

    def forward(self, sem_image: torch.Tensor) -> dict:
        raw = self.unet(sem_image)              # (B, 7, 224, 224)
        maps = torch.sigmoid(raw)               # (B, 7, 224, 224) in [0, 1]
        return {"element_maps": maps}

    def get_backbone_params(self):
        return list(self.unet.encoder.parameters())

    def get_head_params(self):
        return (
            list(self.unet.decoder.parameters()) +
            list(self.unet.segmentation_head.parameters())
        )
