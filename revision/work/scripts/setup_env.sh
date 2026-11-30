#!/bin/bash
set -e
REPO=${COFFEE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
SRC=${COFFEE_BASE_ENV:-$REPO/cache/base-env}
ENV=${COFFEE_ENV:-$REPO/cache/coffee-env}
[ -d "$ENV" ] || cp -a "$SRC" "$ENV"
"$ENV/bin/python" -m pip install -q timm==1.0.19 albumentations==2.0.8 segmentation-models-pytorch==0.5.0 \
  scikit-learn einops pytest pyyaml matplotlib anthropic "huggingface_hub<1.0" 2>&1 | grep -v -i "warning" || true
"$ENV/bin/python" -c "import torch,timm,albumentations,segmentation_models_pytorch as smp,sklearn,einops,pytest,anthropic;print('ENV_OK',torch.__version__,torch.cuda.is_available(),timm.__version__,albumentations.__version__,smp.__version__)"
