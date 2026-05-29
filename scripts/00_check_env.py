#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, platform, importlib
print("Python:", sys.version)
print("Platform:", platform.platform())
for pkg in ["torch","transformers","datasets","peft","bitsandbytes","sklearn","pandas","numpy"]:
    try:
        m=importlib.import_module(pkg)
        print(f"{pkg}: {getattr(m,'__version__','OK')}")
    except Exception as e:
        print(f"{pkg}: ERROR - {e}")
try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("BF16 supported:", torch.cuda.is_bf16_supported())
        print("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2))
except Exception as e:
    print("Torch check error:", e)
