"""Mock hardware and GPU dependencies unavailable in CI."""

import sys
from unittest.mock import MagicMock

# Hardware / platform-specific modules
for mod in [
    "RPi",
    "RPi.GPIO",
    "spidev",
    "smbus2",
    "pyaudio",
    "cv2",
    "torch",
    "torchvision",
    "ultralytics",
    "serial",
]:
    sys.modules.setdefault(mod, MagicMock())
