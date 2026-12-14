from torch.optim import Adam

import render
from show import show_result_html
#
# IMAGE_SIZE = 64
# DEVICE = 'cpu'
# LEARNING_RATE = 0.05
#
#
# image = render.ParameterizedImage(IMAGE_SIZE, sd=0.01).to(DEVICE)
# optimizer = Adam(image.parameters(), lr=LEARNING_RATE)
#
# images, thresholds = render.render_vis("inception4b:branch4:4",
#                                        optimizer,
#                                        image,
#                                        device=DEVICE)
#
# show_result_html(images, thresholds)

import numpy as np

img = np.random.normal(size=(1, 3, 64, 64), scale=0.01).astype(np.float32)
show_result_html([img], [0])

import torch
import torch.nn as nn
import numpy as np


class ParameterizedImage(nn.Module):
    def __init__(self, shape, sd=0.01, decay_power=1):
        super().__init__()
        self.shape = shape
        self.decay_power = decay_power

        batch, ch, h, w = shape
        freqs = self.rfft2d_freqs(h, w)
        init_val_size = (batch, ch, 2) + freqs.shape

        init_val = np.random.normal(size=init_val_size, scale=sd).astype(np.float32)
        self.spectrum_real_imag = nn.Parameter(torch.from_numpy(init_val))

        self.scale = self.compute_scale(freqs, h, w)

    def rfft2d_freqs(self, h, w):
        fy = np.fft.fftfreq(h)[:, None]
        if w % 2 == 1:
            fx = np.fft.fftfreq(w)[: w // 2 + 2]
        else:
            fx = np.fft.fftfreq(w)[: w // 2 + 1]
        return np.sqrt(fx * fx + fy * fy)

    def compute_scale(self, freqs, h, w):
        scale = 1.0 / np.maximum(freqs, 1.0 / max(w, h)) ** self.decay_power
        scale *= np.sqrt(w * h)
        return torch.from_numpy(scale).float()

    def forward(self):
        batch, ch, h, w = self.shape
        spectrum_real, spectrum_imag = self.spectrum_real_imag[:, :, 0], self.spectrum_real_imag[:, :, 1]
        spectrum = torch.complex(spectrum_real, spectrum_imag)

        scaled_spectrum = self.scale.to(spectrum.device) * spectrum

        image = torch.fft.irfft2(scaled_spectrum, s=(h, w))

        # Ensure the output has the correct shape
        image = image[:batch, :ch, :h, :w]
        image = image / 4.0  # TODO: Verify if this magic constant is needed in PyTorch

        return image


# Usage example:
shape = (1, 3, 64, 64)  # (batch, channels, height, width)
param_image = ParameterizedImage(shape)
output = param_image()
print(output.shape)  # Should print torch.Size([1, 3, 64, 64])