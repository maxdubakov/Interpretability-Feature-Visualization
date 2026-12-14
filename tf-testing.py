import torch
import torch.nn as nn


class InputProcessor(nn.Module):
    def __init__(self, image_shape, image_value_range=(-117, 255 - 117), is_BGR=False):
        super().__init__()
        self.image_shape = image_shape
        self.image_value_range = image_value_range
        self.is_BGR = is_BGR

    def forget_xy(self, x):
        return x.view(x.shape[0], -1)

    def forward(self, t_input=None, forget_xy_shape=True):
        if t_input is None:
            t_input = torch.zeros(self.image_shape)

        t_prep_input = t_input

        if len(t_prep_input.shape) == 3:
            t_prep_input = t_prep_input.unsqueeze(0)

        if forget_xy_shape:
            t_prep_input = self.forget_xy(t_prep_input)

        if self.is_BGR:
            t_prep_input = t_prep_input.flip(-1)

        lo, hi = self.image_value_range
        t_prep_input = lo + t_prep_input * (hi - lo)

        return t_input, t_prep_input


class ModelImporter(nn.Module):
    def __init__(self, model, input_processor):
        super().__init__()
        self.model = model
        self.input_processor = input_processor

    def forward(self, t_input=None, forget_xy_shape=True):
        t_input, t_prep_input = self.input_processor(t_input, forget_xy_shape)
        output = self.model(t_prep_input)
        return output, t_input, t_prep_input


# Usage example
image_shape = (3, 224, 224)  # Channels first for PyTorch
processor = InputProcessor(image_shape, image_value_range=(-117, 255 - 117), is_BGR=False)

# Assume we have a pre-trained model
pretrained_model = nn.Sequential(
    nn.Conv2d(3, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d((1, 1)),
    nn.Flatten(),
    nn.Linear(64, 10)
)

importer = ModelImporter(pretrained_model, processor)

# Now you can use it like this:
input_tensor = torch.randn(1, 3, 224, 224)
output, original_input, processed_input = importer(input_tensor)

print(f"Original input shape: {original_input.shape}")
print(f"Processed input shape: {processed_input.shape}")
print(f"Output shape: {output.shape}")