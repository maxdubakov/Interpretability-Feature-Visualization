import torch
import torch.nn as nn
from lucent.modelzoo import inceptionv1
from lucent.modelzoo.inceptionv1.helper_layers import ReluLayer

# the InceptionV1 from Lucid (and the Distill article) takes pixels in [0, 255] shifted by -117
VALUE_RANGE = (-117, 255 - 117)

MIXED_BRANCHES = ('1x1', '3x3', '5x5', 'pool_reduce')


class GlobalStepTracker(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_step = nn.Parameter(torch.tensor(0), requires_grad=False)

    def increment(self):
        self.global_step += 1

    def reset(self):
        self.global_step.zero_()

    def get_step(self):
        return self.global_step


global_step_tracker = GlobalStepTracker()


class RedirectedReLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input_tensor):
        ctx.save_for_backward(input_tensor)
        return input_tensor.clamp(min=0)

    @staticmethod
    def backward(ctx, *grad_outputs):
        global global_step_tracker

        grad_output = torch.stack(grad_outputs)
        input_tensor, = ctx.saved_tensors

        # Compute ReLU gradient
        relu_grad = torch.where(input_tensor < 0, torch.zeros_like(grad_output), grad_output)

        # Compute redirected gradient
        neg_pushing_lower = (input_tensor < 0) & (grad_output > 0)
        redirected_grad = torch.where(neg_pushing_lower, torch.zeros_like(grad_output), grad_output)

        # Ensure we have at least a rank 2 tensor
        assert relu_grad.dim() > 1, f"Expected rank > 1, got {relu_grad.dim()}"

        # Compute gradient magnitude for each item in batch
        batch_size = relu_grad.size(0)
        reshaped_relu_grad = relu_grad.view(batch_size, -1)
        relu_grad_mag = torch.norm(reshaped_relu_grad, dim=1)

        # Use redirected gradient where nothing got through original gradient
        result_grad = torch.where(relu_grad_mag.view(-1, *[1] * (relu_grad.dim() - 1)) > 0,
                                  relu_grad,
                                  redirected_grad)

        # Switch back to normal ReLU grad after 16 steps
        return_relu_grad = global_step_tracker.get_step() > 16

        final_grad = torch.where(return_relu_grad, relu_grad, result_grad)
        return final_grad


redirected_relu = RedirectedReLU.apply


class RedirectedReluLayer(nn.Module):
    def forward(self, x):
        return redirected_relu(x)


def load_inceptionv1():
    model = inceptionv1(pretrained=True, redirected_ReLU=False).eval()
    for name, module in model.named_children():
        if isinstance(module, ReluLayer):
            setattr(model, name, RedirectedReluLayer())
    return model


def find_unit(model, layer, channel):
    """Maps Lucid's 'mixed4b_pre_relu:452' (channel of the concatenated block) to the branch conv that computes it."""
    if not (layer.startswith('mixed') and layer.endswith('_pre_relu')):
        return getattr(model, layer), channel

    block = layer.removesuffix('_pre_relu')
    for branch in MIXED_BRANCHES:
        conv = getattr(model, f'{block}_{branch}_pre_relu_conv')
        if channel < conv.out_channels:
            return conv, channel
        channel -= conv.out_channels
    raise ValueError(f'{layer} has fewer channels than requested')
