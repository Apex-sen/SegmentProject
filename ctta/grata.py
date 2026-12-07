import hashlib
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .method_state import optimizer_digest, use_current_batch_stats


def aligned_predictions(model, image):
    """Apply the five spatial views used by the fundus reference scripts."""
    yield model(image)
    for dimension in (-1, -2):
        yield model(image.flip(dimension)).flip(dimension)
    for turns in (1, 2, 3):
        rotated = torch.rot90(image, turns, (-2, -1))
        yield torch.rot90(model(rotated), -turns, (-2, -1))


class GraTaContinual:
    """GraTa's entropy and consistency objectives on one uninterrupted stream."""

    def __init__(self, model, *, seed=42, learning_rate=1e-4):
        from batchgenerators.transforms.abstract_transforms import Compose
        from batchgenerators.transforms.color_transforms import (
            BrightnessMultiplicativeTransform,
            ContrastAugmentationTransform,
            GammaTransform,
        )
        from batchgenerators.transforms.noise_transforms import GaussianBlurTransform, GaussianNoiseTransform

        self.model = model.eval().requires_grad_(False)
        use_current_batch_stats(self.model)
        self.parameters = {}
        for name, module in model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                for field, parameter in module.named_parameters(recurse=False):
                    self.parameters[f"{name}.{field}"] = parameter.requires_grad_(True)
        if not self.parameters:
            raise ValueError("GraTa requires affine BatchNorm2d parameters.")
        self.adapted_parameter_names = frozenset(self.parameters)
        self.optimizer = torch.optim.Adam(self.parameters.values(), lr=learning_rate)
        self.learning_rate = learning_rate
        self.style = Compose([
            BrightnessMultiplicativeTransform((0.5, 1.5), per_channel=True, p_per_sample=0.75),
            ContrastAugmentationTransform((0.5, 1.5), p_per_sample=0.75),
            GammaTransform((0.5, 2), invert_image=True, per_channel=True, p_per_sample=0.75),
            GaussianNoiseTransform((0, 0.05), p_per_sample=0.5),
            GaussianBlurTransform((0.5, 1.5), different_sigma_per_channel=True,
                                  p_per_channel=0.5, p_per_sample=0.5),
        ])
        self.random_state = np.random.RandomState(seed)
        self.python_random = random.Random(seed)
        self.steps = 0

    def strong_view(self, image):
        # BatchGenerators uses both global RNGs. Keep their sequences local to this method.
        previous_numpy = np.random.get_state()
        previous_python = random.getstate()
        try:
            np.random.set_state(self.random_state.get_state())
            random.setstate(self.python_random.getstate())
            augmented = self.style(data=image.detach().cpu().numpy().copy())["data"]
            self.random_state.set_state(np.random.get_state())
            self.python_random.setstate(random.getstate())
        finally:
            np.random.set_state(previous_numpy)
            random.setstate(previous_python)
        view = torch.as_tensor(augmented, dtype=image.dtype, device=image.device)
        view = view.contiguous(memory_format=torch.channels_last)
        low, high = torch.aminmax(view)
        return (view - low) / (high - low).clamp_min(1e-6)

    @torch.enable_grad()
    def __call__(self, image, valid):
        parameters = tuple(self.parameters.values())
        logits = self.model(image)
        # The published fundus implementation uses the foreground sigmoid term.
        probability = logits.sigmoid()
        entropy = -(probability * (probability + 1e-6).log()).sum(dim=1)
        auxiliary = torch.autograd.grad(entropy[valid].mean(), parameters)

        with torch.no_grad():
            originals = tuple(parameter.clone() for parameter in parameters)
            for parameter, gradient in zip(parameters, auxiliary):
                parameter.sub_(gradient)
        try:
            with torch.no_grad():
                target = torch.stack([logits.sigmoid() for logits in aligned_predictions(self.model, image)]).mean(0)
            prediction = self.model(self.strong_view(image))
            consistency = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
            pseudo = torch.autograd.grad(consistency.mean(dim=1)[valid].mean(), parameters)
        finally:
            with torch.no_grad():
                for parameter, original in zip(parameters, originals):
                    parameter.copy_(original)

        dot = sum((first * second).sum() for first, second in zip(auxiliary, pseudo))
        norm = torch.cat([gradient.flatten() for gradient in auxiliary]).norm()
        norm = norm * torch.cat([gradient.flatten() for gradient in pseudo]).norm()
        cosine = (dot / (norm + 1e-12)).clamp(-1, 1).item()
        if not np.isfinite(cosine):
            raise FloatingPointError("Non-finite GraTa gradient alignment.")
        self.optimizer.param_groups[0]["lr"] = self.learning_rate * ((1 + cosine) / 2) ** 2
        for parameter, gradient in zip(parameters, pseudo):
            parameter.grad = gradient
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.steps += 1
        with torch.no_grad():
            return self.model(image)

    def state_summary(self):
        kind, values, *position = self.random_state.get_state()
        random_digest = hashlib.sha256(values.tobytes())
        random_digest.update(repr((kind, position, self.python_random.getstate())).encode("ascii"))
        return {"optimizer_sha256": optimizer_digest(self.optimizer), "rng_sha256": random_digest.hexdigest(),
                "update_steps": self.steps,
                "last_learning_rate": self.optimizer.param_groups[0]["lr"]}

    def verify_run(self, start, end, sample_count):
        if end["update_steps"] - start["update_steps"] != sample_count:
            raise RuntimeError("Expected one GraTa update for each target image.")
