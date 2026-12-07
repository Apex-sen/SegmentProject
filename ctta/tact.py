from collections import deque
from copy import deepcopy
from math import sqrt

import torch
from torch.func import functional_call
from torch.nn import functional as F

from .grata import aligned_predictions
from .method_state import optimizer_digest, tensor_digest


class TACT:
    """Two-stage TACT adaptation for the sigmoid segmentation benchmarks."""

    def __init__(self, model, *, foreground_channels=2, replicated_grayscale=False,
                 seed=42, learning_rate=1e-4, sparse_threshold=2e-4):
        if foreground_channels not in (1, 2):
            raise ValueError("TACT expects one foreground channel or two nested OD/OC channels.")
        self.foreground_channels = foreground_channels
        self.replicated_grayscale = replicated_grayscale
        self.model = model.eval()
        self.anchor = deepcopy(model).requires_grad_(False)
        self.anchor_sha256 = tensor_digest(self.anchor.state_dict().items())
        source_parameters = dict(self.anchor.named_parameters())
        self.masks = {name: parameter.abs() < sparse_threshold
                      for name, parameter in source_parameters.items()}
        self.parameters = {name: parameter for name, parameter in self.model.named_parameters()
                           if self.masks[name].any().item()}
        self.model.requires_grad_(False)
        for parameter in self.parameters.values():
            parameter.requires_grad_(True)
        self.adapted_parameter_names = frozenset(self.parameters)
        self.optimizer = torch.optim.AdamW(self.parameters.values(), lr=learning_rate, weight_decay=0.01)
        self.threshold = sparse_threshold
        self.fourier_memory = deque(maxlen=41)
        self.pixel_memory = [None] * (foreground_channels + 1)
        device = next(model.parameters()).device
        self.random = torch.Generator(device=device).manual_seed(seed)
        self.updates = 0
        self.refinements = 0

    @staticmethod
    def uncertainty(probability):
        entropy = -(probability * (probability + 1e-6).log()
                    + (1 - probability) * (1 - probability + 1e-6).log())
        low, high = torch.aminmax(entropy)
        return (entropy - low) / (high - low).clamp_min(1e-6)

    def labels(self, foreground):
        if foreground.size(0) != self.foreground_channels:
            raise ValueError("TACT foreground channels do not match the model output.")
        if self.foreground_channels == 1:
            return foreground[0].long()
        return torch.where(foreground[1], 2, foreground[0].long())

    @torch.no_grad()
    def perturb_style(self, image):
        spectrum = torch.fft.fft2(image)
        amplitude = torch.fft.fftshift(spectrum.abs(), dim=(-2, -1))
        height, width = image.shape[-2:]
        radius = int(height * 0.01) // 2
        center = (..., slice(height // 2 - radius, height // 2 + radius + 1),
                  slice(width // 2 - radius, width // 2 + radius + 1))
        key = amplitude[center].clone()
        transformed = image
        if self.fourier_memory:
            prior = torch.stack(tuple(self.fourier_memory))
            # The official OPTIC script selects the least-similar stored style.
            scores = F.cosine_similarity(prior.flatten(1), key.flatten()[None], dim=1)
            amplitude[center] = prior[scores.argmin()]
            shifted = torch.fft.ifftshift(amplitude, dim=(-2, -1))
            transformed = torch.fft.ifft2(torch.polar(shifted, spectrum.angle())).real
        self.fourier_memory.append(key)
        return transformed

    @torch.no_grad()
    def mask_structure(self, image, uncertainty):
        height, width = image.shape[-2:]
        output = image.clone()
        for channel, entropy in enumerate(uncertainty[0]):
            candidates = (entropy > 1 - torch.quantile(entropy, 0.1)).nonzero()
            count = len(candidates)
            if not count:
                continue
            selection = torch.randperm(count, device=image.device, generator=self.random)
            y, x = candidates[selection[:max(1, count // 10)]].unbind(dim=1)
            radius = int(sqrt(count)) // 2
            top, bottom = (y - radius).clamp_min(0), (y + radius + 1).clamp_max(height)
            left, right = (x - radius).clamp_min(0), (x + radius + 1).clamp_max(width)
            stride = width + 1
            corners = torch.cat((top * stride + left, bottom * stride + right,
                                 top * stride + right, bottom * stride + left))
            increments = torch.cat((torch.ones_like(corners[:2 * len(y)]),
                                    -torch.ones_like(corners[2 * len(y):])))
            rectangles = torch.zeros((height + 1) * stride, dtype=torch.long, device=image.device)
            rectangles.scatter_add_(0, corners, increments)
            coverage = rectangles.view(height + 1, stride).cumsum(0).cumsum(1)
            # Apply the same spatial mask to all copies of the MRI slice.
            planes = output[0] if self.replicated_grayscale else output[0, channel]
            planes.masked_fill_(coverage[:height, :width] > 0, 0)
        return output.contiguous(memory_format=torch.channels_last)

    def align_domain(self, image, valid):
        with torch.no_grad():
            anchor_logits, anchor_features = self.anchor(image, return_features=True)
            probability = anchor_logits.sigmoid()
            uncertainty = self.uncertainty(probability)
            target = ((probability >= 0.5) | (uncertainty >= 0.75)).to(image.dtype)
            perturbed = self.mask_structure(self.perturb_style(image), uncertainty)
            source_spectrum = torch.fft.fft2(anchor_features).abs()

        self.model.train()
        prediction, feature = self.model(perturbed, return_features=True)
        values = prediction[0, :, valid[0]]
        mask = target[0, :, valid[0]]
        probability = values.sigmoid()
        intersection = (probability * mask).sum()
        dice_loss = 1 - (2 * intersection + 1) / (probability.sum() + mask.sum() + 1)
        loss = F.binary_cross_entropy_with_logits(values, mask) + dice_loss
        loss = loss + 0.1 * F.l1_loss(torch.fft.fft2(feature).abs(), source_spectrum)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite TACT domain alignment loss.")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            source_parameters = dict(self.anchor.named_parameters())
            for name, parameter in self.parameters.items():
                parameter.copy_(torch.where(self.masks[name], parameter, source_parameters[name]))

    def contrast(self, feature, hard_labels, prediction, entropy, valid):
        features = F.normalize(feature, dim=1)[0].permute(1, 2, 0).flatten(0, 1)
        anchors, labels = [], []
        for label in range(len(self.pixel_memory)):
            candidates = (hard_labels == label) & valid
            hard = (candidates & (prediction != label)).flatten().nonzero().flatten()
            easy = (candidates & (prediction == label)).flatten().nonzero().flatten()
            if len(hard) + len(easy) <= 5:
                continue
            if label:
                scores = entropy[label - 1].flatten()[hard]
                hard = hard[scores.argsort(descending=True)[:5]]
            else:
                hard = hard[torch.randperm(len(hard), device=hard.device, generator=self.random)[:5]]
            easy = easy[torch.randperm(len(easy), device=easy.device, generator=self.random)[:5 - len(hard)]]
            anchors.append(features[torch.cat((hard, easy))])
            labels.extend([label] * 5)

        queued = [(label, values) for label, values in enumerate(self.pixel_memory) if values is not None]
        if not anchors or len(queued) < 2:
            return feature.sum() * 0
        keys = torch.cat([values for _, values in queued])
        key_labels = [label for label, values in queued for _ in range(len(values))]
        positive = feature.new_tensor(labels)[:, None] == feature.new_tensor(key_labels)[None]
        similarities = torch.cat(anchors) @ keys.T / 0.5
        negatives = similarities.masked_fill(positive, -torch.inf).logsumexp(dim=1, keepdim=True)
        pair_loss = torch.logaddexp(similarities, negatives) - similarities
        return ((pair_loss * positive).sum(dim=1) / positive.sum(dim=1).clamp_min(1)).mean()

    @torch.no_grad()
    def update_pixel_memory(self, feature, labels, valid):
        features = feature[0].permute(1, 2, 0).flatten(0, 1)
        for label, previous in enumerate(self.pixel_memory):
            indices = ((labels == label) & valid).flatten().nonzero().flatten()
            if not len(indices):
                continue
            indices = indices[torch.randperm(len(indices), device=indices.device, generator=self.random)[:10]]
            selected = F.normalize(features[indices], dim=1)
            self.pixel_memory[label] = selected if previous is None else torch.cat((previous, selected))[-500:]

    @torch.no_grad()
    def temporary_parameters(self, gradients):
        group = self.optimizer.param_groups[0]
        beta1, beta2 = group["betas"]
        lr = group["lr"]
        temporary = {}
        for (name, parameter), gradient in zip(self.parameters.items(), gradients):
            if gradient is None:
                continue
            state = self.optimizer.state[parameter]
            step = int(state["step"].item()) + 1
            first = state["exp_avg"].lerp(gradient, 1 - beta1)
            second = state["exp_avg_sq"].mul(beta2).addcmul(gradient, gradient, value=1 - beta2)
            scale = second.sqrt() / sqrt(1 - beta2 ** step) + group["eps"]
            candidate = parameter.mul(1 - lr * group["weight_decay"]).addcdiv(
                first, scale, value=-lr / (1 - beta1 ** step))
            still_inactive = self.masks[name] & (parameter.abs() < self.threshold)
            temporary[name] = torch.where(still_inactive, candidate, parameter)
        return temporary

    def refine_sample(self, image, valid):
        with torch.no_grad():
            self.model.eval()
            views = list(aligned_predictions(self.model, image))
            stable = views[0].sigmoid()[0]
            entropy = self.uncertainty(stable)
            consensus = torch.stack(views).mean(0).sigmoid()
            confident = stable >= 0.5
            hard = self.labels(confident | (entropy >= 0.75))
            low = self.labels(confident & (entropy < 0.75))

        # Keep stage-two BN statistics and parameter updates local to this sample.
        buffers = {name: value.clone() for name, value in self.model.named_buffers()}
        self.model.train()
        logits, feature = functional_call(self.model, buffers, (image,), {"return_features": True})
        prediction = self.labels(logits.detach().sigmoid()[0] >= 0.5)
        pixel_loss = self.contrast(feature, hard, prediction, entropy, valid[0])
        consistency = -(logits.sigmoid() * (consensus + 1e-8).log()).sum(dim=1)
        loss = 0.1 * (pixel_loss + consistency[valid].mean())
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite TACT sample refinement loss.")
        gradients = torch.autograd.grad(loss, tuple(self.parameters.values()), allow_unused=True)
        temporary = self.temporary_parameters(gradients)
        with torch.no_grad():
            self.model.eval()
            result = functional_call(self.model, (temporary, buffers), (image,))
            self.update_pixel_memory(feature, low, valid[0])
            return result

    @torch.enable_grad()
    def __call__(self, image, valid):
        try:
            self.align_domain(image, valid)
            self.updates += 1
            prediction = self.refine_sample(image, valid)
            self.refinements += 1
            return prediction
        finally:
            self.model.eval()

    def state_summary(self):
        banks = [(f"fft.{index}", value) for index, value in enumerate(self.fourier_memory)]
        banks.extend((f"pixel.{index}", value) for index, value in enumerate(self.pixel_memory)
                     if value is not None)
        fixed_entries = ((name, parameter[~self.masks[name]])
                         for name, parameter in self.model.named_parameters())
        return {"optimizer_sha256": optimizer_digest(self.optimizer),
                "fixed_entries_sha256": tensor_digest(fixed_entries), "memory_sha256": tensor_digest(banks),
                "rng_sha256": tensor_digest((("rng", self.random.get_state()),)),
                "anchor_sha256": self.anchor_sha256, "style_keys": len(self.fourier_memory),
                "pixel_keys": [0 if values is None else len(values) for values in self.pixel_memory],
                "domain_updates": self.updates, "temporary_refinements": self.refinements}

    def verify_run(self, start, end, sample_count):
        for name in ("domain_updates", "temporary_refinements"):
            if end[name] - start[name] != sample_count:
                raise RuntimeError(f"Expected one TACT {name} per target image.")
        if end["fixed_entries_sha256"] != start["fixed_entries_sha256"]:
            raise RuntimeError("TACT modified active source parameters.")
