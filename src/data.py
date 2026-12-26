from pathlib import Path
import torch
import torchvision

DATA = Path(__file__).resolve().parents[1] / "data"
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
LEVELS = ["none", "std", "cutout", "strong"]


def load(device):
    out = {}
    for split, train in (("train", True), ("test", False)):
        ds = torchvision.datasets.CIFAR10(DATA, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
        x = ((x - MEAN) / STD).to(device)
        y = torch.tensor(ds.targets).to(device)
        out[split] = (x, y)
    return out


def _flip_crop(x, gen):
    """Random horizontal flip + random crop from the reflect-padded (4 px) image, on GPU."""
    b = x.shape[0]
    flip = torch.rand(b, device=x.device, generator=gen) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
    i = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    j = torch.randint(0, 9, (b,), device=x.device, generator=gen)
    idx = torch.arange(32, device=x.device)
    rows = (i.view(-1, 1) + idx).view(b, 1, 32, 1).expand(b, 3, 32, 40)
    xp = xp.gather(2, rows)
    cols = (j.view(-1, 1) + idx).view(b, 1, 1, 32).expand(b, 3, 32, 32)
    return xp.gather(3, cols)


def _cutout(x, gen, size=8):
    """One square of side `size` (centre anywhere in the image, clipped at the border) set to 0 (the mean after normalisation), per image."""
    b = x.shape[0]
    cy = torch.randint(0, 32, (b,), device=x.device, generator=gen).view(b, 1, 1)
    cx = torch.randint(0, 32, (b,), device=x.device, generator=gen).view(b, 1, 1)
    r = torch.arange(32, device=x.device)
    my = ((r.view(1, 32, 1) - cy).abs() < size // 2)
    mx = ((r.view(1, 1, 32) - cx).abs() < size // 2)
    return x * (~(my & mx)).unsqueeze(1).to(x.dtype)


def _photometric(x, gen):
    """RandAugment-style photometric ops, one chosen per image with equal probability: brightness shift (+-0.4 in normalised units), contrast scale (0.6 to 1.4 around the image mean) or none."""
    b = x.shape[0]
    op = torch.randint(0, 3, (b, 1, 1, 1), device=x.device, generator=gen)
    u = torch.rand(b, 1, 1, 1, device=x.device, generator=gen) * 2 - 1
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    bright = x + 0.4 * u
    contrast = mean + (x - mean) * (1 + 0.4 * u)
    return torch.where(op == 0, bright, torch.where(op == 1, contrast, x))


def augment(x, gen, level):
    """level: none | std (flip + crop) | cutout (std + one 8x8 cutout) | strong (cutout + one photometric op per image)."""
    if level == "none":
        return x
    x = _flip_crop(x, gen)
    if level == "std":
        return x
    x = _cutout(x, gen)
    if level == "cutout":
        return x
    return _photometric(x, gen)
