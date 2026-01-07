from abc import ABC, abstractmethod
from typing import Iterable, Sequence, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.types import Device
from torch.utils.data import Dataset, Subset


def entropy(probs: Tensor, eps: float = 1e-10) -> Tensor:
    return -torch.sum(probs * torch.log(probs + eps), dim=-1)


class AcquisitionFunction(ABC):

    def __init__(self, batch_size: int = 128, num_workers: int = 4):
        self.batch_size = batch_size
        self.num_workers = num_workers

    @abstractmethod
    def __call__(self, model: nn.Module, pool: Dataset, size: int) -> Tensor:
        pass


class UniformAcquisition(AcquisitionFunction):
    def __init__(self, batch_size: int = 128, num_workers: int = 4):
        super().__init__(batch_size, num_workers)

    def __call__(self, model: nn.Module, pool: Dataset, size: int) -> tuple[Tensor, Iterable[int]]:
        indices = np.random.choice(len(pool), size, replace=False)
        scores = torch.zeros(size)
        return scores, torch.tensor(indices)


class VariationRatio(AcquisitionFunction):
    def __init__(self, T: int = 10, batch_size: int = 128, num_workers: int = 4):
        super().__init__(batch_size, num_workers)
        self.T = T

    def __call__(self, model: nn.Module, pool: Dataset, size: int) -> tuple[Tensor, Iterable[int]]:
        model.eval()
        device: Device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            pool, batch_size=self.batch_size, num_workers=self.num_workers
        )

        scores = []
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = inputs.to(device)

                batch_size = inputs.size(0)
                inputs_mc = inputs.unsqueeze(0).repeat(self.T, 1, 1, 1, 1).view(-1, *inputs.shape[1:])
                outputs_mc = model(inputs_mc)
                p = F.softmax(outputs_mc, dim=-1).view(self.T, batch_size, -1)

                preds = torch.argmax(p, dim=-1)

                num_classes = p.size(-1)
                counts = F.one_hot(preds, num_classes=num_classes).sum(dim=0).to(torch.float32)  # (B, C)

                mode_counts = counts.max(dim=1).values  # (B,)

                variation = 1.0 - (mode_counts / float(self.T))  # (B,)

                scores.append(variation)

        scores = torch.cat(scores, dim=0)
        top_scores, top_indices = torch.topk(scores, size)
        return top_scores, top_indices

class ClassicVariationRatio(AcquisitionFunction):
    def __init__(self, T: int = 10, batch_size: int = 128, num_workers: int = 4):
        super().__init__(batch_size, num_workers)
        self.T = T

    def __call__(self, model: nn.Module, pool: Dataset, size: int) -> tuple[Tensor, Iterable[int]]:
        model.eval()
        device: Device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            pool, batch_size=self.batch_size, num_workers=self.num_workers
        )

        scores = []
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = inputs.to(device)

                batch_size = inputs.size(0)
                inputs_mc = inputs.unsqueeze(0).repeat(self.T, 1, 1, 1, 1).view(-1, *inputs.shape[1:])
                outputs_mc = model(inputs_mc)
                p = F.softmax(outputs_mc, dim=-1).view(self.T, batch_size, -1)

                p_mean = torch.mean(p, dim=0)
                variation = 1 - torch.max(p_mean, dim=-1).values
                scores.append(variation)

        scores = torch.cat(scores, dim=0)
        top_scores, top_indices = torch.topk(scores, size)
        return top_scores, top_indices


class MeanSTD(AcquisitionFunction):
    def __init__(self, T: int = 10, batch_size: int = 128, num_workers: int = 4):
        super().__init__(batch_size, num_workers)
        self.T = T

    def __call__(self, model: nn.Module, pool: Dataset, size: int) -> tuple[Tensor, Iterable[int]]:
        model.eval()
        device: Device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            pool, batch_size=self.batch_size, num_workers=self.num_workers
        )

        scores = []
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = inputs.to(device)

                batch_size = inputs.size(0)
                inputs_mc = inputs.unsqueeze(0).repeat(self.T, 1, 1, 1, 1).view(-1, *inputs.shape[1:])
                outputs_mc = model(inputs_mc)
                p = F.softmax(outputs_mc, dim=-1).view(self.T, batch_size, -1)

                std_p = torch.sqrt(torch.mean(p ** 2, dim=0) - torch.mean(p, dim=0) ** 2)

                scores.append(torch.mean(std_p, dim=-1))

        scores = torch.cat(scores, dim=0)
        top_scores, top_indices = torch.topk(scores, size)
        return top_scores, top_indices


class MaxEntropy(AcquisitionFunction):
    def __init__(self, T: int, batch_size: int = 128, num_workers: int = 4):
        super().__init__(batch_size, num_workers)
        self.T = T

    def __call__(self, model: nn.Module, pool: Dataset, size: int) -> tuple[Tensor, Iterable[int]]:
        model.eval()
        device: Device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            pool, batch_size=self.batch_size, num_workers=self.num_workers
        )

        scores = []
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = inputs.to(device)

                batch_size = inputs.size(0)
                inputs_mc = inputs.unsqueeze(0).repeat(self.T, 1, 1, 1, 1).view(-1, *inputs.shape[1:])
                outputs_mc = model(inputs_mc)
                p = F.softmax(outputs_mc, dim=-1).view(self.T, batch_size, -1)
                mean_p = torch.mean(p, dim=0)

                H_mean = entropy(mean_p)

                scores.append(H_mean)

        scores = torch.cat(scores, dim=0)
        top_scores, top_indices = torch.topk(scores, size)
        return top_scores, top_indices


class BALD(AcquisitionFunction):
    def __init__(self, T: int = 10, batch_size: int = 128, num_workers: int = 4):
        super().__init__(batch_size, num_workers)
        self.T = T

    def __call__(self, model: nn.Module, pool: Dataset, size: int) -> tuple[Tensor, Iterable[int]]:
        model.eval()
        device: Device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            pool, batch_size=self.batch_size, num_workers=self.num_workers
        )

        scores = []
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = inputs.to(device)
                B = inputs.size(0)
                inputs_mc = inputs.unsqueeze(0).repeat(self.T, 1, 1, 1, 1).view(-1, *inputs.shape[1:])
                outputs_mc = model(inputs_mc)
                p = F.softmax(outputs_mc, dim=-1).view(self.T, B, -1)
                mean_p = torch.mean(p, dim=0)

                H_mean = entropy(mean_p)
                H_p = torch.mean(entropy(p), dim=0)

                scores.append(H_mean - H_p)

        scores = torch.cat(scores, dim=0)
        top_scores, top_indices = torch.topk(scores, size)
        return top_scores, top_indices


class PredictiveVariance(AcquisitionFunction):
    def __init__(self, batch_size: int = 128, num_workers: int = 4, verbose: bool = False):
        super().__init__(batch_size, num_workers)
        self.verbose = verbose

    def __call__(self, model, pool: Dataset, size: int) -> tuple[Tensor, Iterable[int]]:
        model.eval()
        device: Device = next(model.parameters()).device
        loader = torch.utils.data.DataLoader(
            pool, batch_size=self.batch_size, num_workers=self.num_workers
        )

        vars = []
        with torch.no_grad():
            for inputs, _ in loader:
                inputs = inputs.to(device)

                _, covar = model.predictive_distribution(inputs)
                vars.append(torch.diagonal(covar, dim1=-2, dim2=-1).sum(dim=-1))
        vars = torch.cat(vars, dim=0)
        if self.verbose:
            print(
                f"Predictive variance - max: {vars.max().item():.4f}, mean: {vars.mean().item():.4f}, min: {vars.min().item():.4f}")
        top_vars, top_indices = torch.topk(vars, size)
        return top_vars, top_indices


def get_balanced_indices(source: Dataset, size: int, num_classes: int) -> list[int]:
    num_per_class = size // num_classes

    random_indices = np.random.permutation(len(source))
    class_counts = {i: 0 for i in range(num_classes)}
    selected_indices = []
    for idx in random_indices:
        _, label = source[idx]
        if class_counts[label] < num_per_class:
            selected_indices.append(idx)
            class_counts[label] += 1
        if all(count >= num_per_class for count in class_counts.values()):
            break

    return selected_indices

class BalancedRandomSubset(Dataset):
    def __init__(self, source: Dataset, size: int, num_classes: int):
        self.source = source
        selected_indices = get_balanced_indices(source, size, num_classes)
        self.data = Subset(source, selected_indices)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        return self.data[index]


class ActiveDataset(Dataset):
    indices: list[int]

    def __init__(self, source: Dataset, initial_size: int, step_size: int, max_pool_size: int | None = None):
        self.step_size = step_size
        self.max_pool_size = max_pool_size
        self.indices = get_balanced_indices(source, initial_size, num_classes=10)
        self.source = source
        self.data = Subset(source, self.indices)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        return self.data[index]

    def add(self, indices: Sequence[int]):
        self.indices.extend(indices)
        self.data = Subset(self.source, self.indices)

    def acquire(self, model: nn.Module, acquisition_fn: AcquisitionFunction):
        pool_indices = list(set(range(len(self.source))) - set(self.indices))
        if self.max_pool_size is not None and len(pool_indices) > self.max_pool_size:
            pool_indices = np.random.choice(pool_indices, self.max_pool_size, replace=False).tolist()
        pool_indices = list(sorted(pool_indices))
        pool = Subset(self.source, pool_indices)

        _, selected_indices = acquisition_fn(model, pool, self.step_size)

        selected_pool_indices = [pool_indices[i] for i in selected_indices.tolist()]
        self.add(selected_pool_indices)


def random_flip(p: float, num_classes: int = 10):
    def noise_function(x: list[torch.tensor]) -> torch.tensor:
        probabilities = torch.rand(len(x))
        noisy_x = []
        for i in range(len(x)):
            data, label = x[i]
            if probabilities[i] < p:
                new_label = np.random.choice([l for l in range(num_classes) if l != label])
                noisy_x.append((data, new_label))
            else:
                noisy_x.append((data, label))

        return noisy_x

    return noise_function

def heteroscedastic_flip(distributions: dict[int, dict[int, float]], num_classes: int = 10):
    def noise_function(x: list[torch.tensor]) -> torch.tensor:
        noisy_x = []
        for i in range(len(x)):
            data, label = x[i]
            distribution = distributions[label]
            new_label = np.random.choice(
                list(distribution.keys()),
                p=[distribution[l] for l in range(num_classes)]
            )
            noisy_x.append((data, new_label))

        return noisy_x

    return noise_function

class ActiveNoisyDataset(Dataset):
    indices: list[int]

    def __init__(self, source: Dataset, initial_size: int, step_size: int,
                 noise_function: Callable[[list[torch.tensor]], torch.tensor], max_pool_size: int | None = None):
        self.step_size = step_size
        self.max_pool_size = max_pool_size
        self.indices = list(np.random.choice(len(source), initial_size, replace=False))
        self.source = source
        self.data = [source[i] for i in self.indices]
        self.noise_function = noise_function

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        return self.data[index]

    def add(self, indices: Sequence[int]):
        new_data = self.noise_function([self.source[i] for i in indices])
        self.indices.extend(indices)
        self.data.extend(new_data)

    def acquire(self, model: nn.Module, acquisition_fn: AcquisitionFunction):
        pool_indices = list(set(range(len(self.source))) - set(self.indices))
        if self.max_pool_size is not None and len(pool_indices) > self.max_pool_size:
            pool_indices = np.random.choice(pool_indices, self.max_pool_size, replace=False).tolist()
        pool_indices = list(sorted(pool_indices))
        pool = Subset(self.source, pool_indices)

        _, selected_indices = acquisition_fn(model, pool, self.step_size)

        selected_pool_indices = [pool_indices[i] for i in selected_indices.tolist()]
        self.add(selected_pool_indices)
