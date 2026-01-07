import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Dataset

from acquisition import ActiveDataset, AcquisitionFunction
from typing import Callable, Literal


def train_loop(make_model: Callable[[], nn.Module], train_dataset: ActiveDataset, test_dataset: Dataset,
               acquisition_fn: AcquisitionFunction, epochs: int, num_acquisitions: int, batch_size: int,
               make_optimizer: Callable[[nn.Module], torch.optim.Optimizer],
               goal: Literal["rmse"] | Literal["rmse_cont"] | Literal["crossentropy"], device: torch.device, num_mc: int,
               noise: float | None = None,
               num_workers: int = 0,
               model_kwargs: dict | None = None) -> list[dict]:
    if model_kwargs is None:
        model_kwargs = {}

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    history = []
    for num_acq in range(0, num_acquisitions):
        model = make_model().to(device)
        optimizer = make_optimizer(model)
        print(f"Acquisition step {num_acq + 1}/{num_acquisitions} - Training on {len(train_dataset)} samples")
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        model.train()
        for _ in range(1, epochs + 1):
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                if goal == "rmse_cont":
                    loss = torch.sqrt(F.mse_loss(output.squeeze(), target.squeeze()))
                elif goal == "rmse":
                    # if model_kwargs.get("softmax", False):
                    #     output = F.softmax(output, dim=-1)
                    target_onehot = F.one_hot(target, num_classes=10).float()
                    if noise is not None:
                        target_onehot += noise * torch.randn_like(target_onehot)
                    loss = torch.sqrt(F.mse_loss(output, target_onehot))
                elif goal == "crossentropy":
                    loss = F.cross_entropy(output, target)
                loss.backward()
                optimizer.step()

        model.eval()
        model.calculate_params(train_dataset, **model_kwargs)

        test_loss = 0
        correct = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                batch_size = data.size(0)
                data = data.unsqueeze(0).repeat(num_mc, 1, 1, 1, 1).view(-1, *data.shape[1:])
                output = model(data)
                if goal == "crossentropy":
                    output = F.softmax(output.view(num_mc, batch_size, -1), dim=-1).mean(dim=0).clamp(min=1e-12).log()
                    test_loss += F.nll_loss(output, target, reduction='sum').item()
                elif goal == "rmse":
                    # if model_kwargs.get("softmax", False):
                    #     output = F.softmax(output, dim=-1)
                    output = output.view(num_mc, batch_size, -1).mean(dim=0)
                    target_onehot = F.one_hot(target, num_classes=10).float()
                    if noise is not None:
                        target_onehot += noise * torch.randn_like(target_onehot)
                    test_loss += F.mse_loss(output, target_onehot, reduction='sum').item()
                elif goal == "rmse_cont":
                    output = output.view(num_mc, batch_size, -1).mean(dim=0)
                    test_loss += F.mse_loss(output.squeeze(), target.squeeze(), reduction='sum').item()
                if goal == "crossentropy" or goal == "rmse":
                    pred = output.argmax(dim=1, keepdim=True)
                    correct += pred.eq(target.view_as(pred)).sum().item()
                elif goal == "rmse_cont":
                    pred = output.squeeze()
                    correct += torch.sum(torch.abs(pred - target.squeeze()) < 0.5).item()

        test_loss /= len(test_dataset)
        if goal == "rmse":
            test_loss = torch.sqrt(torch.tensor(test_loss)).item()
        accuracy = 100. * correct / len(test_dataset)
        print(
            f'Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_dataset)} ({accuracy:.2f}%)')

        train_dataset.acquire(model, acquisition_fn)
        history.append({
            'acquisition_step': num_acq + 1,
            'num_samples': len(train_dataset),
            'test_loss': test_loss,
            'accuracy': accuracy
        })

    return history
