import os
from abc import ABC, abstractmethod

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import LBFGS
from torch.utils.data import Dataset, DataLoader
import math


class MCDropout(nn.Dropout):
    def forward(self, x):
        return F.dropout(x, self.p, training=True, inplace=self.inplace)

class CNN(nn.Module):
    def __init__(self, bayesian: bool = False):
        super(CNN, self).__init__()
        self.bayesian = bayesian
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=4, stride=1, padding=1)
        self.fc1 = nn.Linear(32 * 13 * 13, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout1 = (MCDropout if bayesian else nn.Dropout)(0.25)
        self.dropout2 = (MCDropout if bayesian else nn.Dropout)(0.5)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = F.relu(self.fc1(x.view(-1, 32 * 13 * 13)))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = x.view(-1, 32 * 13 * 13)
        x = F.relu(self.fc1(x))
        return x

    def calculate_params(self, dataset: Dataset, **kwargs):
        pass


class BasisFunctionModel(ABC, nn.Module):

    def __init__(self, base: CNN, sigma: float | None, s: float | None, one_hot: bool = True):
        ABC.__init__(self)
        nn.Module.__init__(self)
        self.base = base
        self.sigma = sigma
        self.s = s
        self.one_hot = one_hot

    def features(self, x):
        return self.base.get_features(x)

    def phi_y(self, dataset, batch_size, device):
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        phi_list, Y_list = [], []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                phi_list.append(self.features(x))
                if self.one_hot:
                    target = F.one_hot(y, num_classes=10).float()
                else:
                    target = y.float()
                Y_list.append(target)

        Phi = torch.cat(phi_list, dim=0)
        ones = torch.ones(Phi.size(0), 1, device=Phi.device)
        return torch.cat([Phi, ones], dim=1), torch.cat(Y_list, dim=0)

    def estimate_sigma_and_s(self,
                             dataset,
                             *,
                             batch_size: int = 256,
                             num_steps: int = 1000,
                             lr: float = 1e-2,  # unused but kept for API compatibility
                             init_sigma: float = 0.05,
                             init_s: float = 1.0,
                             rtol: float = 1e-6,
                             jitter: float = 1e-6,
                             device: torch.device | None = None,
                             verbose: bool = True):

        if device is None:
            device = next(self.parameters()).device

        Phi, Y = self.phi_y(dataset, batch_size, device)
        N, K = Phi.shape
        C = Y.shape[1]

        PhiT_Phi = (Phi.T @ Phi)
        eigenvalues0 = torch.linalg.eigvalsh(PhiT_Phi).clamp(min=0.0).to(device=device, dtype=torch.float)

        alpha = torch.tensor(1.0 / (init_s ** 2), dtype=torch.float, device=device)
        beta = torch.tensor(1.0 / (init_sigma ** 2), dtype=torch.float, device=device)

        I_K = torch.eye(K, device=device, dtype=torch.float)

        def compute_posterior(Phi, Y, alpha, beta, jitter_local=1e-6):

            A = alpha * I_K + beta * (Phi.T @ Phi)
            A = A + jitter_local * I_K
            L = torch.linalg.cholesky(A)
            rhs = beta * (Phi.T @ Y)  # (K, C)
            m_N = torch.cholesky_solve(rhs, L)  # (K, C)
            S_N = None
            return m_N, S_N, L

        last_alpha = alpha.clone()
        last_beta = beta.clone()

        for i in range(num_steps):
            alpha_prev = alpha.item()
            beta_prev = beta.item()

            m_N, _, L = compute_posterior(Phi, Y, alpha, beta, jitter_local=jitter)

            eig_scaled = eigenvalues0 * beta  # (K,)
            gamma = torch.sum(eig_scaled / (eig_scaled + alpha)).item()  # scalar

            total_gamma = C * gamma

            sum_m2 = torch.sum(m_N ** 2).item()
            if sum_m2 <= 0.0:
                sum_m2 = 1e-12
            alpha = torch.tensor(total_gamma / sum_m2, dtype=torch.float, device=device)

            Y_pred = Phi @ m_N  # (N, C)
            residuals = Y - Y_pred  # (N, C)
            rss = torch.sum(residuals ** 2).item()

            denom = (N * C - total_gamma)
            if denom <= 0:
                if verbose:
                    print("Warning: denominator <= 0 for beta update; keeping previous beta.")
                beta = beta
            else:
                beta_inv = rss / denom
                beta_inv = max(beta_inv, 1e-12)
                beta = torch.tensor(1.0 / beta_inv, dtype=torch.float, device=device)

            if (abs(alpha_prev - alpha.item()) <= rtol * max(1.0, abs(alpha_prev)) and
                    abs(beta_prev - beta.item()) <= rtol * max(1.0, abs(beta_prev))):
                if verbose:
                    print(f"Converged after {i + 1} iterations (alpha={alpha.item():.6g}, beta={beta.item():.6g}).")
                break
            last_alpha = alpha.clone()
            last_beta = beta.clone()
        else:
            if verbose:
                print(
                    f"Stopped after {num_steps} iterations (no full convergence). alpha={alpha.item():.6g}, beta={beta.item():.6g}.")

        sigma_hat = torch.sqrt(1.0 / beta)
        s_hat = torch.sqrt(1.0 / alpha)

        self.sigma = sigma_hat.detach()
        self.s = s_hat.detach()

        if verbose:
            print(
                f"Found sigma={sigma_hat.item():.6g}, s={s_hat.item():.6g} (alpha={alpha.item():.6g}, beta={beta.item():.6g})")

        return sigma_hat, s_hat



class AnalyticalCNN(BasisFunctionModel, nn.Module):
    def __init__(self, base: CNN, sigma: float | None = None, s: float | None = None, one_hot: bool = True):
        super(AnalyticalCNN, self).__init__(base, sigma, s, one_hot)
        self.m_N = 0
        self.S_N = 0
        self.initialized = False

    def calculate_params(self, dataset: Dataset, *, batch_size: int = 128):
        if self.sigma is None or self.s is None:
            self.estimate_sigma_and_s(dataset, batch_size=batch_size)
        with torch.no_grad():
            phi, Y = self.phi_y(dataset, batch_size, device=next(self.parameters()).device)
            N, D = phi.shape

            I = torch.eye(D, device=phi.device)

            S_N_inv = (1 / self.s**2) * I + (1 / self.sigma**2) * (phi.T @ phi)  # (D, D)
            L = torch.linalg.cholesky(S_N_inv)  # (D,D)
            S_N = torch.cholesky_inverse(L)

            m_N = (1 / self.sigma**2) * S_N @ phi.T @ Y  # (D, C)

            self.m_N = m_N
            self.S_N = S_N
            self.initialized = True

    def predictive_distribution(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi = self.features(x)
        ones = torch.ones(phi.size(0), 1, device=phi.device)
        phi = torch.cat([phi, ones], dim=1)  # (B, D+1)
        mean = phi @ self.m_N  # (B, C)
        epistemic = torch.sum((phi @ self.S_N) * phi, dim=1)  # (B,)
        total_var = (self.sigma ** 2) + epistemic  # (B,)

        C = mean.size(1)
        eyeC = torch.eye(C, device=x.device, dtype=x.dtype)
        cov = total_var[:, None, None] * eyeC  # (B, C, C)

        return mean, cov

    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.training:
            return self.base(x)

        assert self.initialized, "Model parameters not initialized. Call calculate_params first."
        mean, _ = self.predictive_distribution(x)

        return mean

class MfviCNN(BasisFunctionModel, nn.Module):
    def __init__(self, base: nn.Module, sigma: float | None = None, s: float | None = None, one_hot: bool = True):
        super(MfviCNN, self).__init__(base, sigma, s, one_hot)
        self.M = None
        self.S = None
        self.initialized = False

    def calculate_params(self, dataset: Dataset, *,
                         batch_size: int = 128, num_iters: int = 100, device: torch.device | None = None):
        if device is None:
            device = next(self.parameters()).device

        if self.sigma is None or self.s is None:
            self.estimate_sigma_and_s(dataset, batch_size=batch_size, device=device)

        with torch.no_grad():
            phi, Y = self.phi_y(dataset, batch_size, device)
            N, D = phi.shape
            C = Y.shape[1]

        M = nn.Parameter(torch.zeros((D, C), device=device))
        S = nn.Parameter(torch.ones((D, C), device=device) * 0.1)
        optimizer = torch.optim.Adam([M, S], lr=1e-2)
        Y = Y.T
        phi = phi.T
        for _ in range(num_iters):
            optimizer.zero_grad()

            log_lik1 = torch.sum(torch.norm(Y - M.T @ phi, dim=0)**2)
            ss = torch.sum(S ** 2, dim=1)

            log_lik2 = torch.sum(phi.T @ ss * phi)


            log_lik = -0.5 / (self.sigma ** 2) * (log_lik1 + log_lik2)
            log_lik = log_lik - N * C / 2 * torch.log(torch.tensor(2 * torch.pi * (self.sigma ** 2), device=device))

            kl = 0.5 * torch.sum(
                (S ** 2 + M ** 2) / (self.s ** 2)
                - 1.0
                + torch.log((self.s ** 2) / (S ** 2))
            )
            elbo = log_lik - kl
            loss = -elbo
            loss.backward()
            optimizer.step()

        self.M = M.detach()  # (D, C)
        self.S = (S.detach())
        self.initialized = True

    def predictive_distribution(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.initialized, "Model parameters not initialized. Call calculate_params first."

        phi = self.features(x)
        ones = torch.ones(phi.size(0), 1, device=phi.device)
        phi = torch.cat([phi, ones], dim=1)  # (B, D+1)
        phi = phi.T
        mean = self.M.T @ phi  # (B, C)
        ss = torch.sum(self.S ** 2, dim=1)
        epistemic = torch.sum(phi.T @ ss * phi, dim=1)  # (B,)
        total_var = (self.sigma ** 2) + epistemic  # (B,)

        return mean.T, total_var[:, None, None] * torch.eye(mean.size(0), device=x.device, dtype=x.dtype)


    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        if self.training:
            return self.base(x)

        assert self.initialized, "Model parameters not initialized. Call calculate_params first."
        mean, _ = self.predictive_distribution(x)
        return mean

