"""
Dynamic Adaptive Concept Drift (DACD) - Neural Network Classifier & Loss
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

This module implements:
1. DACD Neural Network Architecture (Section 3.3.1, Eq. 10-15, & Fig. 3):
   BatchNorm1d -> (Optional Embedding: Linear + ReLU for binary-featured streams)
   -> Linear(in, 128) -> ReLU -> Dropout(0.2) -> Linear(128, out)
2. Dynamic Class-Weighted Loss Functions:
   - Class-Weighted Binary Cross-Entropy (CBCE, Eq. 16)
   - Class-Weighted Cross-Entropy (CCE, Eq. 17)
3. Model training with AdamW (lr=0.001, weight_decay=0.01), ReduceLROnPlateau,
   Batch size B=256, Epochs E=50, and optional mixed-precision acceleration.
4. Current-distribution low-confidence sample filter F (Section 3.4.1 & Fig. 4).
"""

from __future__ import annotations
import copy
from typing import Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocessing import compute_class_weights


class DACDNet(nn.Module):
    """
    DACD PyTorch Neural Network Architecture (Section 3.3.1 & Fig. 3).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        use_embedding: bool = False,
        embed_dim: Optional[int] = None,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_embedding = use_embedding

        # 1. Batch Normalization Layer (Eq. 10 - 13)
        self.bn_input = nn.BatchNorm1d(input_dim)

        # 2. Optional Embedding Layer for high-dimensional binary features (Eq. 14 & Fig. 3)
        # Paper Fig. 3: Input -> BN -> Embedding (Linear) -> ReLU -> Linear(128) -> ReLU -> Dropout -> Linear(out)
        current_dim = input_dim
        if use_embedding:
            resolved_embed_dim = int(embed_dim) if embed_dim is not None else max(64, input_dim * 2)
            self.embed_dim = resolved_embed_dim
            self.embedding = nn.Linear(input_dim, resolved_embed_dim)
            self.embed_relu = nn.ReLU()
            current_dim = resolved_embed_dim
        else:
            self.embed_dim = 0
            self.embedding = None
            self.embed_relu = None

        # 3. Main Classifier Layer (Eq. 15)
        # Linear(current_dim, 128) -> ReLU -> Dropout(0.2) -> Linear(128, output_dim)
        self.fc1 = nn.Linear(current_dim, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BatchNorm1d requires at least 2 samples during train mode
        if self.training and x.size(0) == 1:
            x_bn = x
        else:
            x_bn = self.bn_input(x)

        if self.embedding is not None:
            x_bn = self.embed_relu(self.embedding(x_bn))

        h1 = self.relu(self.fc1(x_bn))
        h1_drop = self.dropout(h1)
        out = self.fc2(h1_drop)
        return out


class ClassWeightedBCELoss(nn.Module):
    """
    Class-Weighted Binary Cross-Entropy (CBCE) Loss (Eq. 16):
        L_CBCE = - (1 / N) * sum( w_yi * [ yi * log(sigma(y_hat_i)) + (1 - yi) * log(1 - sigma(y_hat_i)) ] )
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        class_weights: torch.Tensor,
    ) -> torch.Tensor:
        logits_flat = logits.view(-1)
        targets_flat = targets.view(-1).float()
        unweighted_bce = F.binary_cross_entropy_with_logits(logits_flat, targets_flat, reduction="none")

        sample_weights = class_weights[targets_flat.long()]
        weighted_loss = sample_weights * unweighted_bce
        return torch.mean(weighted_loss)


class ClassWeightedCrossEntropyLoss(nn.Module):
    """
    Class-Weighted Cross-Entropy (CCE) Loss (Eq. 17):
        L_CCE = - (1 / N) * sum_i sum_k ( w_k * y_{i,k} * log(P(y=k|x_i)) )
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        class_weights: torch.Tensor,
    ) -> torch.Tensor:
        unweighted_ce = F.cross_entropy(logits, targets, reduction="none")
        sample_weights = class_weights[targets]
        weighted_loss = sample_weights * unweighted_ce
        return torch.mean(weighted_loss)


class DACDModelWrapper:
    """
    High-level training and prediction wrapper for DACD Neural Network.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        use_embedding: Optional[bool] = None,
        embed_dim: Optional[int] = None,
        lr: float = 0.001,
        weight_decay: float = 0.01,
        batch_size: int = 256,
        epochs: int = 50,
        min_lr: float = 1e-4,
        device: Optional[str] = None,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.is_binary = (num_classes == 2)
        self.output_dim = 1 if self.is_binary else num_classes
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.min_lr = min_lr
        self.seed = seed

        self.use_embedding = bool(use_embedding) if use_embedding is not None else False
        self.embed_dim = embed_dim

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.net = DACDNet(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            use_embedding=self.use_embedding,
            embed_dim=self.embed_dim,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=self.min_lr,
        )

        self.cbce_loss = ClassWeightedBCELoss()
        self.cce_loss = ClassWeightedCrossEntropyLoss()
        self.use_amp = (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def _fit_epochs(
        self,
        net: nn.Module,
        optimizer: torch.optim.Optimizer,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int,
        scheduler: Optional[torch.optim.lr_scheduler.ReduceLROnPlateau] = None,
    ) -> float:
        """Runs exact mini-batch SGD over shuffled tensor slices for `epochs`."""
        N = len(y_train)
        if N == 0 or epochs <= 0:
            return 0.0

        # Calculate dynamic class weights (Eq. 2)
        raw_weights = compute_class_weights(y_train, num_classes=self.num_classes)
        class_weights_t = torch.from_numpy(raw_weights).float().to(self.device)

        X_t = torch.from_numpy(np.ascontiguousarray(X_train, dtype=np.float32)).to(self.device)
        y_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.int64)).to(self.device)

        net.train()
        final_epoch_loss = 0.0

        for _ in range(epochs):
            perm = torch.randperm(N, device=self.device)
            total_loss = 0.0
            num_batches = 0

            for start in range(0, N, self.batch_size):
                idx = perm[start : start + self.batch_size]
                # Avoid single-sample trailing batch for BatchNorm1d stability
                if idx.numel() == 1 and N > 1:
                    continue

                batch_x = X_t[idx]
                batch_y = y_t[idx]

                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = net(batch_x)
                    if self.is_binary:
                        loss = self.cbce_loss(outputs, batch_y, class_weights_t)
                    else:
                        loss = self.cce_loss(outputs, batch_y, class_weights_t)

                if self.use_amp:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                total_loss += float(loss.item())
                num_batches += 1

            epoch_avg_loss = total_loss / max(1, num_batches)
            final_epoch_loss = epoch_avg_loss
            if scheduler is not None:
                scheduler.step(epoch_avg_loss)

        return float(final_epoch_loss)

    def build_current_filter(
        self,
        X_curr: np.ndarray,
        y_curr: np.ndarray,
        filter_epochs: int = 10,
    ) -> nn.Module:
        """
        Builds a temporary low-confidence sample filter F aligned with the current
        chunk distribution D'_t (Section 3.4.1 & Fig. 4 in Qi et al., 2026) without
        mutating `self.net` prior to final training on the augmented set D_train.
        """
        filter_net = copy.deepcopy(self.net).to(self.device)
        if filter_epochs <= 0 or len(y_curr) == 0:
            return filter_net

        filter_opt = torch.optim.AdamW(
            filter_net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        self._fit_epochs(
            net=filter_net,
            optimizer=filter_opt,
            X_train=X_curr,
            y_train=y_curr,
            epochs=filter_epochs,
            scheduler=None,
        )
        filter_net.eval()
        return filter_net

    def train_chunk(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> float:
        """
        Trains model on augmented training set D_train for E=50 epochs with batch size B=256.
        Returns final epoch average loss.
        """
        if len(y_train) == 0:
            return 0.0

        # Reset optimizer learning rate to base lr alpha for each training session (Algorithm 1, line 16)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.lr

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=self.min_lr,
        )

        return self._fit_epochs(
            net=self.net,
            optimizer=self.optimizer,
            X_train=X_train,
            y_train=y_train,
            epochs=self.epochs,
            scheduler=self.scheduler,
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicts discrete class indices for input samples X."""
        self.net.eval()
        X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            outputs = self.net(X_t)
            if self.is_binary:
                probs = torch.sigmoid(outputs).view(-1)
                preds = (probs >= 0.5).long().cpu().numpy()
            else:
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
        return preds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predicts class probabilities for input samples X."""
        self.net.eval()
        X_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(self.device)
        with torch.no_grad():
            outputs = self.net(X_t)
            if self.is_binary:
                p1 = torch.sigmoid(outputs).view(-1, 1)
                p0 = 1.0 - p1
                probs = torch.cat([p0, p1], dim=1).cpu().numpy()
            else:
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
        return probs

    def get_model_size_mb(self) -> float:
        """Computes total memory size of model parameters and buffers in MB."""
        param_bytes = sum(p.numel() * p.element_size() for p in self.net.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in self.net.buffers())
        return float((param_bytes + buffer_bytes) / (1024.0 * 1024.0))

    def evaluate_accuracy(
        self,
        X: np.ndarray,
        y: np.ndarray,
        return_preds: bool = False,
    ) -> Tuple[float, int] | Tuple[float, int, np.ndarray]:
        """Computes racc_t: (accuracy, hits) and optionally predictions."""
        preds = self.predict(X)
        hits = int(np.sum(preds == y))
        acc = float(hits) / float(len(y))
        if return_preds:
            return acc, hits, preds
        return acc, hits
