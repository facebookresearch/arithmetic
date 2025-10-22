import torch
from src.utils import to_angle


class CustomLoss(torch.nn.Module):
    def __init__(self, alpha, reduction="mean"):
        super(CustomLoss, self).__init__()
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        pred_norm = torch.norm(inputs, dim=1, keepdim=True)
        loss_regularizer = (pred_norm**2) + 1.0 / (pred_norm**2 + 1e-6)
        loss_mse = torch.nn.functional.mse_loss(inputs.float(), targets.float(), reduction="none").sum(dim=1).unsqueeze(1)
        if self.reduction == "mean":
            loss_regularizer = torch.mean(loss_regularizer)
            loss_mse = torch.mean(loss_mse)
        return loss_mse + self.alpha * loss_regularizer

    def __repr__(self):
        return "MSE + norm"


class CustomLoss2(torch.nn.Module):
    def __init__(self, alpha, reduction="mean"):
        super(CustomLoss2, self).__init__()
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        pred_norm = torch.norm(inputs, dim=1, keepdim=True)
        loss_regularizer = self.alpha * (pred_norm**2) + (1.0 + self.alpha) / (pred_norm**2 + 1e-6)
        loss_mse = torch.nn.functional.mse_loss(inputs.float(), targets.float(), reduction="none").sum(dim=1).unsqueeze(1)
        if self.reduction == "mean":
            loss_regularizer = torch.mean(loss_regularizer)
            loss_mse = torch.mean(loss_mse)
        return loss_mse + loss_regularizer

    def __repr__(self):
        return "MSE + norm"


class AngleLoss(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super(AngleLoss, self).__init__()
        self.reduction = reduction

    def forward(self, inputs, targets):
        angle_inputs = to_angle(inputs)
        angle_targets = to_angle(targets)
        difference = angle_inputs - angle_targets
        difference = torch.where(
            difference > torch.pi, difference - 2 * torch.pi, torch.where(difference < -torch.pi, difference + 2 * torch.pi, difference)
        )
        loss = (difference**2).unsqueeze(1)
        if self.reduction == "mean":
            loss = torch.mean(loss)
        return loss


class MSELoss(torch.nn.Module):
    def __init__(self, reduction="mean"):
        super(MSELoss, self).__init__()
        self.reduction = reduction

    def forward(self, inputs, targets):
        loss_mse = torch.nn.functional.mse_loss(inputs.float(), targets.float(), reduction="none").sum(dim=1).unsqueeze(1)
        if self.reduction == "mean":
            loss_mse = torch.mean(loss_mse)
        return loss_mse
