import torch
import torch.nn as nn
import os
import torch.nn.functional as F

class ASDLoss(nn.Module):
    """
    ASDLoss class defines the standard Cross-Entropy Loss with L2 regularization.
    """
    def __init__(self, lambda_reg=0):
        super(ASDLoss, self).__init__()
        self.ce = nn.CrossEntropyLoss()  # Cross-Entropy Loss
        self.lambda_reg = lambda_reg  # Regularization strength

    def forward(self, logits, labels, model):
        """
        Forward pass for the loss calculation.
        logits: The predicted output logits from the model.
        labels: The ground truth labels.
        model: The model object, used to access parameters for L2 regularization.
        """
        # Calculate the cross-entropy loss
        ce_loss = self.ce(logits, labels)

        # L2 regularization (sum of squared parameters)
        l2_reg = 0
        for param in model.parameters():
            l2_reg += torch.norm(param, 2) ** 2

        # Add L2 regularization term to the loss
        loss = ce_loss + (self.lambda_reg / 2) * l2_reg
        return loss