"""
Base model interface for all detection models
"""

from abc import ABC, abstractmethod
import torch.nn as nn

class BaseDetectionModel(ABC, nn.Module):
    """Abstract base class for all detection models"""

    def __init__(self, num_classes, input_size):
        """
        Args:
            num_classes (int): Number of detection classes
            input_size (tuple): Input image size (width, height)
        """
        super().__init__()
        self.num_classes = num_classes
        self.input_size = input_size

    @abstractmethod
    def forward(self, x):
        """Forward pass through the model"""
        pass

    @abstractmethod
    def predict(self, x, confidence_threshold=0.5, nms_threshold=0.4):
        """Make predictions with post-processing"""
        pass

    @abstractmethod
    def load_pretrained(self, weights_path):
        """Load pre-trained weights"""
        pass

    @abstractmethod
    def save_model(self, save_path):
        """Save model weights"""
        pass

    def get_model_info(self):
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'num_classes': self.num_classes,
            'input_size': self.input_size
        }
