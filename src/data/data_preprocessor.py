"""
Image preprocessing utilities for defect detection
"""

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

class ImagePreprocessor:
    """Image preprocessing pipeline for defect detection"""

    def __init__(self, target_size=(640, 640), normalize=True):
        """
        Args:
            target_size (tuple): Target image size (width, height)
            normalize (bool): Whether to normalize pixel values
        """
        self.target_size = target_size
        self.normalize = normalize

        if normalize:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(target_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize(target_size),
                transforms.ToTensor()
            ])

    def preprocess_image(self, image):
        """
        Preprocess a single image

        Args:
            image: Input image (numpy array or PIL Image)

        Returns:
            torch.Tensor: Preprocessed image tensor
        """
        if isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return self.transform(image)

    def preprocess_batch(self, images):
        """
        Preprocess a batch of images

        Args:
            images: List of images

        Returns:
            torch.Tensor: Batch of preprocessed images
        """
        processed_images = []
        for image in images:
            processed_images.append(self.preprocess_image(image))

        return torch.stack(processed_images)

    def denormalize(self, tensor):
        """
        Denormalize tensor for visualization

        Args:
            tensor: Normalized tensor

        Returns:
            numpy.ndarray: Denormalized image
        """
        if self.normalize:
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])

            # Denormalize
            tensor = tensor * std.view(3, 1, 1) + mean.view(3, 1, 1)

        # Convert to numpy and clip values
        image = tensor.permute(1, 2, 0).cpu().numpy()
        image = np.clip(image, 0, 1)
        image = (image * 255).astype(np.uint8)

        return image

def resize_with_aspect_ratio(image, target_size, fill_color=(114, 114, 114)):
    """
    Resize image while maintaining aspect ratio

    Args:
        image: Input image
        target_size: Target size (width, height)
        fill_color: Fill color for padding

    Returns:
        numpy.ndarray: Resized image with padding
    """
    h, w = image.shape[:2]
    target_w, target_h = target_size

    # Calculate scaling factor
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    # Resize image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Create padded image
    padded = np.full((target_h, target_w, 3), fill_color, dtype=np.uint8)

    # Calculate padding offsets
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2

    # Place resized image in center
    padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return padded, scale, (x_offset, y_offset)

def adjust_boxes(boxes, scale, offset):
    """
    Adjust bounding boxes after resize with aspect ratio

    Args:
        boxes: Original boxes in YOLO format
        scale: Scaling factor
        offset: Padding offset (x_offset, y_offset)

    Returns:
        numpy.ndarray: Adjusted boxes
    """
    if len(boxes) == 0:
        return boxes

    adjusted_boxes = boxes.copy()
    x_offset, y_offset = offset

    # Adjust center coordinates and sizes
    adjusted_boxes[:, 0] = (boxes[:, 0] * scale + x_offset)  # x_center
    adjusted_boxes[:, 1] = (boxes[:, 1] * scale + y_offset)  # y_center
    adjusted_boxes[:, 2] = boxes[:, 2] * scale  # width
    adjusted_boxes[:, 3] = boxes[:, 3] * scale  # height

    return adjusted_boxes
