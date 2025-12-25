"""
YOLO11 model implementation for defect detection
"""

import torch
import torch.nn as nn
from ultralytics import YOLO
from src.models.base_model import BaseDetectionModel
import cv2
import numpy as np

class YOLO11Model(BaseDetectionModel):
    """YOLO11 implementation using Ultralytics"""

    def __init__(self, model_size='n', num_classes=5, input_size=(640, 640), pretrained=True):
        """
        Args:
            model_size (str): Model size ('n', 's', 'm', 'l', 'x')
            num_classes (int): Number of classes
            input_size (tuple): Input image size
            pretrained (bool): Load pretrained weights
        """
        super().__init__(num_classes, input_size)
        self.model_size = model_size

        # Initialize YOLO model
        model_name = f"yolo11{model_size}.pt" if pretrained else f"yolo11{model_size}.yaml"
        self.model = YOLO(model_name)

        # Configure for custom classes if needed
        if num_classes != 80:  # COCO has 80 classes
            self.configure_custom_classes(num_classes)

    def configure_custom_classes(self, num_classes):
        """Configure model for custom number of classes"""
        # This would typically involve modifying the model head
        # For simplicity, we'll assume the model is retrained
        pass

    def forward(self, x):
        """Forward pass through YOLO model"""
        return self.model(x)

    def predict(self, x, confidence_threshold=0.5, nms_threshold=0.4):
        """
        Make predictions with post-processing

        Args:
            x: Input image(s)
            confidence_threshold: Confidence threshold
            nms_threshold: NMS threshold

        Returns:
            List of detections
        """
        # Configure prediction parameters
        self.model.conf = confidence_threshold
        self.model.iou = nms_threshold

        # Make prediction
        results = self.model(x, verbose=False)

        # Process results
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                detection = {
                    'boxes': boxes.xyxy.cpu().numpy(),  # x1, y1, x2, y2
                    'scores': boxes.conf.cpu().numpy(),
                    'classes': boxes.cls.cpu().numpy().astype(int),
                    'xyxy': boxes.xyxy.cpu().numpy(),
                    'xywh': boxes.xywh.cpu().numpy()
                }
            else:
                detection = {
                    'boxes': np.array([]),
                    'scores': np.array([]),
                    'classes': np.array([]),
                    'xyxy': np.array([]),
                    'xywh': np.array([])
                }
            detections.append(detection)

        return detections

    def train_model(self, data_yaml, epochs=100, batch_size=16, **kwargs):
        """
        Train the YOLO model

        Args:
            data_yaml: Path to dataset YAML file
            epochs: Number of training epochs
            batch_size: Batch size
            **kwargs: Additional training parameters
        """
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            **kwargs
        )
        return results

    def validate_model(self, data_yaml, **kwargs):
        """Validate the model"""
        return self.model.val(data=data_yaml, **kwargs)

    def load_pretrained(self, weights_path):
        """Load pre-trained weights"""
        self.model = YOLO(weights_path)

    def save_model(self, save_path):
        """Save model weights"""
        self.model.save(save_path)

    def export_model(self, format='onnx', **kwargs):
        """
        Export model to different formats

        Args:
            format: Export format ('onnx', 'trt', 'coreml', etc.)
        """
        return self.model.export(format=format, **kwargs)

class YOLOPostProcessor:
    """Post-processing utilities for YOLO predictions"""

    @staticmethod
    def convert_boxes(boxes, input_size, original_size):
        """Convert boxes from input size to original size"""
        input_h, input_w = input_size
        orig_h, orig_w = original_size

        scale_x = orig_w / input_w
        scale_y = orig_h / input_h

        # Scale boxes
        scaled_boxes = boxes.copy()
        scaled_boxes[:, [0, 2]] *= scale_x  # x coordinates
        scaled_boxes[:, [1, 3]] *= scale_y  # y coordinates

        return scaled_boxes

    @staticmethod
    def filter_predictions(detections, min_score=0.5, max_detections=100):
        """Filter predictions by score and limit number"""
        filtered_detections = []

        for detection in detections:
            scores = detection['scores']
            if len(scores) == 0:
                filtered_detections.append(detection)
                continue

            # Filter by minimum score
            mask = scores >= min_score

            # Limit number of detections
            if mask.sum() > max_detections:
                # Keep top scoring detections
                top_indices = np.argsort(scores[mask])[-max_detections:]
                mask_indices = np.where(mask)[0][top_indices]
            else:
                mask_indices = np.where(mask)[0]

            filtered_detection = {
                'boxes': detection['boxes'][mask_indices],
                'scores': detection['scores'][mask_indices],
                'classes': detection['classes'][mask_indices],
                'xyxy': detection['xyxy'][mask_indices],
                'xywh': detection['xywh'][mask_indices]
            }
            filtered_detections.append(filtered_detection)

        return filtered_detections
