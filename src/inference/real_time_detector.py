"""
Real-time defect detection module
"""

import cv2
import numpy as np
import torch
from pathlib import Path
import time
import argparse
from queue import Queue
import threading

from ..models.yolo.yolo11_model import YOLO11Model
from ..data.data_preprocessor import ImagePreprocessor

class RealTimeDefectDetector:
    """Real-time defect detection system"""

    def __init__(self, model_path, config=None, device='auto'):
        """
        Args:
            model_path: Path to trained model
            config: Configuration dictionary
            device: Computing device
        """
        self.config = config or {}
        self.device = self._setup_device(device)

        # Load model
        self.model = self._load_model(model_path)

        # Setup preprocessor
        input_size = self.config.get('input_size', (640, 640))
        self.preprocessor = ImagePreprocessor(target_size=input_size)

        # Detection parameters
        self.conf_threshold = self.config.get('confidence_threshold', 0.5)
        self.nms_threshold = self.config.get('nms_threshold', 0.4)

        # Class names
        self.class_names = self.config.get('classes', [])

        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0

    def _setup_device(self, device):
        """Setup computing device"""
        if device == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'
        return device

    def _load_model(self, model_path):
        """Load trained model"""
        if str(model_path).endswith('.pt'):
            # YOLO model
            model = YOLO11Model()
            model.load_pretrained(model_path)
            return model
        else:
            raise ValueError(f"Unsupported model format: {model_path}")

    def detect_image(self, image):
        """
        Detect defects in a single image

        Args:
            image: Input image (numpy array)

        Returns:
            dict: Detection results
        """
        original_shape = image.shape[:2]

        # Preprocess image
        input_tensor = self.preprocessor.preprocess_image(image)
        input_tensor = input_tensor.unsqueeze(0)  # Add batch dimension

        # Run inference
        start_time = time.time()
        with torch.no_grad():
            detections = self.model.predict(
                input_tensor, 
                confidence_threshold=self.conf_threshold,
                nms_threshold=self.nms_threshold
            )
        inference_time = time.time() - start_time

        # Process results
        result = {
            'detections': detections[0] if detections else {},
            'inference_time': inference_time,
            'original_shape': original_shape,
            'input_shape': input_tensor.shape[2:]
        }

        return result

    def detect_video_stream(self, source=0, display=True, save_path=None):
        """
        Detect defects in video stream

        Args:
            source: Video source (camera index, video file, or RTSP stream)
            display: Whether to display results
            save_path: Path to save output video
        """
        # Open video capture
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video source: {source}")

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Setup video writer if saving
        video_writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

        print(f"Starting real-time detection... Press 'q' to quit")
        print(f"Video properties: {width}x{height} @ {fps} FPS")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Detect defects
                results = self.detect_image(frame)

                # Visualize results
                annotated_frame = self.visualize_detections(frame, results)

                # Update FPS
                self._update_fps()
                cv2.putText(annotated_frame, f'FPS: {self.current_fps:.1f}', 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Display frame
                if display:
                    cv2.imshow('Defect Detection', annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                # Save frame
                if video_writer:
                    video_writer.write(annotated_frame)

        except KeyboardInterrupt:
            print("\nDetection stopped by user")

        finally:
            # Cleanup
            cap.release()
            if video_writer:
                video_writer.release()
            if display:
                cv2.destroyAllWindows()

    def visualize_detections(self, image, results):
        """
        Visualize detection results on image

        Args:
            image: Original image
            results: Detection results

        Returns:
            numpy.ndarray: Annotated image
        """
        annotated = image.copy()
        detections = results['detections']

        if len(detections.get('boxes', [])) == 0:
            return annotated

        boxes = detections['boxes']
        scores = detections['scores']
        classes = detections['classes']

        # Define colors for different classes
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]

        for i, (box, score, cls) in enumerate(zip(boxes, scores, classes)):
            x1, y1, x2, y2 = box.astype(int)
            color = colors[cls % len(colors)]

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"{self.class_names[cls] if cls < len(self.class_names) else f'Class {cls}'}"
            label += f": {score:.2f}"

            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(annotated, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        return annotated

    def _update_fps(self):
        """Update FPS counter"""
        self.fps_counter += 1
        if self.fps_counter >= 30:  # Update every 30 frames
            current_time = time.time()
            elapsed_time = current_time - self.fps_start_time
            self.current_fps = self.fps_counter / elapsed_time
            self.fps_counter = 0
            self.fps_start_time = current_time

def main():
    """Main function for command line usage"""
    parser = argparse.ArgumentParser(description='Real-time Defect Detection')
    parser.add_argument('--model', type=str, required=True, 
                       help='Path to trained model')
    parser.add_argument('--source', type=str, default='0',
                       help='Video source (camera index, file path, or RTSP stream)')
    parser.add_argument('--config', type=str,
                       help='Path to configuration file')
    parser.add_argument('--output', type=str,
                       help='Path to save output video')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable display window')

    args = parser.parse_args()

    # Load configuration
    config = {}
    if args.config:
        import yaml
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)

    # Initialize detector
    detector = RealTimeDefectDetector(args.model, config)

    # Convert source
    source = args.source
    if source.isdigit():
        source = int(source)

    # Start detection
    detector.detect_video_stream(
        source=source,
        display=not args.no_display,
        save_path=args.output
    )

if __name__ == '__main__':
    main()
