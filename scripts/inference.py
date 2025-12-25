#!/usr/bin/env python3
"""
Inference script for defect detection
"""

import argparse
import cv2
from pathlib import Path

from src.inference.real_time_detector import RealTimeDefectDetector
from src.utils.config_parser import ConfigParser

def main():
    """Main inference function"""
    parser = argparse.ArgumentParser(description='Defect Detection Inference')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--source', type=str, required=True,
                       help='Input source (image, video, camera, or directory)')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output', type=str,
                       help='Output path for results')
    parser.add_argument('--conf-threshold', type=float, default=0.5,
                       help='Confidence threshold')
    parser.add_argument('--nms-threshold', type=float, default=0.4,
                       help='NMS threshold')
    parser.add_argument('--device', type=str, default='auto',
                       help='Inference device')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable display window')

    args = parser.parse_args()

    # Load configuration
    config_parser = ConfigParser(args.config)
    config = config_parser.config

    # Override thresholds
    config['confidence_threshold'] = args.conf_threshold
    config['nms_threshold'] = args.nms_threshold

    # Initialize detector
    detector = RealTimeDefectDetector(
        model_path=args.model,
        config=config,
        device=args.device
    )

    print(f"Model loaded: {args.model}")
    print(f"Input source: {args.source}")
    print(f"Confidence threshold: {args.conf_threshold}")
    print(f"NMS threshold: {args.nms_threshold}")

    # Determine source type
    source_path = Path(args.source)

    if args.source.isdigit() or args.source.startswith(('rtsp://', 'http://')):
        # Camera or stream
        print("Processing video stream...")
        detector.detect_video_stream(
            source=int(args.source) if args.source.isdigit() else args.source,
            display=not args.no_display,
            save_path=args.output
        )

    elif source_path.is_file():
        if source_path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']:
            # Single image
            print("Processing single image...")
            image = cv2.imread(str(source_path))
            results = detector.detect_image(image)

            # Visualize and save
            annotated = detector.visualize_detections(image, results)

            if not args.no_display:
                cv2.imshow('Detection Result', annotated)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

            if args.output:
                cv2.imwrite(args.output, annotated)
                print(f"Result saved to: {args.output}")

        else:
            # Video file
            print("Processing video file...")
            detector.detect_video_stream(
                source=str(source_path),
                display=not args.no_display,
                save_path=args.output
            )

    elif source_path.is_dir():
        # Directory of images
        print("Processing image directory...")
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []

        for ext in image_extensions:
            image_files.extend(source_path.glob(f'*{ext}'))
            image_files.extend(source_path.glob(f'*{ext.upper()}'))

        if args.output:
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)

        for i, image_file in enumerate(image_files):
            print(f"Processing {i+1}/{len(image_files)}: {image_file.name}")

            image = cv2.imread(str(image_file))
            results = detector.detect_image(image)

            # Visualize
            annotated = detector.visualize_detections(image, results)

            if args.output:
                output_path = output_dir / f"result_{image_file.name}"
                cv2.imwrite(str(output_path), annotated)

            if not args.no_display:
                cv2.imshow('Detection Result', annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

        if not args.no_display:
            cv2.destroyAllWindows()

        print(f"Processed {len(image_files)} images")

    else:
        raise ValueError(f"Invalid source: {args.source}")

if __name__ == '__main__':
    main()
