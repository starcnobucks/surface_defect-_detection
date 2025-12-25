import argparse
import yaml
from src.data.data_loader import create_dataloader

def load_dataset_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/data.yaml', help='Path to dataset config YAML')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    dataset_config = load_dataset_config(args.data)

    train_dataloader = create_dataloader(dataset_config, subset='train', batch_size=args.batch_size, shuffle=True)
    val_dataloader = create_dataloader(dataset_config, subset='val', batch_size=args.batch_size, shuffle=False)

    # Dummy training loop - replace with your training here
    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        for images, labels in train_dataloader:
            # Add training code here
            pass

if __name__ == '__main__':
    main()
