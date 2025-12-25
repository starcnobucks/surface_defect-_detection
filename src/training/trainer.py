"""
Main training class for defect detection models
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import time
import yaml
from pathlib import Path
import logging
from tqdm import tqdm

class DefectDetectionTrainer:
    """Main trainer class for defect detection models"""

    def __init__(self, model, config, device='auto'):
        """
        Args:
            model: Detection model
            config: Training configuration
            device: Computing device
        """
        self.model = model
        self.config = config
        self.device = self._setup_device(device)
        self.model.to(self.device)

        # Setup training components
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        self.criterion = self._setup_criterion()

        # Training state
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.training_history = {'train_loss': [], 'val_loss': []}

        # Setup logging
        self.logger = self._setup_logger()

    def _setup_device(self, device):
        """Setup computing device"""
        if device == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
            elif torch.backends.mps.is_available():
                device = 'mps'
            else:
                device = 'cpu'

        self.logger.info(f"Using device: {device}")
        return torch.device(device)

    def _setup_optimizer(self):
        """Setup optimizer"""
        optimizer_name = self.config.get('optimizer', 'adamw').lower()
        lr = self.config.get('learning_rate', 0.001)

        if optimizer_name == 'adamw':
            return optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        elif optimizer_name == 'adam':
            return optim.Adam(self.model.parameters(), lr=lr)
        elif optimizer_name == 'sgd':
            return optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

    def _setup_scheduler(self):
        """Setup learning rate scheduler"""
        scheduler_name = self.config.get('scheduler', 'cosine').lower()
        epochs = self.config.get('epochs', 100)

        if scheduler_name == 'cosine':
            return CosineAnnealingLR(self.optimizer, T_max=epochs)
        elif scheduler_name == 'step':
            return StepLR(self.optimizer, step_size=30, gamma=0.1)
        else:
            return None

    def _setup_criterion(self):
        """Setup loss criterion"""
        # For YOLO models, loss is typically handled internally
        # This is a placeholder for custom loss functions
        return nn.MSELoss()

    def _setup_logger(self):
        """Setup logger"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        return logging.getLogger(__name__)

    def train_epoch(self, train_dataloader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_dataloader)

        with tqdm(train_dataloader, desc=f'Epoch {self.current_epoch}') as pbar:
            for batch_idx, batch in enumerate(pbar):
                # Forward pass
                self.optimizer.zero_grad()

                # For YOLO models, this would typically use the model's built-in training
                # This is a simplified version
                images = batch['images']
                targets = batch['labels']

                # Move to device
                if isinstance(images, torch.Tensor):
                    images = images.to(self.device)

                # Forward pass (simplified)
                outputs = self.model(images)

                # Calculate loss (this would be model-specific)
                loss = self._calculate_loss(outputs, targets)

                # Backward pass
                loss.backward()
                self.optimizer.step()

                # Update metrics
                total_loss += loss.item()
                avg_loss = total_loss / (batch_idx + 1)

                # Update progress bar
                pbar.set_postfix({'Loss': f'{avg_loss:.4f}'})

        return total_loss / num_batches

    def _calculate_loss(self, outputs, targets):
        """Calculate loss (placeholder implementation)"""
        # This would be implemented based on the specific model
        # For YOLO, the loss calculation is typically handled internally
        return torch.tensor(0.0, requires_grad=True)

    def validate_epoch(self, val_dataloader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_dataloader)

        with torch.no_grad():
            for batch in val_dataloader:
                images = batch['images']
                targets = batch['labels']

                # Move to device
                if isinstance(images, torch.Tensor):
                    images = images.to(self.device)

                # Forward pass
                outputs = self.model(images)
                loss = self._calculate_loss(outputs, targets)

                total_loss += loss.item()

        return total_loss / num_batches

    def train(self, train_dataloader, val_dataloader=None, resume_from=None):
        """Main training loop"""
        epochs = self.config.get('epochs', 100)
        save_dir = Path(self.config.get('save_dir', './models/trained'))
        save_dir.mkdir(parents=True, exist_ok=True)

        # Resume from checkpoint if specified
        if resume_from:
            self.load_checkpoint(resume_from)

        self.logger.info(f"Starting training for {epochs} epochs")

        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            start_time = time.time()

            # Train epoch
            train_loss = self.train_epoch(train_dataloader)

            # Validate epoch
            val_loss = None
            if val_dataloader:
                val_loss = self.validate_epoch(val_dataloader)

            # Update learning rate
            if self.scheduler:
                self.scheduler.step()

            # Update history
            self.training_history['train_loss'].append(train_loss)
            if val_loss is not None:
                self.training_history['val_loss'].append(val_loss)

            # Log progress
            epoch_time = time.time() - start_time
            log_msg = f"Epoch {epoch}: train_loss={train_loss:.4f}"
            if val_loss is not None:
                log_msg += f", val_loss={val_loss:.4f}"
            log_msg += f", time={epoch_time:.2f}s"
            self.logger.info(log_msg)

            # Save checkpoint
            if val_loss is not None and val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_checkpoint(save_dir / 'best_model.pt')
                self.logger.info(f"New best model saved with val_loss: {val_loss:.4f}")

            # Save regular checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(save_dir / f'checkpoint_epoch_{epoch}.pt')

        self.logger.info("Training completed!")
        return self.training_history

    def save_checkpoint(self, path):
        """Save training checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_loss': self.best_loss,
            'training_history': self.training_history,
            'config': self.config
        }

        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        torch.save(checkpoint, path)

    def load_checkpoint(self, path):
        """Load training checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        self.training_history = checkpoint['training_history']

        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        self.logger.info(f"Resumed training from epoch {self.current_epoch}")
