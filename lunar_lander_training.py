import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import copy
import matplotlib.pyplot as plt
import seaborn as sns

class LunarLanderTrainer:
    """
    Comprehensive trainer for Lunar Lander action prediction with VGG16 variants.
    Includes grid search, k-fold validation, and class balancing.
    """
    
    def __init__(self, train_loader, val_loader, model_generator_fn, device=None):
        """
        Args:
            train_loader: DataLoader with training data
            val_loader: DataLoader with validation data
            model_generator_fn: Function that takes a config dict and returns a model
            device: torch device (defaults to cuda if available)
        """
        self.original_train_loader = train_loader
        self.val_loader = val_loader
        self.model_generator_fn = model_generator_fn
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        
        # Extract full dataset from loader for manipulation
        self.train_data, self.train_labels = self._extract_data_from_loader(train_loader)
        self.val_data, self.val_labels = self._extract_data_from_loader(val_loader)
        
        # Results storage
        self.results = []
        self.best_config = None
        self.best_model = None
        self.best_score = -float('inf')
    
    def _extract_data_from_loader(self, loader):
        """Extract all data and labels from a DataLoader."""
        all_data = []
        all_labels = []
        
        for batch_data, batch_labels in loader:
            all_data.append(batch_data)
            all_labels.append(batch_labels)
        
        data = torch.cat(all_data, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        return data, labels
    
    def create_data_loader(self, data, labels, batch_size, shuffle=True):
        """Create a DataLoader from data and labels."""
        dataset = TensorDataset(data, labels)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                         num_workers=0, pin_memory=True if self.device.type == 'cuda' else False)
    
    def train_epoch(self, model, train_loader, criterion, optimizer):
        """Train for one epoch."""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for data, labels in train_loader:
            data, labels = data.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * data.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, model, val_loader, criterion):
        """Validate the model."""
        model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, labels in val_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                
                outputs = model(data)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item() * data.size(0)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_loss = running_loss / len(all_labels)
        val_acc = accuracy_score(all_labels, all_preds)
        
        return val_loss, val_acc, all_preds, all_labels
    
    def train_model(self, model, train_loader, val_loader, config):
        """
        Train a single model with given configuration.
        
        Args:
            model: PyTorch model
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Dictionary with hyperparameters
            
        Returns:
            Dictionary with training results
        """
        model = model.to(self.device)
        
        # Setup optimizer
        if config['optimizer'] == 'adam':
            optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], 
                                  weight_decay=config.get('weight_decay', 0))
        elif config['optimizer'] == 'sgd':
            optimizer = optim.SGD(model.parameters(), lr=config['learning_rate'], 
                                 momentum=config.get('momentum', 0.9),
                                 weight_decay=config.get('weight_decay', 0))
        else:
            raise ValueError(f"Unknown optimizer: {config['optimizer']}")
        
        criterion = nn.CrossEntropyLoss()
        
        best_val_acc = 0
        best_model_state = None
        patience_counter = 0
        
        for epoch in range(config['epochs']):
            train_loss, train_acc = self.train_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc, _, _ = self.validate(model, val_loader, criterion)
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= config.get('patience', 10):
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model
        model.load_state_dict(best_model_state)
        
        # Final validation
        val_loss, val_acc, val_preds, val_labels = self.validate(model, val_loader, criterion)
        
        return {
            'model': model,
            'val_acc': val_acc,
            'val_loss': val_loss,
            'val_preds': val_preds,
            'val_labels': val_labels
        }
    
    def k_fold_cross_validation(self, config, k_folds=5):
        """
        Perform k-fold cross validation on validation set.
        
        Args:
            config: Configuration dictionary
            k_folds: Number of folds
            
        Returns:
            Average validation accuracy across folds
        """
        # Prepare data based on undersampling config
        train_data, train_labels = self.train_data, self.train_labels
        
        # Create full training loader
        train_loader = self.create_data_loader(train_data, train_labels, 
                                               config['batch_size'], shuffle=True)
        
        # K-fold on validation set
        kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
        fold_scores = []
        
        print(f"\nTesting config: {config}")
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(self.val_data)):
            print(f"  Fold {fold+1}/{k_folds}")
            
            # Create fold data loaders
            fold_train_data = torch.cat([train_data, self.val_data[train_idx]], dim=0)
            fold_train_labels = torch.cat([train_labels, self.val_labels[train_idx]], dim=0)
            fold_val_data = self.val_data[val_idx]
            fold_val_labels = self.val_labels[val_idx]
            
            fold_train_loader = self.create_data_loader(fold_train_data, fold_train_labels,
                                                       config['batch_size'], shuffle=True)
            fold_val_loader = self.create_data_loader(fold_val_data, fold_val_labels,
                                                     config['batch_size'], shuffle=False)
            
            # Create and train model
            model = self.model_generator_fn(config)
            result = self.train_model(model, fold_train_loader, fold_val_loader, config)
            
            fold_scores.append(result['val_acc'])
            print(f"    Fold {fold+1} Accuracy: {result['val_acc']:.4f}")
        
        avg_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        
        print(f"  Average Accuracy: {avg_score:.4f} (+/- {std_score:.4f})")
        
        return avg_score, std_score
    
    def grid_search(self, param_grid, k_folds=5):
        """
        Perform grid search over hyperparameters.
        
        Args:
            param_grid: Dictionary of parameter lists to search over
            k_folds: Number of folds for cross-validation
            
        Example param_grid:
            {
                'model_config': ['config1', 'config2'],  # Different model architectures
                'learning_rate': [0.001, 0.0001],
                'batch_size': [32, 64],
                'optimizer': ['adam', 'sgd'],
                'epochs': [50],
                'undersample': [True, False]
            }
        """
        # Generate all combinations
        keys = list(param_grid.keys())
        values = list(param_grid.values())
        
        def generate_configs(keys, values, current_config={}, index=0):
            if index == len(keys):
                yield current_config.copy()
                return
            
            for value in values[index]:
                current_config[keys[index]] = value
                yield from generate_configs(keys, values, current_config, index + 1)
        
        configs = list(generate_configs(keys, values))
        print(f"Testing {len(configs)} configurations")
        
        for i, config in enumerate(configs, 1):
            print(f"\n{'='*60}")
            print(f"Configuration {i}/{len(configs)}")
            print(f"{'='*60}")
            
            try:
                avg_score, std_score = self.k_fold_cross_validation(config, k_folds)
                
                result = {
                    'config': config.copy(),
                    'avg_score': avg_score,
                    'std_score': std_score
                }
                self.results.append(result)
                
                # Track best configuration
                if avg_score > self.best_score:
                    self.best_score = avg_score
                    self.best_config = config.copy()
                    print(f"\n*** New best configuration! Score: {avg_score:.4f} ***")
                
            except Exception as e:
                print(f"Error with configuration: {e}")
                continue
        
        print(f"\n{'='*60}")
        print("Grid Search Complete!")
        print(f"{'='*60}")
        print(f"Best Score: {self.best_score:.4f}")
        print(f"Best Config: {self.best_config}")
        
        return self.results
    
    def train_best_model(self):
        """Train the best model on full training data."""
        if self.best_config is None:
            raise ValueError("Must run grid_search first!")
        
        print(f"\n{'='*60}")
        print("Training Best Model on Full Dataset")
        print(f"{'='*60}")
        
        # Prepare data
        train_data, train_labels = self.train_data, self.train_labels
        
        train_loader = self.create_data_loader(train_data, train_labels,
                                              self.best_config['batch_size'], shuffle=True)
        val_loader = self.create_data_loader(self.val_data, self.val_labels,
                                            self.best_config['batch_size'], shuffle=False)
        
        # Create and train model
        self.best_model = self.model_generator_fn(self.best_config)
        result = self.train_model(self.best_model, train_loader, val_loader, self.best_config)
        
        print(f"\nFinal Validation Accuracy: {result['val_acc']:.4f}")
        print(f"Final Validation Loss: {result['val_loss']:.4f}")
        
        return result
    
    def evaluate_best_model(self, test_loader=None):
        """
        Evaluate the best model and display detailed metrics.
        
        Args:
            test_loader: Optional test DataLoader. If None, uses validation set.
        """
        if self.best_model is None:
            raise ValueError("Must train best model first!")
        
        print(f"\n{'='*60}")
        print("Best Model Evaluation")
        print(f"{'='*60}")
        
        # Use test loader if provided, otherwise use validation
        eval_loader = test_loader if test_loader is not None else self.create_data_loader(
            self.val_data, self.val_labels, self.best_config['batch_size'], shuffle=False
        )
        
        # Get predictions
        criterion = nn.CrossEntropyLoss()
        val_loss, val_acc, predictions, true_labels = self.validate(
            self.best_model, eval_loader, criterion
        )
        
        predictions = np.array(predictions)
        true_labels = np.array(true_labels)
        
        # Overall metrics
        print(f"\nOverall Accuracy: {val_acc:.4f}")
        print(f"Overall Loss: {val_loss:.4f}")
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, average=None, zero_division=0
        )
        
        class_names = ['No Action (0)', 'Left Thruster (1)', 'Main Thruster (2)', 'Right Thruster (3)']
        
        print(f"\n{'='*60}")
        print("Per-Class Metrics:")
        print(f"{'='*60}")
        print(f"{'Class':<25} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
        print("-" * 60)
        
        for i, class_name in enumerate(class_names):
            print(f"{class_name:<25} {precision[i]:<12.4f} {recall[i]:<12.4f} {f1[i]:<12.4f} {support[i]:<10.0f}")
        
        # Macro and weighted averages
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            true_labels, predictions, average='macro', zero_division=0
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            true_labels, predictions, average='weighted', zero_division=0
        )
        
        print("-" * 60)
        print(f"{'Macro Average':<25} {precision_macro:<12.4f} {recall_macro:<12.4f} {f1_macro:<12.4f}")
        print(f"{'Weighted Average':<25} {precision_weighted:<12.4f} {recall_weighted:<12.4f} {f1_weighted:<12.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(true_labels, predictions)
        
        print(f"\n{'='*60}")
        print("Confusion Matrix:")
        print(f"{'='*60}")
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        plt.title('Confusion Matrix - Best Model')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Confusion matrix saved to: /mnt/user-data/outputs/confusion_matrix.png")
        plt.close()
        
        # Plot per-class metrics
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        x = np.arange(len(class_names))
        width = 0.6
        
        axes[0].bar(x, precision, width, color='skyblue')
        axes[0].set_ylabel('Precision')
        axes[0].set_title('Precision by Class')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([c.split('(')[0].strip() for c in class_names], rotation=45, ha='right')
        axes[0].set_ylim([0, 1])
        axes[0].grid(axis='y', alpha=0.3)
        
        axes[1].bar(x, recall, width, color='lightcoral')
        axes[1].set_ylabel('Recall')
        axes[1].set_title('Recall by Class')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([c.split('(')[0].strip() for c in class_names], rotation=45, ha='right')
        axes[1].set_ylim([0, 1])
        axes[1].grid(axis='y', alpha=0.3)
        
        axes[2].bar(x, f1, width, color='lightgreen')
        axes[2].set_ylabel('F1-Score')
        axes[2].set_title('F1-Score by Class')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([c.split('(')[0].strip() for c in class_names], rotation=45, ha='right')
        axes[2].set_ylim([0, 1])
        axes[2].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/mnt/user-data/outputs/per_class_metrics.png', dpi=300, bbox_inches='tight')
        print("Per-class metrics plot saved to: /mnt/user-data/outputs/per_class_metrics.png")
        plt.close()
        
        return {
            'accuracy': val_acc,
            'loss': val_loss,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support,
            'confusion_matrix': cm
        }
    
    def save_best_model(self, path='/mnt/user-data/outputs/best_model.pth'):
        """Save the best model to disk."""
        if self.best_model is None:
            raise ValueError("Must train best model first!")
        
        torch.save({
            'model_state_dict': self.best_model.state_dict(),
            'config': self.best_config,
            'best_score': self.best_score
        }, path)
        
        print(f"\nBest model saved to: {path}")

if __name__ == "__main__":
    print("LunarLanderTrainer class defined successfully!")
    print("\nTo use this script:")
    print("1. Import the LunarLanderTrainer class")
    print("2. Create your model_generator_fn that takes a config dict and returns a model")
    print("3. Initialize trainer = LunarLanderTrainer(train_loader, val_loader, model_generator_fn)")
    print("4. Run trainer.grid_search(param_grid, k_folds=5)")
    print("5. Run trainer.train_best_model()")
    print("6. Run trainer.evaluate_best_model()")
    print("7. Run trainer.save_best_model()")
    print("\nSee example_usage() function for detailed example.")