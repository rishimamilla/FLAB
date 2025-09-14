"""
CNN Model for Anomaly Detection in Blockchain Data
Implements a convolutional neural network for detecting anomalies in blockchain transactions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Any
import logging

class BlockchainAnomalyCNN(nn.Module):
    """
    Simple neural network for blockchain anomaly detection
    """
    
    def __init__(self, input_dim: int = 17, num_classes: int = 2):
        super(BlockchainAnomalyCNN, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        
        # Simple fully connected network
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        )
        
        self.logger = logging.getLogger(__name__)
    
    def forward(self, x):
        """Forward pass through the network"""
        return self.network(x)
    
    def predict_anomaly(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict if input is an anomaly
        Returns: (predictions, probabilities)
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(x)
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
        
        return predictions, probabilities
    
    def get_feature_importance(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get feature importance using gradient-based method
        """
        self.eval()
        x.requires_grad_(True)
        
        outputs = self.forward(x)
        loss = F.cross_entropy(outputs, torch.argmax(outputs, dim=1))
        
        # Compute gradients
        gradients = torch.autograd.grad(loss, x, create_graph=True)[0]
        
        # Return absolute gradients as importance
        return torch.abs(gradients)

class AnomalyDetector:
    """
    Wrapper class for anomaly detection using CNN
    """
    
    def __init__(self, input_dim: int = 17, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model = BlockchainAnomalyCNN(input_dim).to(self.device)
        self.logger = logging.getLogger(__name__)
        
        # Training parameters
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=10, gamma=0.1)
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: np.ndarray, y_val: np.ndarray, 
              epochs: int = 50, batch_size: int = 32) -> Dict[str, Any]:
        """
        Train the CNN model
        """
        self.logger.info(f"Training CNN model for {epochs} epochs")
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train).to(self.device)
        y_train_tensor = torch.LongTensor(y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(X_val).to(self.device)
        y_val_tensor = torch.LongTensor(y_val).to(self.device)
        
        # Create data loaders
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_dataset = torch.utils.data.TensorDataset(X_val_tensor, y_val_tensor)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        best_val_acc = 0
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                self.optimizer.zero_grad()
                
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # Validation phase
            self.model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    outputs = self.model(batch_X)
                    loss = self.criterion(outputs, batch_y)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()
            
            # Calculate metrics
            train_loss_avg = train_loss / len(train_loader)
            train_acc = train_correct / train_total
            val_loss_avg = val_loss / len(val_loader)
            val_acc = val_correct / val_total
            
            # Update history
            history['train_loss'].append(train_loss_avg)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss_avg)
            history['val_acc'].append(val_acc)
            
            # Update scheduler
            self.scheduler.step()
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_cnn_model.pth')
            
            if epoch % 10 == 0:
                self.logger.info(f"Epoch {epoch}: Train Loss={train_loss_avg:.4f}, Train Acc={train_acc:.4f}, "
                               f"Val Loss={val_loss_avg:.4f}, Val Acc={val_acc:.4f}")
        
        # Load best model
        self.model.load_state_dict(torch.load('best_cnn_model.pth'))
        
        return history
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate the model on test data
        """
        self.model.eval()
        
        X_test_tensor = torch.FloatTensor(X_test).to(self.device)
        y_test_tensor = torch.LongTensor(y_test).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_test_tensor)
            _, predicted = torch.max(outputs, 1)
            
            # Calculate metrics
            correct = (predicted == y_test_tensor).sum().item()
            accuracy = correct / len(y_test)
            
            # Calculate precision, recall, F1-score
            from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
            
            y_pred_np = predicted.cpu().numpy()
            y_true_np = y_test_tensor.cpu().numpy()
            
            precision = precision_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
            recall = recall_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
            f1 = f1_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
            
            # Confusion matrix
            cm = confusion_matrix(y_true_np, y_pred_np)
            
            # Calculate anomaly detection specific metrics
            tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
            
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            return {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'specificity': specificity,
                'sensitivity': sensitivity,
                'confusion_matrix': cm.tolist()
            }
    
    def detect_anomalies(self, X: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
        """
        Detect anomalies in the data
        """
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            # Get anomaly probabilities (class 0 is anomaly)
            anomaly_probs = probabilities[:, 0].cpu().numpy()
            is_anomaly = anomaly_probs > threshold
            
            return {
                'predictions': predictions.cpu().numpy(),
                'anomaly_probabilities': anomaly_probs,
                'is_anomaly': is_anomaly,
                'n_anomalies': np.sum(is_anomaly),
                'n_total': len(X)
            }
    
    def get_model_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Get model parameters for federated learning
        """
        return {name: param.clone().detach() for name, param in self.model.named_parameters()}
    
    def set_model_parameters(self, parameters: Dict[str, torch.Tensor]):
        """
        Set model parameters from federated learning
        """
        self.model.load_state_dict(parameters)
    
    def save_model(self, filepath: str):
        """
        Save the model to file
        """
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.model.input_dim,
            'num_classes': self.model.num_classes
        }, filepath)
    
    def load_model(self, filepath: str):
        """
        Load the model from file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
