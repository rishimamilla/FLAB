"""
Federated Learning Client Implementation
Implements actual federated learning clients with local training capabilities
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional
import copy
import hashlib
import json
from datetime import datetime

class FederatedClient:
    """
    Federated learning client with local training capabilities
    """
    
    def __init__(self, client_id: int, model: nn.Module, learning_rate: float = 0.001):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
        self.logger = logging.getLogger(f"Client_{client_id}")
        
        # Local data
        self.local_data = None
        self.local_labels = None
        
        # Training history
        self.training_history = {
            'round': [],
            'loss': [],
            'accuracy': [],
            'model_hash': []
        }
        
        # Model versioning
        self.model_version = 0
        self.last_update_time = None
        
        # Performance metrics
        self.performance_metrics = {
            'total_training_time': 0,
            'total_rounds': 0,
            'best_accuracy': 0,
            'average_loss': 0
        }
    
    def set_local_data(self, X: np.ndarray, y: np.ndarray):
        """
        Set local training data for the client
        """
        self.local_data = torch.FloatTensor(X)
        self.local_labels = torch.LongTensor(y)
        
        self.logger.info(f"Client {self.client_id} received {len(X)} local samples")
    
    def train_local_model(self, epochs: int = 5, batch_size: int = 32) -> Dict[str, Any]:
        """
        Train the local model on client data
        """
        if self.local_data is None or self.local_labels is None:
            raise ValueError("No local data available for training")
        
        self.logger.info(f"Client {self.client_id} starting local training for {epochs} epochs")
        
        # Create data loader
        dataset = torch.utils.data.TensorDataset(self.local_data, self.local_labels)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        start_time = datetime.now()
        
        for epoch in range(epochs):
            epoch_loss = 0
            epoch_correct = 0
            epoch_samples = 0
            
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                
                # Forward pass
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                # Statistics
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                epoch_samples += batch_y.size(0)
                epoch_correct += (predicted == batch_y).sum().item()
            
            total_loss += epoch_loss
            total_correct += epoch_correct
            total_samples += epoch_samples
            
            self.logger.info(f"Client {self.client_id} Epoch {epoch+1}: Loss={epoch_loss/len(dataloader):.4f}, "
                           f"Accuracy={epoch_correct/epoch_samples:.4f}")
        
        # Calculate final metrics
        final_loss = total_loss / (epochs * len(dataloader))
        final_accuracy = total_correct / total_samples
        
        # Update training history
        self.training_history['round'].append(self.model_version)
        self.training_history['loss'].append(final_loss)
        self.training_history['accuracy'].append(final_accuracy)
        self.training_history['model_hash'].append(self._calculate_model_hash())
        
        # Update performance metrics
        training_time = (datetime.now() - start_time).total_seconds()
        self.performance_metrics['total_training_time'] += training_time
        self.performance_metrics['total_rounds'] += 1
        self.performance_metrics['best_accuracy'] = max(self.performance_metrics['best_accuracy'], final_accuracy)
        self.performance_metrics['average_loss'] = (self.performance_metrics['average_loss'] * 
                                                   (self.performance_metrics['total_rounds'] - 1) + 
                                                   final_loss) / self.performance_metrics['total_rounds']
        
        # Update model version
        self.model_version += 1
        self.last_update_time = datetime.now()
        
        return {
            'client_id': self.client_id,
            'final_loss': final_loss,
            'final_accuracy': final_accuracy,
            'training_time': training_time,
            'model_version': self.model_version,
            'model_hash': self._calculate_model_hash(),
            'n_samples': len(self.local_data)
        }
    
    def get_model_parameters(self) -> Dict[str, torch.Tensor]:
        """
        Get current model parameters
        """
        return {name: param.clone().detach() for name, param in self.model.named_parameters()}
    
    def set_model_parameters(self, parameters: Dict[str, torch.Tensor]):
        """
        Set model parameters (from global model)
        """
        self.model.load_state_dict(parameters)
        self.model_version += 1
        self.last_update_time = datetime.now()
        
        self.logger.info(f"Client {self.client_id} updated model parameters")
    
    def evaluate_local_model(self) -> Dict[str, float]:
        """
        Evaluate the local model on local data
        """
        if self.local_data is None or self.local_labels is None:
            return {}
        
        self.model.eval()
        
        with torch.no_grad():
            outputs = self.model(self.local_data)
            _, predicted = torch.max(outputs, 1)
            
            # Calculate metrics
            correct = (predicted == self.local_labels).sum().item()
            accuracy = correct / len(self.local_labels)
            
            # Calculate loss
            loss = self.criterion(outputs, self.local_labels).item()
            
            # Calculate precision, recall, F1-score
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            y_pred_np = predicted.numpy()
            y_true_np = self.local_labels.numpy()
            
            precision = precision_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
            recall = recall_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
            f1 = f1_score(y_true_np, y_pred_np, average='weighted', zero_division=0)
            
            return {
                'accuracy': accuracy,
                'loss': loss,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
    
    def _calculate_model_hash(self) -> str:
        """
        Calculate hash of model parameters for integrity verification
        """
        model_state = self.model.state_dict()
        model_string = json.dumps({k: v.tolist() for k, v in model_state.items()}, sort_keys=True)
        return hashlib.sha256(model_string.encode()).hexdigest()[:16]
    
    def get_client_info(self) -> Dict[str, Any]:
        """
        Get comprehensive client information
        """
        return {
            'client_id': self.client_id,
            'model_version': self.model_version,
            'last_update_time': self.last_update_time.isoformat() if self.last_update_time else None,
            'n_local_samples': len(self.local_data) if self.local_data is not None else 0,
            'performance_metrics': self.performance_metrics,
            'model_hash': self._calculate_model_hash()
        }
    
    def simulate_attack(self, attack_type: str = "model_poisoning", severity: float = 0.1):
        """
        Simulate different types of attacks on the client
        """
        if attack_type == "model_poisoning":
            # Add noise to model parameters
            with torch.no_grad():
                for param in self.model.parameters():
                    noise = torch.randn_like(param) * severity
                    param.add_(noise)
            
            self.logger.warning(f"Client {self.client_id} under model poisoning attack (severity: {severity})")
            
        elif attack_type == "data_poisoning":
            # Add noise to local data
            if self.local_data is not None:
                noise = torch.randn_like(self.local_data) * severity
                self.local_data.add_(noise)
            
            self.logger.warning(f"Client {self.client_id} under data poisoning attack (severity: {severity})")
            
        elif attack_type == "label_flipping":
            # Flip some labels
            if self.local_labels is not None:
                flip_indices = torch.randperm(len(self.local_labels))[:int(len(self.local_labels) * severity)]
                self.local_labels[flip_indices] = 1 - self.local_labels[flip_indices]
            
            self.logger.warning(f"Client {self.client_id} under label flipping attack (severity: {severity})")
        
        # Update model version to reflect attack
        self.model_version += 1
        self.last_update_time = datetime.now()

class ClientManager:
    """
    Manages multiple federated learning clients
    """
    
    def __init__(self, n_clients: int, base_model: nn.Module):
        self.n_clients = n_clients
        self.clients = {}
        self.logger = logging.getLogger(__name__)
        
        # Initialize clients
        for i in range(n_clients):
            self.clients[i] = FederatedClient(i, base_model)
        
        self.logger.info(f"Initialized {n_clients} federated learning clients")
    
    def distribute_data(self, X: np.ndarray, y: np.ndarray, distribution_type: str = "iid"):
        """
        Distribute data among clients
        """
        if distribution_type == "iid":
            # Independent and identically distributed
            samples_per_client = len(X) // self.n_clients
            
            for i in range(self.n_clients):
                start_idx = i * samples_per_client
                end_idx = start_idx + samples_per_client
                
                client_X = X[start_idx:end_idx]
                client_y = y[start_idx:end_idx]
                
                self.clients[i].set_local_data(client_X, client_y)
        
        elif distribution_type == "non_iid":
            # Non-IID distribution (clients have different data distributions)
            from sklearn.model_selection import train_test_split
            
            for i in range(self.n_clients):
                # Create biased data for each client
                if i < self.n_clients // 2:
                    # First half of clients get more class 0
                    class_0_indices = np.where(y == 0)[0]
                    class_1_indices = np.where(y == 1)[0]
                    
                    # Take more samples from class 0
                    n_class_0 = int(len(class_0_indices) * 0.7)
                    n_class_1 = int(len(class_1_indices) * 0.3)
                    
                    selected_indices = np.concatenate([
                        np.random.choice(class_0_indices, n_class_0, replace=False),
                        np.random.choice(class_1_indices, n_class_1, replace=False)
                    ])
                else:
                    # Second half of clients get more class 1
                    class_0_indices = np.where(y == 0)[0]
                    class_1_indices = np.where(y == 1)[0]
                    
                    # Take more samples from class 1
                    n_class_0 = int(len(class_0_indices) * 0.3)
                    n_class_1 = int(len(class_1_indices) * 0.7)
                    
                    selected_indices = np.concatenate([
                        np.random.choice(class_0_indices, n_class_0, replace=False),
                        np.random.choice(class_1_indices, n_class_1, replace=False)
                    ])
                
                client_X = X[selected_indices]
                client_y = y[selected_indices]
                
                self.clients[i].set_local_data(client_X, client_y)
        
        self.logger.info(f"Data distributed among {self.n_clients} clients using {distribution_type} distribution")
    
    def train_clients(self, participating_clients: List[int], epochs: int = 5) -> Dict[int, Dict[str, Any]]:
        """
        Train participating clients
        """
        results = {}
        
        for client_id in participating_clients:
            if client_id in self.clients:
                try:
                    result = self.clients[client_id].train_local_model(epochs)
                    results[client_id] = result
                except Exception as e:
                    self.logger.error(f"Error training client {client_id}: {e}")
                    results[client_id] = {'error': str(e)}
        
        return results
    
    def get_client_parameters(self, client_ids: List[int]) -> Dict[int, Dict[str, torch.Tensor]]:
        """
        Get model parameters from specified clients
        """
        parameters = {}
        
        for client_id in client_ids:
            if client_id in self.clients:
                parameters[client_id] = self.clients[client_id].get_model_parameters()
        
        return parameters
    
    def update_client_models(self, global_parameters: Dict[str, torch.Tensor]):
        """
        Update all client models with global parameters
        """
        for client in self.clients.values():
            client.set_model_parameters(global_parameters)
        
        self.logger.info("Updated all client models with global parameters")
    
    def get_client_statistics(self) -> Dict[str, Any]:
        """
        Get statistics for all clients
        """
        stats = {
            'total_clients': self.n_clients,
            'client_info': {},
            'average_accuracy': 0,
            'average_loss': 0,
            'total_training_time': 0
        }
        
        total_accuracy = 0
        total_loss = 0
        total_training_time = 0
        
        for client_id, client in self.clients.items():
            client_info = client.get_client_info()
            stats['client_info'][client_id] = client_info
            
            total_accuracy += client_info['performance_metrics']['best_accuracy']
            total_loss += client_info['performance_metrics']['average_loss']
            total_training_time += client_info['performance_metrics']['total_training_time']
        
        stats['average_accuracy'] = total_accuracy / self.n_clients
        stats['average_loss'] = total_loss / self.n_clients
        stats['total_training_time'] = total_training_time
        
        return stats
    
    def simulate_attacks(self, attack_config: Dict[int, Dict[str, Any]]):
        """
        Simulate attacks on specific clients
        """
        for client_id, attack_info in attack_config.items():
            if client_id in self.clients:
                attack_type = attack_info.get('type', 'model_poisoning')
                severity = attack_info.get('severity', 0.1)
                
                self.clients[client_id].simulate_attack(attack_type, severity)
                
                self.logger.warning(f"Simulated {attack_type} attack on client {client_id} with severity {severity}")
