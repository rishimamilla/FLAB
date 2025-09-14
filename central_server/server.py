"""
Central Server for Federated Learning
Implements the central server that coordinates federated learning rounds
"""

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import Dict, List, Tuple, Any, Optional
import copy
import time
from datetime import datetime
import json

class CentralServer:
    """
    Central server for federated learning coordination
    """
    
    def __init__(self, global_model: nn.Module, aggregation_method: str = "fedavg"):
        self.global_model = global_model
        self.aggregation_method = aggregation_method
        self.logger = logging.getLogger(__name__)
        
        # Server state
        self.current_round = 0
        self.global_model_version = 0
        self.server_start_time = datetime.now()
        
        # Training history
        self.training_history = {
            'round': [],
            'global_accuracy': [],
            'global_loss': [],
            'participating_clients': [],
            'aggregation_time': [],
            'round_time': []
        }
        
        # Client management
        self.registered_clients = {}
        self.client_contributions = {}
        
        # Aggregation parameters
        self.aggregation_weights = {}
        self.trust_scores = {}
        
        # Performance metrics
        self.server_metrics = {
            'total_rounds': 0,
            'total_clients_served': 0,
            'average_round_time': 0,
            'best_global_accuracy': 0,
            'total_aggregation_time': 0
        }
    
    def register_client(self, client_id: int, client_info: Dict[str, Any]):
        """
        Register a new client with the server
        """
        self.registered_clients[client_id] = {
            'client_id': client_id,
            'registration_time': datetime.now(),
            'last_seen': datetime.now(),
            'total_contributions': 0,
            'trust_score': 1.0,  # Initial trust score
            'client_info': client_info
        }
        
        self.trust_scores[client_id] = 1.0
        self.logger.info(f"Registered client {client_id}")
    
    def select_participating_clients(self, total_clients: int, participation_rate: float = 0.8) -> List[int]:
        """
        Select clients to participate in the current round
        """
        n_participants = int(total_clients * participation_rate)
        
        # Select clients based on trust scores (higher trust = higher probability)
        client_ids = list(self.registered_clients.keys())
        
        if len(client_ids) <= n_participants:
            return client_ids
        
        # Weight selection by trust scores
        trust_weights = [self.trust_scores.get(cid, 0.5) for cid in client_ids]
        trust_weights = np.array(trust_weights)
        trust_weights = trust_weights / np.sum(trust_weights)  # Normalize
        
        # Select participants
        selected_indices = np.random.choice(
            len(client_ids), 
            size=n_participants, 
            replace=False, 
            p=trust_weights
        )
        
        participating_clients = [client_ids[i] for i in selected_indices]
        
        self.logger.info(f"Selected {len(participating_clients)} clients for round {self.current_round}")
        return participating_clients
    
    def aggregate_models(self, client_parameters: Dict[int, Dict[str, torch.Tensor]], 
                        client_weights: Optional[Dict[int, float]] = None) -> Dict[str, torch.Tensor]:
        """
        Aggregate client model parameters using specified method
        """
        start_time = time.time()
        
        if self.aggregation_method == "fedavg":
            aggregated_params = self._federated_averaging(client_parameters, client_weights)
        elif self.aggregation_method == "weighted_fedavg":
            aggregated_params = self._weighted_federated_averaging(client_parameters, client_weights)
        elif self.aggregation_method == "clustered":
            aggregated_params = self._clustered_aggregation(client_parameters, client_weights)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
        
        aggregation_time = time.time() - start_time
        self.server_metrics['total_aggregation_time'] += aggregation_time
        
        self.logger.info(f"Aggregation completed in {aggregation_time:.2f} seconds")
        return aggregated_params
    
    def _federated_averaging(self, client_parameters: Dict[int, Dict[str, torch.Tensor]], 
                           client_weights: Optional[Dict[int, float]] = None) -> Dict[str, torch.Tensor]:
        """
        Standard federated averaging
        """
        if not client_parameters:
            return {}
        
        # Get parameter names from first client
        param_names = list(next(iter(client_parameters.values())).keys())
        aggregated_params = {}
        
        for param_name in param_names:
            # Collect parameters from all clients
            param_tensors = []
            weights = []
            
            for client_id, params in client_parameters.items():
                if param_name in params:
                    param_tensors.append(params[param_name])
                    
                    # Use provided weights or equal weights
                    if client_weights and client_id in client_weights:
                        weights.append(client_weights[client_id])
                    else:
                        weights.append(1.0)
            
            if param_tensors:
                # Normalize weights
                weights = torch.tensor(weights)
                weights = weights / weights.sum()
                
                # Weighted average
                aggregated_param = torch.zeros_like(param_tensors[0])
                for param_tensor, weight in zip(param_tensors, weights):
                    aggregated_param += weight * param_tensor
                
                aggregated_params[param_name] = aggregated_param
        
        return aggregated_params
    
    def _weighted_federated_averaging(self, client_parameters: Dict[int, Dict[str, torch.Tensor]], 
                                    client_weights: Optional[Dict[int, float]] = None) -> Dict[str, torch.Tensor]:
        """
        Weighted federated averaging based on trust scores and data quality
        """
        if not client_parameters:
            return {}
        
        # Calculate weights based on trust scores and data quality
        weights = {}
        for client_id in client_parameters.keys():
            trust_score = self.trust_scores.get(client_id, 0.5)
            
            # Combine trust score with provided weights
            if client_weights and client_id in client_weights:
                data_weight = client_weights[client_id]
            else:
                data_weight = 1.0
            
            # Final weight is combination of trust and data quality
            weights[client_id] = trust_score * data_weight
        
        return self._federated_averaging(client_parameters, weights)
    
    def _clustered_aggregation(self, client_parameters: Dict[int, Dict[str, torch.Tensor]], 
                             client_weights: Optional[Dict[int, float]] = None) -> Dict[str, torch.Tensor]:
        """
        Clustered aggregation (simplified version)
        """
        # For now, use weighted federated averaging
        # In a full implementation, this would cluster clients by similarity
        return self._weighted_federated_averaging(client_parameters, client_weights)
    
    def update_global_model(self, aggregated_params: Dict[str, torch.Tensor]):
        """
        Update the global model with aggregated parameters
        """
        self.global_model.load_state_dict(aggregated_params)
        self.global_model_version += 1
        
        self.logger.info(f"Updated global model to version {self.global_model_version}")
    
    def evaluate_global_model(self, test_data: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
        """
        Evaluate the global model on test data
        """
        X_test, y_test = test_data
        
        self.global_model.eval()
        
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test)
            y_test_tensor = torch.LongTensor(y_test)
            
            outputs = self.global_model(X_test_tensor)
            _, predicted = torch.max(outputs, 1)
            
            # Calculate metrics
            correct = (predicted == y_test_tensor).sum().item()
            accuracy = correct / len(y_test)
            
            # Calculate loss
            criterion = nn.CrossEntropyLoss()
            loss = criterion(outputs, y_test_tensor).item()
            
            # Calculate precision, recall, F1-score
            from sklearn.metrics import precision_score, recall_score, f1_score
            
            y_pred_np = predicted.numpy()
            y_true_np = y_test_tensor.numpy()
            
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
    
    def run_federated_round(self, client_manager, test_data: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict[str, Any]:
        """
        Run one round of federated learning
        """
        round_start_time = time.time()
        
        self.logger.info(f"Starting federated learning round {self.current_round}")
        
        # Select participating clients
        participating_clients = self.select_participating_clients(len(client_manager.clients))
        
        # Train participating clients
        training_results = client_manager.train_clients(participating_clients, epochs=3)
        
        # Get client parameters
        client_parameters = client_manager.get_client_parameters(participating_clients)
        
        # Calculate client weights (based on data size and trust scores)
        client_weights = {}
        for client_id in participating_clients:
            if client_id in training_results and 'n_samples' in training_results[client_id]:
                data_weight = training_results[client_id]['n_samples']
                trust_weight = self.trust_scores.get(client_id, 0.5)
                client_weights[client_id] = data_weight * trust_weight
        
        # Aggregate models
        aggregated_params = self.aggregate_models(client_parameters, client_weights)
        
        # Update global model
        self.update_global_model(aggregated_params)
        
        # Update client models
        client_manager.update_client_models(aggregated_params)
        
        # Evaluate global model
        global_metrics = {}
        if test_data is not None:
            global_metrics = self.evaluate_global_model(test_data)
        
        # Update training history
        round_time = time.time() - round_start_time
        
        self.training_history['round'].append(self.current_round)
        self.training_history['global_accuracy'].append(global_metrics.get('accuracy', 0))
        self.training_history['global_loss'].append(global_metrics.get('loss', 0))
        self.training_history['participating_clients'].append(participating_clients)
        self.training_history['aggregation_time'].append(self.server_metrics['total_aggregation_time'])
        self.training_history['round_time'].append(round_time)
        
        # Update server metrics
        self.server_metrics['total_rounds'] += 1
        self.server_metrics['total_clients_served'] += len(participating_clients)
        self.server_metrics['average_round_time'] = (
            self.server_metrics['average_round_time'] * (self.server_metrics['total_rounds'] - 1) + 
            round_time
        ) / self.server_metrics['total_rounds']
        
        if global_metrics.get('accuracy', 0) > self.server_metrics['best_global_accuracy']:
            self.server_metrics['best_global_accuracy'] = global_metrics['accuracy']
        
        # Update client trust scores based on performance
        self._update_trust_scores(training_results)
        
        # Update client contributions
        for client_id in participating_clients:
            if client_id in self.registered_clients:
                self.registered_clients[client_id]['total_contributions'] += 1
                self.registered_clients[client_id]['last_seen'] = datetime.now()
        
        self.current_round += 1
        
        return {
            'round': self.current_round - 1,
            'participating_clients': participating_clients,
            'training_results': training_results,
            'global_metrics': global_metrics,
            'round_time': round_time,
            'aggregation_time': self.server_metrics['total_aggregation_time']
        }
    
    def _update_trust_scores(self, training_results: Dict[int, Dict[str, Any]]):
        """
        Update client trust scores based on training performance
        """
        for client_id, result in training_results.items():
            if 'error' in result:
                # Decrease trust for clients with errors
                self.trust_scores[client_id] = max(0.1, self.trust_scores.get(client_id, 0.5) - 0.1)
            else:
                # Update trust based on accuracy
                accuracy = result.get('final_accuracy', 0.5)
                current_trust = self.trust_scores.get(client_id, 0.5)
                
                # Increase trust for good performance, decrease for poor performance
                if accuracy > 0.8:
                    new_trust = min(1.0, current_trust + 0.05)
                elif accuracy < 0.5:
                    new_trust = max(0.1, current_trust - 0.05)
                else:
                    new_trust = current_trust
                
                self.trust_scores[client_id] = new_trust
    
    def get_server_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive server statistics
        """
        return {
            'server_info': {
                'current_round': self.current_round,
                'global_model_version': self.global_model_version,
                'uptime': (datetime.now() - self.server_start_time).total_seconds(),
                'aggregation_method': self.aggregation_method
            },
            'server_metrics': self.server_metrics,
            'training_history': self.training_history,
            'registered_clients': len(self.registered_clients),
            'trust_scores': self.trust_scores,
            'client_contributions': {cid: info['total_contributions'] 
                                   for cid, info in self.registered_clients.items()}
        }
    
    def save_global_model(self, filepath: str):
        """
        Save the global model to file
        """
        torch.save({
            'model_state_dict': self.global_model.state_dict(),
            'model_version': self.global_model_version,
            'server_statistics': self.get_server_statistics()
        }, filepath)
        
        self.logger.info(f"Saved global model to {filepath}")
    
    def load_global_model(self, filepath: str):
        """
        Load the global model from file
        """
        checkpoint = torch.load(filepath)
        self.global_model.load_state_dict(checkpoint['model_state_dict'])
        self.global_model_version = checkpoint.get('model_version', 0)
        
        self.logger.info(f"Loaded global model from {filepath}")
    
    def detect_malicious_clients(self, threshold: float = 0.3) -> List[int]:
        """
        Detect potentially malicious clients based on trust scores
        """
        malicious_clients = []
        
        for client_id, trust_score in self.trust_scores.items():
            if trust_score < threshold:
                malicious_clients.append(client_id)
        
        if malicious_clients:
            self.logger.warning(f"Detected potentially malicious clients: {malicious_clients}")
        
        return malicious_clients
