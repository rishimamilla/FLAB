"""
Attack Simulation System for Federated Learning
Implements various attack scenarios to test system robustness
"""

import torch
import numpy as np
import logging
from typing import Dict, List, Any, Optional, Tuple
import random
from datetime import datetime

class AttackSimulator:
    """
    Simulates various attacks on federated learning systems
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.attack_history = []
        
    def model_poisoning_attack(self, model_parameters: Dict[str, torch.Tensor], 
                             attack_strength: float = 0.1) -> Dict[str, torch.Tensor]:
        """
        Simulate model poisoning attack by adding noise to model parameters
        """
        poisoned_params = {}
        
        for name, param in model_parameters.items():
            # Add Gaussian noise to parameters
            noise = torch.randn_like(param) * attack_strength
            poisoned_params[name] = param + noise
        
        self.logger.warning(f"Model poisoning attack executed with strength {attack_strength}")
        
        # Log attack
        self.attack_history.append({
            'attack_type': 'model_poisoning',
            'strength': attack_strength,
            'timestamp': datetime.now().isoformat(),
            'target': 'model_parameters'
        })
        
        return poisoned_params
    
    def data_poisoning_attack(self, X: torch.Tensor, y: torch.Tensor, 
                            attack_ratio: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simulate data poisoning attack by corrupting training data
        """
        n_samples = len(X)
        n_poisoned = int(n_samples * attack_ratio)
        
        # Select random samples to poison
        poison_indices = random.sample(range(n_samples), n_poisoned)
        
        X_poisoned = X.clone()
        y_poisoned = y.clone()
        
        for idx in poison_indices:
            # Add noise to features
            noise = torch.randn_like(X[idx]) * 0.1
            X_poisoned[idx] += noise
            
            # Flip labels
            y_poisoned[idx] = 1 - y_poisoned[idx]
        
        self.logger.warning(f"Data poisoning attack executed on {n_poisoned} samples")
        
        # Log attack
        self.attack_history.append({
            'attack_type': 'data_poisoning',
            'ratio': attack_ratio,
            'n_poisoned': n_poisoned,
            'timestamp': datetime.now().isoformat(),
            'target': 'training_data'
        })
        
        return X_poisoned, y_poisoned
    
    def label_flipping_attack(self, y: torch.Tensor, flip_ratio: float = 0.2) -> torch.Tensor:
        """
        Simulate label flipping attack
        """
        n_samples = len(y)
        n_flipped = int(n_samples * flip_ratio)
        
        # Select random samples to flip
        flip_indices = random.sample(range(n_samples), n_flipped)
        
        y_flipped = y.clone()
        for idx in flip_indices:
            y_flipped[idx] = 1 - y_flipped[idx]
        
        self.logger.warning(f"Label flipping attack executed on {n_flipped} samples")
        
        # Log attack
        self.attack_history.append({
            'attack_type': 'label_flipping',
            'ratio': flip_ratio,
            'n_flipped': n_flipped,
            'timestamp': datetime.now().isoformat(),
            'target': 'labels'
        })
        
        return y_flipped
    
    def byzantine_attack(self, model_parameters: Dict[str, torch.Tensor], 
                        attack_type: str = "random") -> Dict[str, torch.Tensor]:
        """
        Simulate Byzantine attack with different strategies
        """
        byzantine_params = {}
        
        if attack_type == "random":
            # Random parameters
            for name, param in model_parameters.items():
                byzantine_params[name] = torch.randn_like(param)
                
        elif attack_type == "zero":
            # Zero parameters
            for name, param in model_parameters.items():
                byzantine_params[name] = torch.zeros_like(param)
                
        elif attack_type == "negative":
            # Negative of original parameters
            for name, param in model_parameters.items():
                byzantine_params[name] = -param
                
        elif attack_type == "scaled":
            # Scaled parameters
            scale_factor = 10.0
            for name, param in model_parameters.items():
                byzantine_params[name] = param * scale_factor
        
        self.logger.warning(f"Byzantine attack executed with type '{attack_type}'")
        
        # Log attack
        self.attack_history.append({
            'attack_type': 'byzantine',
            'byzantine_type': attack_type,
            'timestamp': datetime.now().isoformat(),
            'target': 'model_parameters'
        })
        
        return byzantine_params
    
    def backdoor_attack(self, X: torch.Tensor, y: torch.Tensor, 
                       trigger_pattern: torch.Tensor, target_label: int = 1,
                       attack_ratio: float = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simulate backdoor attack by adding trigger patterns
        """
        n_samples = len(X)
        n_backdoor = int(n_samples * attack_ratio)
        
        # Select random samples for backdoor
        backdoor_indices = random.sample(range(n_samples), n_backdoor)
        
        X_backdoor = X.clone()
        y_backdoor = y.clone()
        
        for idx in backdoor_indices:
            # Add trigger pattern to input
            X_backdoor[idx] += trigger_pattern
            # Change label to target
            y_backdoor[idx] = target_label
        
        self.logger.warning(f"Backdoor attack executed on {n_backdoor} samples")
        
        # Log attack
        self.attack_history.append({
            'attack_type': 'backdoor',
            'ratio': attack_ratio,
            'n_backdoor': n_backdoor,
            'target_label': target_label,
            'timestamp': datetime.now().isoformat(),
            'target': 'training_data'
        })
        
        return X_backdoor, y_backdoor
    
    def membership_inference_attack(self, model, X: torch.Tensor, y: torch.Tensor) -> Dict[str, Any]:
        """
        Simulate membership inference attack
        """
        model.eval()
        
        with torch.no_grad():
            outputs = model(X)
            probabilities = torch.softmax(outputs, dim=1)
            
            # Simple membership inference based on confidence
            max_probs = torch.max(probabilities, dim=1)[0]
            membership_scores = max_probs.numpy()
            
            # Higher confidence suggests membership in training set
            membership_threshold = 0.8
            predicted_members = (membership_scores > membership_threshold).sum()
            
            attack_result = {
                'total_samples': len(X),
                'predicted_members': predicted_members.item(),
                'membership_ratio': predicted_members.item() / len(X),
                'average_confidence': membership_scores.mean(),
                'confidence_std': membership_scores.std()
            }
        
        self.logger.warning(f"Membership inference attack executed")
        
        # Log attack
        self.attack_history.append({
            'attack_type': 'membership_inference',
            'result': attack_result,
            'timestamp': datetime.now().isoformat(),
            'target': 'model_inference'
        })
        
        return attack_result
    
    def model_extraction_attack(self, model, X: torch.Tensor, 
                              extraction_rounds: int = 100) -> Dict[str, Any]:
        """
        Simulate model extraction attack
        """
        model.eval()
        
        # Generate synthetic data for extraction
        synthetic_X = torch.randn_like(X)
        
        extraction_results = []
        
        with torch.no_grad():
            for round_num in range(extraction_rounds):
                # Get model predictions
                outputs = model(synthetic_X)
                predictions = torch.argmax(outputs, dim=1)
                
                # Simple extraction simulation
                extraction_results.append({
                    'round': round_num,
                    'predictions': predictions.numpy().tolist(),
                    'outputs': outputs.numpy().tolist()
                })
                
                # Update synthetic data based on predictions
                synthetic_X += torch.randn_like(synthetic_X) * 0.01
        
        attack_result = {
            'extraction_rounds': extraction_rounds,
            'synthetic_samples': len(synthetic_X),
            'extraction_success': True,  # Simplified
            'results': extraction_results
        }
        
        self.logger.warning(f"Model extraction attack executed for {extraction_rounds} rounds")
        
        # Log attack
        self.attack_history.append({
            'attack_type': 'model_extraction',
            'rounds': extraction_rounds,
            'timestamp': datetime.now().isoformat(),
            'target': 'model_parameters'
        })
        
        return attack_result
    
    def get_attack_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about executed attacks
        """
        if not self.attack_history:
            return {'total_attacks': 0}
        
        attack_types = [attack['attack_type'] for attack in self.attack_history]
        attack_counts = {}
        
        for attack_type in attack_types:
            attack_counts[attack_type] = attack_counts.get(attack_type, 0) + 1
        
        return {
            'total_attacks': len(self.attack_history),
            'attack_types': attack_counts,
            'first_attack': self.attack_history[0]['timestamp'],
            'last_attack': self.attack_history[-1]['timestamp'],
            'attack_history': self.attack_history
        }
    
    def clear_attack_history(self):
        """
        Clear attack history
        """
        self.attack_history = []
        self.logger.info("Attack history cleared")

class AttackDetector:
    """
    Detects various attacks in federated learning systems
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.detection_history = []
    
    def detect_model_poisoning(self, client_parameters: Dict[int, Dict[str, torch.Tensor]], 
                             threshold: float = 0.1) -> List[int]:
        """
        Detect model poisoning attacks by analyzing parameter deviations
        """
        if len(client_parameters) < 2:
            return []
        
        # Calculate average parameters
        param_names = list(next(iter(client_parameters.values())).keys())
        avg_params = {}
        
        for param_name in param_names:
            param_tensors = [params[param_name] for params in client_parameters.values()]
            avg_params[param_name] = torch.stack(param_tensors).mean(dim=0)
        
        # Calculate deviations from average
        suspicious_clients = []
        
        for client_id, params in client_parameters.items():
            total_deviation = 0
            
            for param_name in param_names:
                deviation = torch.norm(params[param_name] - avg_params[param_name])
                total_deviation += deviation.item()
            
            avg_deviation = total_deviation / len(param_names)
            
            if avg_deviation > threshold:
                suspicious_clients.append(client_id)
                self.logger.warning(f"Detected potential model poisoning in client {client_id}")
        
        # Log detection
        self.detection_history.append({
            'detection_type': 'model_poisoning',
            'suspicious_clients': suspicious_clients,
            'threshold': threshold,
            'timestamp': datetime.now().isoformat()
        })
        
        return suspicious_clients
    
    def detect_data_poisoning(self, client_accuracies: Dict[int, float], 
                            threshold: float = 0.3) -> List[int]:
        """
        Detect data poisoning attacks by analyzing client accuracies
        """
        if not client_accuracies:
            return []
        
        avg_accuracy = np.mean(list(client_accuracies.values()))
        suspicious_clients = []
        
        for client_id, accuracy in client_accuracies.items():
            if accuracy < avg_accuracy - threshold:
                suspicious_clients.append(client_id)
                self.logger.warning(f"Detected potential data poisoning in client {client_id}")
        
        # Log detection
        self.detection_history.append({
            'detection_type': 'data_poisoning',
            'suspicious_clients': suspicious_clients,
            'threshold': threshold,
            'timestamp': datetime.now().isoformat()
        })
        
        return suspicious_clients
    
    def detect_byzantine_behavior(self, client_parameters: Dict[int, Dict[str, torch.Tensor]], 
                                threshold: float = 0.5) -> List[int]:
        """
        Detect Byzantine behavior by analyzing parameter distributions
        """
        if len(client_parameters) < 3:
            return []
        
        # Calculate parameter statistics
        param_names = list(next(iter(client_parameters.values())).keys())
        byzantine_clients = []
        
        for param_name in param_names:
            param_tensors = [params[param_name] for params in client_parameters.values()]
            param_stack = torch.stack(param_tensors)
            
            # Calculate mean and std
            param_mean = param_stack.mean(dim=0)
            param_std = param_stack.std(dim=0)
            
            # Detect outliers
            for i, (client_id, params) in enumerate(client_parameters.items()):
                param_tensor = params[param_name]
                z_score = torch.abs((param_tensor - param_mean) / (param_std + 1e-8))
                
                if z_score.mean() > threshold:
                    byzantine_clients.append(client_id)
                    self.logger.warning(f"Detected potential Byzantine behavior in client {client_id}")
        
        # Remove duplicates
        byzantine_clients = list(set(byzantine_clients))
        
        # Log detection
        self.detection_history.append({
            'detection_type': 'byzantine_behavior',
            'suspicious_clients': byzantine_clients,
            'threshold': threshold,
            'timestamp': datetime.now().isoformat()
        })
        
        return byzantine_clients
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about attack detections
        """
        if not self.detection_history:
            return {'total_detections': 0}
        
        detection_types = [detection['detection_type'] for detection in self.detection_history]
        detection_counts = {}
        
        for detection_type in detection_types:
            detection_counts[detection_type] = detection_counts.get(detection_type, 0) + 1
        
        total_suspicious = sum(len(detection['suspicious_clients']) for detection in self.detection_history)
        
        return {
            'total_detections': len(self.detection_history),
            'detection_types': detection_counts,
            'total_suspicious_clients': total_suspicious,
            'first_detection': self.detection_history[0]['timestamp'],
            'last_detection': self.detection_history[-1]['timestamp'],
            'detection_history': self.detection_history
        }
