"""
Data Loader for Blockchain Trust Benchmark Dataset
Loads and preprocesses the real blockchain trust dataset
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Tuple, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

class BlockchainDataLoader:
    """
    Loads and preprocesses the Blockchain Data Trust Benchmark Dataset
    """
    
    def __init__(self, dataset_path: str = "Blockchain Data Trust Benchmark Dataset"):
        self.dataset_path = dataset_path
        self.logger = logging.getLogger(__name__)
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Dataset information
        self.dataset_info = {
            'blockchain_trust': {
                'balanced': 'blockchain_trust_balanced.csv',
                'imbalanced': 'blockchain_trust_imbalanced.csv'
            },
            'data_source_trust': {
                'balanced': 'data_source_trust_balanced.csv',
                'imbalanced': 'data_source_trust_imbalanced.csv'
            },
            'external_entity_trust': {
                'balanced': 'external_entity_trust_balanced.csv',
                'imbalanced': 'external_entity_trust_imbalanced.csv'
            }
        }
    
    def load_dataset(self, dataset_type: str = 'blockchain_trust', 
                    balance_type: str = 'balanced', sample_size: int = 5000) -> pd.DataFrame:
        """
        Load a specific dataset with optional sampling for faster processing
        """
        try:
            if dataset_type not in self.dataset_info:
                raise ValueError(f"Unknown dataset type: {dataset_type}")
            
            if balance_type not in self.dataset_info[dataset_type]:
                raise ValueError(f"Unknown balance type: {balance_type}")
            
            filename = self.dataset_info[dataset_type][balance_type]
            filepath = os.path.join(self.dataset_path, filename)
            
            self.logger.info(f"Loading {dataset_type} {balance_type} dataset...")
            df = pd.read_csv(filepath)
            
            # Sample the data for faster processing
            if len(df) > sample_size:
                self.logger.info(f"Sampling {sample_size} samples from {len(df)} total samples for faster processing")
                df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
            
            self.logger.info(f"Loaded {len(df)} samples with {len(df.columns)} features")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading dataset: {e}")
            # Fallback to synthetic data
            self.logger.info("Falling back to synthetic data generation")
            return self._generate_synthetic_data()
    
    def _generate_synthetic_data(self) -> pd.DataFrame:
        """
        Generate synthetic blockchain data as fallback
        """
        np.random.seed(42)
        n_samples = 1000
        
        # Generate synthetic features
        data = {
            'transaction_amount': np.random.exponential(100, n_samples),
            'transaction_frequency': np.random.poisson(5, n_samples),
            'account_age': np.random.uniform(0, 365, n_samples),
            'verification_score': np.random.uniform(0, 1, n_samples),
            'network_activity': np.random.poisson(10, n_samples),
            'smart_contract_interactions': np.random.poisson(3, n_samples),
            'cross_chain_transactions': np.random.poisson(2, n_samples),
            'gas_usage': np.random.exponential(21000, n_samples),
            'block_confirmation_time': np.random.exponential(15, n_samples),
            'peer_connections': np.random.poisson(8, n_samples),
            'data_integrity_score': np.random.uniform(0, 1, n_samples),
            'consensus_participation': np.random.uniform(0, 1, n_samples),
            'mining_activity': np.random.poisson(5, n_samples),
            'wallet_balance': np.random.exponential(1000, n_samples),
            'transaction_history_length': np.random.poisson(50, n_samples),
            'reputation_score': np.random.uniform(0, 1, n_samples),
            'security_incidents': np.random.poisson(1, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Generate trust labels (0 = untrustworthy, 1 = trustworthy)
        # Create patterns for trustworthiness
        trust_score = (
            df['verification_score'] * 0.3 +
            df['data_integrity_score'] * 0.3 +
            df['reputation_score'] * 0.2 +
            (1 - df['security_incidents'] / 10) * 0.2
        )
        
        df['Trust_Label'] = (trust_score > 0.5).astype(int)
        
        # Add attack types
        attack_types = ['Normal', 'Sybil', 'Eclipse', 'Double_Spending', '51_Attack']
        df['Attack_Type'] = np.random.choice(attack_types, n_samples, p=[0.8, 0.05, 0.05, 0.05, 0.05])
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess the dataset for machine learning
        """
        self.logger.info("Preprocessing data...")
        
        # Select features (exclude target columns)
        feature_columns = [col for col in df.columns if col not in ['Trust_Label', 'Attack_Type']]
        X = df[feature_columns].values
        
        # Get target
        y = df['Trust_Label'].values
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        self.logger.info(f"Preprocessed data: {X_scaled.shape[0]} samples, {X_scaled.shape[1]} features")
        return X_scaled, y
    
    def get_dataset_info(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get information about the dataset
        """
        info = {
            'total_samples': len(df),
            'total_features': len(df.columns),
            'trust_distribution': df['Trust_Label'].value_counts().to_dict(),
            'attack_types': df['Attack_Type'].value_counts().to_dict(),
            'feature_names': [col for col in df.columns if col not in ['Trust_Label', 'Attack_Type']]
        }
        
        return info
    
    def split_for_federated_learning(self, X: np.ndarray, y: np.ndarray, 
                                   n_clients: int = 5, 
                                   non_iid_ratio: float = 0.7) -> Dict[int, Dict]:
        """
        Split data for federated learning (IID and non-IID)
        """
        self.logger.info(f"Splitting data for {n_clients} clients with {non_iid_ratio} non-IID ratio")
        
        # Split into train and test
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        client_data = {}
        
        if non_iid_ratio > 0:
            # Non-IID distribution
            n_non_iid_clients = int(n_clients * non_iid_ratio)
            
            for i in range(n_clients):
                if i < n_non_iid_clients:
                    # Non-IID clients - biased towards one class
                    if i % 2 == 0:
                        # More class 0 (untrustworthy)
                        class_0_indices = np.where(y_train == 0)[0]
                        class_1_indices = np.where(y_train == 1)[0]
                        
                        n_class_0 = int(len(class_0_indices) * 0.7)
                        n_class_1 = int(len(class_1_indices) * 0.3)
                        
                        selected_indices = np.concatenate([
                            np.random.choice(class_0_indices, n_class_0, replace=False),
                            np.random.choice(class_1_indices, n_class_1, replace=False)
                        ])
                    else:
                        # More class 1 (trustworthy)
                        class_0_indices = np.where(y_train == 0)[0]
                        class_1_indices = np.where(y_train == 1)[0]
                        
                        n_class_0 = int(len(class_0_indices) * 0.3)
                        n_class_1 = int(len(class_1_indices) * 0.7)
                        
                        selected_indices = np.concatenate([
                            np.random.choice(class_0_indices, n_class_0, replace=False),
                            np.random.choice(class_1_indices, n_class_1, replace=False)
                        ])
                else:
                    # IID clients
                    samples_per_client = len(X_train) // (n_clients - n_non_iid_clients)
                    start_idx = (i - n_non_iid_clients) * samples_per_client
                    end_idx = start_idx + samples_per_client
                    selected_indices = np.arange(start_idx, end_idx)
                
                client_data[i] = {
                    'X': X_train[selected_indices],
                    'y': y_train[selected_indices],
                    'n_samples': len(selected_indices)
                }
        else:
            # IID distribution
            samples_per_client = len(X_train) // n_clients
            
            for i in range(n_clients):
                start_idx = i * samples_per_client
                end_idx = start_idx + samples_per_client
                
                client_data[i] = {
                    'X': X_train[start_idx:end_idx],
                    'y': y_train[start_idx:end_idx],
                    'n_samples': samples_per_client
                }
        
        # Store test data
        client_data['test'] = {
            'X': X_test,
            'y': y_test,
            'n_samples': len(X_test)
        }
        
        return client_data
