"""
Blockchain System for Tamper-Proof Logging
Implements a blockchain-based logging system for federated learning operations
"""

import hashlib
import json
import time
import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import os
from dataclasses import dataclass, asdict

@dataclass
class Transaction:
    """
    Represents a transaction in the blockchain
    """
    transaction_id: str
    transaction_type: str
    client_id: Optional[int]
    data: Dict[str, Any]
    timestamp: str
    signature: str

@dataclass
class Block:
    """
    Represents a block in the blockchain
    """
    index: int
    timestamp: str
    transactions: List[Transaction]
    previous_hash: str
    nonce: int
    hash: str
    merkle_root: str

class Blockchain:
    """
    Blockchain implementation for tamper-proof logging
    """
    
    def __init__(self, difficulty: int = 4):
        self.difficulty = difficulty
        self.chain = []
        self.pending_transactions = []
        self.logger = logging.getLogger(__name__)
        
        # Statistics
        self.stats = {
            'total_blocks': 0,
            'total_transactions': 0,
            'total_mining_time': 0,
            'average_block_time': 0
        }
        
        # Create genesis block
        self._create_genesis_block()
    
    def _create_genesis_block(self):
        """
        Create the genesis block
        """
        genesis_transaction = Transaction(
            transaction_id="genesis",
            transaction_type="genesis",
            client_id=None,
            data={"message": "Genesis block"},
            timestamp=datetime.now().isoformat(),
            signature="genesis_signature"
        )
        
        genesis_block = Block(
            index=0,
            timestamp=datetime.now().isoformat(),
            transactions=[genesis_transaction],
            previous_hash="0",
            nonce=0,
            hash="",
            merkle_root=""
        )
        
        # Calculate hash and merkle root
        genesis_block.merkle_root = self._calculate_merkle_root([genesis_transaction])
        genesis_block.hash = self._calculate_block_hash(genesis_block)
        
        self.chain.append(genesis_block)
        self.stats['total_blocks'] = 1
        self.stats['total_transactions'] = 1
        
        self.logger.info("Genesis block created")
    
    def _calculate_hash(self, data: str) -> str:
        """
        Calculate SHA-256 hash of data
        """
        return hashlib.sha256(data.encode()).hexdigest()
    
    def _calculate_merkle_root(self, transactions: List[Transaction]) -> str:
        """
        Calculate Merkle root of transactions
        """
        if not transactions:
            return ""
        
        if len(transactions) == 1:
            return self._calculate_hash(transactions[0].transaction_id)
        
        # Convert transaction IDs to hashes
        hashes = [self._calculate_hash(tx.transaction_id) for tx in transactions]
        
        # Build Merkle tree
        while len(hashes) > 1:
            next_level = []
            for i in range(0, len(hashes), 2):
                left = hashes[i]
                right = hashes[i + 1] if i + 1 < len(hashes) else hashes[i]
                combined = left + right
                next_level.append(self._calculate_hash(combined))
            hashes = next_level
        
        return hashes[0]
    
    def _calculate_block_hash(self, block: Block) -> str:
        """
        Calculate hash of a block
        """
        block_data = {
            'index': block.index,
            'timestamp': block.timestamp,
            'transactions': [asdict(tx) for tx in block.transactions],
            'previous_hash': block.previous_hash,
            'nonce': block.nonce,
            'merkle_root': block.merkle_root
        }
        
        block_string = json.dumps(block_data, sort_keys=True)
        return self._calculate_hash(block_string)
    
    def _proof_of_work(self, block: Block) -> int:
        """
        Simple proof of work algorithm
        """
        target = '0' * self.difficulty
        nonce = 0
        
        while True:
            block.nonce = nonce
            block_hash = self._calculate_block_hash(block)
            
            if block_hash.startswith(target):
                return nonce
            
            nonce += 1
    
    def add_transaction(self, transaction_type: str, client_id: Optional[int], 
                       data: Dict[str, Any]) -> str:
        """
        Add a transaction to the pending transactions
        """
        transaction_id = self._generate_transaction_id()
        timestamp = datetime.now().isoformat()
        signature = self._generate_signature(transaction_id, data)
        
        transaction = Transaction(
            transaction_id=transaction_id,
            transaction_type=transaction_type,
            client_id=client_id,
            data=data,
            timestamp=timestamp,
            signature=signature
        )
        
        self.pending_transactions.append(transaction)
        self.logger.info(f"Added transaction {transaction_id} of type {transaction_type}")
        
        return transaction_id
    
    def _generate_transaction_id(self) -> str:
        """
        Generate unique transaction ID
        """
        timestamp = str(time.time())
        random_data = str(len(self.pending_transactions))
        return self._calculate_hash(timestamp + random_data)[:16]
    
    def _generate_signature(self, transaction_id: str, data: Dict[str, Any]) -> str:
        """
        Generate signature for transaction (simplified)
        """
        signature_data = transaction_id + json.dumps(data, sort_keys=True)
        return self._calculate_hash(signature_data)[:16]
    
    def mine_block(self) -> Block:
        """
        Mine a new block with pending transactions
        """
        if not self.pending_transactions:
            raise ValueError("No pending transactions to mine")
        
        start_time = time.time()
        
        # Create new block
        new_block = Block(
            index=len(self.chain),
            timestamp=datetime.now().isoformat(),
            transactions=self.pending_transactions.copy(),
            previous_hash=self.chain[-1].hash,
            nonce=0,
            hash="",
            merkle_root=""
        )
        
        # Calculate Merkle root
        new_block.merkle_root = self._calculate_merkle_root(new_block.transactions)
        
        # Perform proof of work
        new_block.nonce = self._proof_of_work(new_block)
        new_block.hash = self._calculate_block_hash(new_block)
        
        # Add block to chain
        self.chain.append(new_block)
        
        # Update statistics
        mining_time = time.time() - start_time
        self.stats['total_blocks'] += 1
        self.stats['total_transactions'] += len(self.pending_transactions)
        self.stats['total_mining_time'] += mining_time
        self.stats['average_block_time'] = self.stats['total_mining_time'] / self.stats['total_blocks']
        
        # Clear pending transactions
        self.pending_transactions = []
        
        self.logger.info(f"Mined block {new_block.index} with {len(new_block.transactions)} transactions in {mining_time:.2f}s")
        
        return new_block
    
    def verify_chain(self) -> bool:
        """
        Verify the integrity of the blockchain
        """
        for i in range(1, len(self.chain)):
            current_block = self.chain[i]
            previous_block = self.chain[i-1]
            
            # Verify previous hash
            if current_block.previous_hash != previous_block.hash:
                self.logger.error(f"Block {i} has invalid previous hash")
                return False
            
            # Verify current block hash
            calculated_hash = self._calculate_block_hash(current_block)
            if current_block.hash != calculated_hash:
                self.logger.error(f"Block {i} has invalid hash")
                return False
            
            # Verify Merkle root
            calculated_merkle = self._calculate_merkle_root(current_block.transactions)
            if current_block.merkle_root != calculated_merkle:
                self.logger.error(f"Block {i} has invalid Merkle root")
                return False
        
        self.logger.info("Blockchain verification successful")
        return True
    
    def get_transaction_history(self, client_id: Optional[int] = None, 
                              transaction_type: Optional[str] = None) -> List[Transaction]:
        """
        Get transaction history with optional filters
        """
        transactions = []
        
        for block in self.chain:
            for transaction in block.transactions:
                if client_id is not None and transaction.client_id != client_id:
                    continue
                if transaction_type is not None and transaction.transaction_type != transaction_type:
                    continue
                
                transactions.append(transaction)
        
        return transactions
    
    def get_blockchain_info(self) -> Dict[str, Any]:
        """
        Get blockchain information and statistics
        """
        return {
            'chain_length': len(self.chain),
            'pending_transactions': len(self.pending_transactions),
            'last_block_hash': self.chain[-1].hash if self.chain else None,
            'last_block_timestamp': self.chain[-1].timestamp if self.chain else None,
            'statistics': self.stats,
            'difficulty': self.difficulty,
            'is_valid': self.verify_chain()
        }
    
    def export_blockchain(self, filepath: str) -> bool:
        """
        Export blockchain to file
        """
        try:
            blockchain_data = {
                'chain': [asdict(block) for block in self.chain],
                'pending_transactions': [asdict(tx) for tx in self.pending_transactions],
                'statistics': self.stats,
                'difficulty': self.difficulty
            }
            
            with open(filepath, 'w') as f:
                json.dump(blockchain_data, f, indent=2)
            
            self.logger.info(f"Blockchain exported to {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to export blockchain: {e}")
            return False
    
    def import_blockchain(self, filepath: str) -> bool:
        """
        Import blockchain from file
        """
        try:
            with open(filepath, 'r') as f:
                blockchain_data = json.load(f)
            
            # Reconstruct chain
            self.chain = []
            for block_data in blockchain_data['chain']:
                transactions = [Transaction(**tx_data) for tx_data in block_data['transactions']]
                block = Block(
                    index=block_data['index'],
                    timestamp=block_data['timestamp'],
                    transactions=transactions,
                    previous_hash=block_data['previous_hash'],
                    nonce=block_data['nonce'],
                    hash=block_data['hash'],
                    merkle_root=block_data['merkle_root']
                )
                self.chain.append(block)
            
            # Reconstruct pending transactions
            self.pending_transactions = [Transaction(**tx_data) for tx_data in blockchain_data['pending_transactions']]
            
            # Restore statistics
            self.stats = blockchain_data['statistics']
            self.difficulty = blockchain_data['difficulty']
            
            self.logger.info(f"Blockchain imported from {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to import blockchain: {e}")
            return False

class BlockchainLogger:
    """
    High-level blockchain logger for federated learning operations
    """
    
    def __init__(self, blockchain: Blockchain):
        self.blockchain = blockchain
        self.logger = logging.getLogger(__name__)
    
    def log_model_update(self, client_id: int, model_hash: str, accuracy: float, 
                        round_number: int) -> str:
        """
        Log a model update transaction
        """
        data = {
            'model_hash': model_hash,
            'accuracy': accuracy,
            'round_number': round_number,
            'timestamp': datetime.now().isoformat()
        }
        
        return self.blockchain.add_transaction('model_update', client_id, data)
    
    def log_anomaly_detection(self, client_id: int, anomaly_score: float, 
                            is_anomaly: bool, detection_method: str) -> str:
        """
        Log an anomaly detection transaction
        """
        data = {
            'anomaly_score': anomaly_score,
            'is_anomaly': is_anomaly,
            'detection_method': detection_method,
            'timestamp': datetime.now().isoformat()
        }
        
        return self.blockchain.add_transaction('anomaly_detection', client_id, data)
    
    def log_adversarial_attack(self, attack_type: str, target_client: int, 
                             severity: float, mitigation: str) -> str:
        """
        Log an adversarial attack transaction
        """
        data = {
            'attack_type': attack_type,
            'target_client': target_client,
            'severity': severity,
            'mitigation': mitigation,
            'timestamp': datetime.now().isoformat()
        }
        
        return self.blockchain.add_transaction('adversarial_attack', None, data)
    
    def log_consensus_event(self, event_type: str, participants: List[int], 
                          result: Dict[str, Any]) -> str:
        """
        Log a consensus event transaction
        """
        data = {
            'event_type': event_type,
            'participants': participants,
            'result': result,
            'timestamp': datetime.now().isoformat()
        }
        
        return self.blockchain.add_transaction('consensus_event', None, data)
    
    def log_federated_round(self, round_number: int, participating_clients: List[int], 
                          global_accuracy: float) -> str:
        """
        Log a federated learning round
        """
        data = {
            'round_number': round_number,
            'participating_clients': participating_clients,
            'global_accuracy': global_accuracy,
            'timestamp': datetime.now().isoformat()
        }
        
        return self.blockchain.add_transaction('federated_round', None, data)
    
    def mine_pending_transactions(self) -> Block:
        """
        Mine all pending transactions
        """
        return self.blockchain.mine_block()
    
    def get_audit_trail(self, client_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get audit trail for a specific client or all clients
        """
        transactions = self.blockchain.get_transaction_history(client_id)
        
        audit_trail = []
        for tx in transactions:
            audit_entry = {
                'transaction_id': tx.transaction_id,
                'type': tx.transaction_type,
                'client_id': tx.client_id,
                'timestamp': tx.timestamp,
                'data': tx.data,
                'signature': tx.signature
            }
            audit_trail.append(audit_entry)
        
        return audit_trail
    
    def verify_integrity(self) -> bool:
        """
        Verify the integrity of the blockchain
        """
        return self.blockchain.verify_chain()
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get blockchain statistics
        """
        return self.blockchain.get_blockchain_info()
