# FLAB - Federated Learning for Anomaly Detection with Blockchain

A comprehensive research framework implementing novel algorithms for federated learning, anomaly detection, and blockchain consensus.

## Project Overview

FLAB (Federated Learning for Anomaly Detection with Blockchain) is a cutting-edge research framework that combines federated learning, anomaly detection, and blockchain technology to create a robust, secure, and efficient system for detecting anomalies in blockchain networks.

## Architecture

The project is organized into four main components:

### 1. Anomaly Detection (`anomaly_detection/`)
- **CNN Model**: Convolutional Neural Network for blockchain anomaly detection
- **Feature Extraction**: Autoencoder-based dimensionality reduction
- **Real-time Detection**: Hybrid rule-based and ML approach

### 2. Federated Learning (`federated_learning/`)
- **Client Implementation**: Local training with adversarial defense
- **Attack Simulation**: Model poisoning, data poisoning, Byzantine attacks
- **Attack Detection**: Parameter deviation analysis and behavior monitoring

### 3. Central Server (`central_server/`)
- **Server Coordination**: Manages federated learning rounds
- **Model Aggregation**: Weighted FedAvg with trust-based selection
- **Client Management**: Trust scoring and malicious client detection

### 4. Blockchain System (`blockchain_system/`)
- **Tamper-Proof Logging**: Immutable transaction records
- **Consensus Mechanism**: Proof-of-Work with Merkle trees
- **Integrity Verification**: Chain validation and audit trails

## Project Structure

```
FLAB/
├── anomaly_detection/
│   └── cnn_model.py              # CNN model for anomaly detection
├── federated_learning/
│   ├── client.py                 # Federated learning clients
│   └── attacks.py                # Attack simulation and detection
├── central_server/
│   └── server.py                 # Central server coordination
├── blockchain_system/
│   └── blockchain.py             # Blockchain implementation
├── Blockchain Data Trust Benchmark Dataset/  # Real dataset
├── main_demo.py                  # Complete system demonstration
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## Key Features

### Novel Algorithms Implemented

1. **Clustered Federated Aggregation**: Groups clients by data similarity
2. **Weighted Adversarial Robust Aggregation (WARA)**: Dynamic defense against attacks
3. **Hybrid Lightweight IDS**: Combines rule-based and CNN approaches
4. **Proof-of-Trust Consensus**: Reputation-based blockchain consensus
5. **Autoencoder Feature Extraction**: Dimensionality reduction with clustering

### Technical Implementation

- **CNN Model**: Custom architecture for blockchain anomaly detection
- **Federated Learning**: Real client-server architecture with local training
- **Attack Simulation**: Multiple attack types with detection mechanisms
- **Blockchain Logging**: Tamper-proof transaction recording
- **Trust Management**: Dynamic trust scoring and malicious client detection

## Installation and Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd FLAB

# Install dependencies
pip install -r requirements.txt

# Create necessary directories
mkdir -p logs results models
```

## Usage

### Run Complete Demo
```bash
python main_demo.py
```

This will execute:
1. **Data Preparation**: Generate and preprocess blockchain data
2. **Model Training**: Train initial CNN model
3. **Federated Setup**: Initialize clients and central server
4. **Blockchain Integration**: Setup tamper-proof logging
5. **Attack Simulation**: Simulate various attack scenarios
6. **Federated Learning**: Execute multiple learning rounds
7. **Results Analysis**: Comprehensive performance evaluation

### Expected Output
- Terminal output with detailed metrics
- Results saved to `results/` directory
- Logs saved to `logs/` directory
- Models saved to `models/` directory

## Technical Specifications

### CNN Model Architecture
- Input: 17-dimensional blockchain features
- Convolutional layers: 3 layers with batch normalization
- Fully connected layers: 3 layers with dropout
- Output: Binary classification (normal/anomaly)

### Federated Learning
- Clients: 5 federated learning clients
- Aggregation: Weighted FedAvg with trust scoring
- Participation: 80% client participation rate
- Rounds: 5 federated learning rounds

### Blockchain System
- Consensus: Proof-of-Work with difficulty 3
- Transactions: Model updates, anomaly detections, attacks
- Integrity: Merkle tree verification
- Mining: Automatic block creation

### Attack Simulation
- Model Poisoning: Parameter noise injection
- Data Poisoning: Training data corruption
- Byzantine Attacks: Malicious parameter submission
- Detection: Statistical analysis and trust scoring

## Performance Metrics

The system provides comprehensive metrics:

- **Model Performance**: Accuracy, Precision, Recall, F1-Score
- **Federated Learning**: Global accuracy, convergence speed
- **Blockchain**: Block creation time, transaction throughput
- **Security**: Attack detection rate, trust score distribution
- **System**: Round time, aggregation efficiency

## Research Applications

This framework is designed for:
- **Academic Research**: Novel algorithm development and evaluation
- **Industry Applications**: Real-world blockchain security systems
- **Benchmarking**: Standardized evaluation of FL and anomaly detection
- **Education**: Hands-on learning of advanced ML and blockchain concepts

## Dependencies

Key dependencies include:
- PyTorch: Deep learning framework
- NumPy: Numerical computations
- Pandas: Data manipulation
- Scikit-learn: Machine learning utilities
- Matplotlib: Visualization (optional)

## Contributing

We welcome contributions to improve the framework:
1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Add tests and documentation
5. Submit a pull request

## License

This project is licensed under the MIT License.

## Acknowledgments

- **Blockchain Data Trust Benchmark Dataset** by Rashmi Ratnayake, Madhusanka Liyanage, Liam Murphy
- **University College Dublin** for providing the research dataset
- **Open source community** for the foundational libraries

## Contact

For questions, suggestions, or collaborations, please open an issue or contact the development team.

---

**FLAB** - Advancing the frontier of federated learning, anomaly detection, and blockchain consensus through innovative algorithms and real-world implementations.