import os
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import Estimator as AerEstimator

from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_algorithms.gradients import ParamShiftEstimatorGradient, SPSAEstimatorGradient


## ----------- SEED EVERYTHING -----------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"All random seeds set to: {SEED}")

## ----------- HYPERPARAMETERS -----------
n_qubits = 7
n_latent = 3
n_trash = n_qubits - n_latent
n_layers = 6
epochs = 30
learning_rate = 0.005
batch_size = 128
normal_samples = 10000
val_samples = 2000
test_samples = 5000
scheduler_step_size = 10
lr_decay = 0.7

device = torch.device("cpu")
print(f"Target Device: {device}")

warnings.filterwarnings("ignore", category = DeprecationWarning)
warnings.filterwarnings("ignore", category = RuntimeWarning)
num_cores = os.cpu_count()
print(f"Detected {num_cores} CPU cores. Configuring threads...")
torch.set_num_threads(num_cores)


## ----------- CLASSIFIER -----------
class VQOCC(nn.Module):
    def __init__(self, n_layers, n_latent, n_trash, n_qubits):
        super().__init__()
        self.n_layers = n_layers
        self.n_latent = n_latent
        self.n_trash = n_trash
        self.n_qubits = n_qubits

        self.feature_map = self.create_feature_map(n_qubits)
        self.ansatz = self.create_ansatz_circuit()

        self.qc = QuantumCircuit(n_qubits)
        self.qc.compose(self.feature_map, inplace = True)
        self.qc.compose(self.ansatz, inplace = True)

        observables = [
            SparsePauliOp.from_sparse_list([("Z", [i], 1.0)], num_qubits = n_qubits)
            for i in range(n_trash)
        ]

        estimator = AerEstimator(
            run_options = {
                "shots": None,
                "seed": SEED,
            },
            backend_options = {
                "method": "statevector",
                "device": "CPU",
                "seed_simulator": SEED
            },
            approximation = True
        )

        print("Available Aer backends:", estimator._backend)

        self.gradient = SPSAEstimatorGradient(estimator=estimator, epsilon=0.005)

        self.qnn = EstimatorQNN(
            circuit = self.qc,
            input_params = self.feature_map.parameters,
            weight_params = self.ansatz.parameters,
            observables = observables,
            estimator = estimator,
            gradient = self.gradient
        )

        initial_weights = np.random.randn(self.qnn.num_weights) * 0.1
        self.quantum_layer = TorchConnector(self.qnn, initial_weights = initial_weights)

    def create_ansatz_circuit(self):
        combos = self.n_trash
        params_per_combo = self.n_qubits
        params_per_layer = params_per_combo * combos
        total_params = (self.n_layers * params_per_layer) + self.n_trash

        theta = ParameterVector('theta', total_params)
        ansatz_circuit = QuantumCircuit(self.n_qubits)
        param_idx = 0

        for i in range(self.n_layers):
            layer_circ, param_idx = self.create_layer(theta, param_idx, combos)
            ansatz_circuit.compose(layer_circ, inplace = True)

        ry_final = QuantumCircuit(self.n_qubits)
        for i in range(self.n_trash):
            ry_final.ry(theta[param_idx], i)
            param_idx += 1

        ansatz_circuit.compose(ry_final, inplace = True)
        return ansatz_circuit

    def create_layer(self, theta, start_idx, combos):
        qc = QuantumCircuit(self.n_qubits)
        idx = start_idx

        tt_circuit = QuantumCircuit(self.n_qubits)
        for i in range(self.n_trash):
            for j in range(i + 1, self.n_trash):
                tt_circuit.cz(i, j)

        for rep in range(combos):
            for i in range(self.n_qubits):
                qc.ry(theta[idx], i)
                idx += 1

            qc.compose(tt_circuit, inplace = True)

            for l_idx in range(self.n_trash, self.n_qubits):
                t_idx = (l_idx - self.n_trash + rep) % self.n_trash
                qc.cz(l_idx, t_idx)

        return qc, idx

    def create_feature_map(self, n_qubits):
        qc = QuantumCircuit(n_qubits)
        input_params = ParameterVector('x', n_qubits)

        for i in range(n_qubits):
            qc.h(i)
            qc.ry(input_params[i], i)

        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
        qc.cx(n_qubits - 1, 0)

        for i in range(3):
            qc.ry(input_params[i] * 2.0, i)

        for i in range(3, 7):
            qc.ry(input_params[i] * 4.0, i)

        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
            qc.ry(input_params[i] * input_params[i + 1] * 0.5, i + 1)
            qc.cx(i, i + 1)

        for i in range(3):
            qc.ry(input_params[i] ** 2 * 0.3, i)

        for i in range(3, 7):
            qc.ry(input_params[i] * 2.0, i)

        return qc

    def forward(self, x, training = True):
        expectations = self.quantum_layer.forward(x).squeeze()
        prob_trash_is_one = (1.0 - expectations) / 2.0
        total_loss_per_sample = torch.sum(prob_trash_is_one, dim = 1)

        if training:
            reconstruction_loss = total_loss_per_sample.mean()
            variance_penalty = torch.var(total_loss_per_sample)
            total_loss = reconstruction_loss - 0.7 * variance_penalty
            return total_loss
        else:
            return total_loss_per_sample


class EarlyStopping:
    def __init__(self, patience = 3, min_delta = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"   [EarlyStopping] Counter: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


# ----------- DATASET PREPARATION -----------
print("\nPreparing Data...")
df = pd.read_csv("./card_transdata.csv")

normal_data = df.loc[df['fraud'] == 0.0]
fraud_data = df.loc[df['fraud'] == 1.0]

train_normal, temp_normal = train_test_split(normal_data, test_size = 0.3, random_state = SEED)
val_normal, test_normal = train_test_split(temp_normal, test_size = 0.67,
                                           random_state = SEED)

X_train = train_normal.sample(n = min(normal_samples, len(train_normal)), random_state = SEED).drop(
    columns = ['fraud'])
X_val = val_normal.sample(n = min(val_samples, len(val_normal)), random_state = SEED).drop(
    columns = ['fraud'])
X_test_normal = test_normal.sample(n = min(test_samples, len(test_normal)),
                                   random_state = SEED).drop(columns = ['fraud'])
X_test_fraud = fraud_data.sample(n = min(test_samples, len(fraud_data)), random_state = SEED).drop(
    columns = ['fraud'])

scaler_cont = MinMaxScaler(feature_range = (0, 2 * np.pi))
continuous_cols = ['distance_from_home', 'distance_from_last_transaction',
                   'ratio_to_median_purchase_price']

X_train[continuous_cols] = scaler_cont.fit_transform(X_train[continuous_cols])
X_val[continuous_cols] = scaler_cont.transform(X_val[continuous_cols])
X_test_normal[continuous_cols] = scaler_cont.transform(X_test_normal[continuous_cols])
X_test_fraud[continuous_cols] = scaler_cont.transform(X_test_fraud[continuous_cols])

binary_cols = ['repeat_retailer', 'used_chip', 'used_pin_number', 'online_order']
val_false = 0.0
val_true = np.pi

for col in binary_cols:
    for dataset in [X_train, X_val, X_test_normal, X_test_fraud]:
        dataset[col] = dataset[col].apply(lambda x: val_true if x == 1 else val_false)

print(f"\nDataset Statistics:")
print(f"  Training:          {len(X_train)}")
print(f"  Validation:        {len(X_val)}")
print(f"  Test (normal):     {len(X_test_normal)}")
print(f"  Test (fraud):      {len(X_test_fraud)}")

Xtensor = torch.tensor(X_train.values, dtype = torch.float32).to(device)
t_val = torch.tensor(X_val.values, dtype = torch.float32).to(device)
t_test_normal = torch.tensor(X_test_normal.values, dtype = torch.float32).to(device)
t_test_fraud = torch.tensor(X_test_fraud.values, dtype = torch.float32).to(device)

train_dataset = TensorDataset(Xtensor)
train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)

print(f"\nTraining Configuration:")
print(f"  Batches per epoch: {len(train_loader)}")
print(f"  Total training iterations: {len(train_loader) * epochs}")

# ----------- TRAINING -----------
print("\nInitializing Model")
model = VQOCC(n_layers, n_latent, n_trash, n_qubits).to(device)
optimizer = optim.Adam(model.parameters(), lr = learning_rate)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size = scheduler_step_size, gamma = lr_decay)
early_stopper = EarlyStopping(patience = 4, min_delta = 0.002)

loss_history = []
val_loss_history = []
print(f"Starting Training...")

for epoch in range(epochs):
    model.train()
    total_train_loss = 0

    for batch_idx, (data_batch,) in enumerate(train_loader):
        data_batch = data_batch.to(device)
        optimizer.zero_grad()

        loss = model(data_batch, training = True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm = 1.0)

        optimizer.step()

        total_train_loss += loss.item()
        print(f"Batch {batch_idx}/{len(train_loader)}: {loss.item()}")

    avg_train_loss = total_train_loss / len(train_loader)
    loss_history.append(avg_train_loss)

    model.eval()
    with torch.no_grad():
        val_loss = model(t_val, training = True).item()
        val_loss_history.append(val_loss)

    current_lr = scheduler.get_last_lr()[0]
    print(f"Epoch {epoch + 1}/{epochs} | "
          f"Train Loss: {avg_train_loss:.4f} | "
          f"Val Loss: {val_loss:.4f} | "
          f"LR: {current_lr:.5f}")

    scheduler.step()

    early_stopper(val_loss)
    if early_stopper.early_stop:
        print("\n🛑 Early stopping triggered! Model has converged.")
        break

plt.plot(loss_history, label = 'Train Loss')
plt.plot(val_loss_history, label = 'Validation Loss')
plt.title("Training vs Validation Loss")
plt.legend()
plt.show()

# ----------- RESULTS -----------
print("\nRunning Inference...")
model.eval()


def get_model_losses(model, tensor_data, batch_size = 1024):
    loader = DataLoader(TensorDataset(tensor_data), batch_size = batch_size, shuffle = False)
    all_losses = []
    with torch.no_grad():
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            losses = model(batch_x, training = False)
            all_losses.extend(losses.cpu().numpy())
    return np.array(all_losses)


loss_normal = get_model_losses(model, t_test_normal)
loss_fraud = get_model_losses(model, t_test_fraud)

y_true = np.concatenate([np.zeros(len(loss_normal)), np.ones(len(loss_fraud))])
all_losses = np.concatenate([loss_normal, loss_fraud])

print("Searching for optimal threshold...")
best_threshold = 0
best_f1 = 0
best_acc = 0

search_space = np.linspace(all_losses.min(), all_losses.max(), 100)

for thresh in search_space:
    y_pred_temp = (all_losses > thresh).astype(int)

    f1 = f1_score(y_true, y_pred_temp, zero_division = 0)

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = thresh
        best_acc = accuracy_score(y_true, y_pred_temp)

print(f"\n✅ Best Threshold Found: {best_threshold:.4f}")
print(f"   Peak F1 Score:      {best_f1:.4f}")

y_pred_final = (all_losses > best_threshold).astype(int)
cm = confusion_matrix(y_true, y_pred_final)

print("-" * 30)
print(f"Final Accuracy:  {accuracy_score(y_true, y_pred_final):.4f}")
print(f"Final Precision: {precision_score(y_true, y_pred_final):.4f}")
print(f"Final Recall:    {recall_score(y_true, y_pred_final):.4f}")
print(f"Final F1 Score:  {f1_score(y_true, y_pred_final):.4f}")
print("-" * 30)
print("Confusion Matrix:")
print(f" TN  FP \n FN  TP ")
print(cm)

plt.figure(figsize = (10, 6))
plt.hist(loss_normal, bins = 50, alpha = 0.6, label = 'Normal', color = 'blue', density = True)
plt.hist(loss_fraud, bins = 50, alpha = 0.6, label = 'Fraud', color = 'red', density = True)
plt.axvline(best_threshold, color = 'green', linestyle = '--',
            label = f'Best Threshold ({best_threshold:.3f})')
plt.title("Loss Distribution & Optimal Threshold")
plt.legend()
plt.show()