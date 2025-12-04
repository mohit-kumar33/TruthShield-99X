import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os
import argparse

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ai_engine.models import *
from training.data_loader import get_data_loaders

def train_model(model_name, data_dir, epochs=10, batch_size=32, lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {model_name} on {device}...")
    
    # Initialize Model
    if model_name == 'xception':
        model = XceptionNetPlusPlus()
    elif model_name == 'efficient':
        model = EfficientNetB7SR()
    # ... add other models here ...
    else:
        print(f"Model {model_name} not found/implemented in train script yet.")
        return

    model = model.to(device)
    
    # Data Loaders
    transform = model.get_preprocessing_transform()
    train_loader, val_loader = get_data_loaders(data_dir, batch_size, transform)
    
    # Loss & Optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training Loop
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device).unsqueeze(1)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs['prob'], labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")
        
        # Validation
        validate(model, val_loader, device)

    # Save Weights
    save_path = os.path.join("ai_engine", "weights", f"{model_name}.pth")
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

def validate(model, val_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device).unsqueeze(1)
            outputs = model(inputs)
            predicted = (outputs['prob'] > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    print(f"Validation Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Model name to train")
    parser.add_argument("--data", type=str, required=True, help="Path to dataset")
    args = parser.parse_args()
    
    train_model(args.model, args.data)
