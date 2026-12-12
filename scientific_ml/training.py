
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from scientific_ml.temperature_model import TemperatureNN
from scientific_ml.preprocessing import prepare_temperature_data


def train_model(epochs=100, learning_rate=0.001, batch_size=128):

    # Reproducibility
    torch.manual_seed(42)

    # Prepare dataset
    data = prepare_temperature_data()

    X_train = data["X_train"]
    X_val = data["X_val"]
    T_train = data["T_train"]
    T_val = data["T_val"]

    train_dataset = TensorDataset(X_train, T_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Initialize neural network
    model = TemperatureNN()

    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []

    print("\nSTARTING TEMPERATURE MODEL TRAINING")

    # Training loop
    for epoch in range(epochs):

        model.train()
        running_train_loss = 0.0

        for inputs, targets in train_loader:

            optimizer.zero_grad()

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * inputs.size(0)

        epoch_train_loss = running_train_loss / len(train_dataset)

        # Validation
        model.eval()

        with torch.no_grad():

            val_predictions = model(X_val)
            val_loss = criterion(val_predictions, T_val)

            epoch_val_loss = val_loss.item()

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        # Save best model
        if epoch_val_loss < best_val_loss:

            best_val_loss = epoch_val_loss

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "input_mean": data["X_mean"],
                "input_std": data["X_std"],
                "target_mean": data["T_mean"],
                "target_std": data["T_std"],
                "best_val_loss": best_val_loss,
                "epoch": epoch + 1
            }

            torch.save(
                checkpoint,
                "scientific_ml/models/best_temperature_model.pth"
            )

        # Display progress
        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"Train Loss: {epoch_train_loss:.6f} "
                f"Validation Loss: {epoch_val_loss:.6f}"
            )

    print("\nTRAINING COMPLETED")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("Best model checkpoint saved successfully.")

    return model, train_losses, val_losses


if __name__ == "__main__":

    model, train_losses, val_losses = train_model()

    print("\nTotal training epochs:", len(train_losses))
    print("Final training loss:", train_losses[-1])
    print("Final validation loss:", val_losses[-1])
