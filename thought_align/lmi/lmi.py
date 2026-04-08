import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import warnings
from pathlib import Path

from . import models
from . import ksg

class EarlyStopper:
    """
    Early stopping that returns best weights
    trying to replicate the Keras callback
    """
    def __init__(self, patience=1):
        self.patience = patience
        self.counter = 0
        self.min_validation_loss = float('inf')
        self.best_state = None

    def early_stop(self, validation_loss, model):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
            self.best_state = model.state_dict()
        else:
            self.counter += 1
            if self.counter >= self.patience:
                return self.best_state
        return False


def train(model, X_train, Y_train, X_test, Y_test,
          batch_size=512, lr=0.0001, epochs=300, patience=30, 
          quiet=False):
    """
    training loop for LMI models

    :param model: LMI model

    :param X_train: train samples, shape (N_samples, N_features)
    :param Y_train: train samples, shape (N_samples, N_features)
    :param X_test: test samples, shape (N_samples, N_features)
    :param Y_test: test samples, shape (N_samples, N_features)

    :param batch_size: samples per batch, defaults to 512
    :param lr: learning rate for Adam optimizer, defaults to 1e-4
    :param epochs: max number of epochs, defaults to 300
    :param patience: epochs without val. loss decline before early stopping, 
                     defaults to 300
    :param quiet: suppress training progress display, defaults to False
    """
    
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-07)
    
    train_dataloader = DataLoader(list(zip(X_train, Y_train)), 
                                batch_size=batch_size, 
                                shuffle=True)

    val_dataloader = DataLoader(list(zip(X_test, Y_test)), 
                                batch_size=batch_size, 
                                shuffle=True)
    
    val_losses = []
    train_losses = []

    early_stopper = EarlyStopper(patience=patience)
    
    if not quiet:
        print(f"Starting training for {epochs} epochs...")
        print(f"Train samples: {len(X_train)}, Val samples: {len(X_test)}")
        print(f"Batch size: {batch_size}, Learning rate: {lr}")
        print("-" * 60)
    
    with tqdm(range(epochs), unit='Epoch', disable=quiet, desc='Training') as tepoch:
        for epoch in tepoch:
            
            # training
            epoch_train_loss = []
            for i, (X, Y) in enumerate(train_dataloader):
                
                model.train() 
                model_loss = model.learning_loss(X, Y)

                optimizer.zero_grad()
                model_loss.backward()
                optimizer.step()
                
                epoch_train_loss.append(model_loss.item())
            
            train_losses.append(np.mean(epoch_train_loss))
            
            # validation 
            with torch.no_grad():
                epoch_validate_loss = []
                for i, data in enumerate(val_dataloader):
                    X, Y = data
                    epoch_validate_loss.append(model.learning_loss(X, Y).item())
                val_losses.append(np.mean(epoch_validate_loss))

            # update progress bar with both losses
            tepoch.set_postfix({
                'train_loss': f"{train_losses[-1]:.6f}",
                'val_loss': f"{val_losses[-1]:.6f}"
            })
            
            # print every 10 epochs if not quiet
            if not quiet and (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - train_loss: {train_losses[-1]:.6f}, val_loss: {val_losses[-1]:.6f}")
            
            # early stopping
            es = early_stopper.early_stop(val_losses[-1], model)
            if es:
                if not quiet:
                    print("-" * 60)
                    print(f"Early stopping triggered at epoch {epoch + 1}")
                    print(f'Best validation loss: {early_stopper.min_validation_loss:.6f}')
                model.load_state_dict(es)
                return
    
    if not quiet:
        print("-" * 60)
        print(f"Training completed. Final val loss: {val_losses[-1]:.6f}")
        


def ae(Xs, Ys, train_indices, test_indices,
       regularizer='models.AECross', 
       alpha=1, lam=1,
       N_dims=8, batch_size=512, lr=0.0001, epochs=300,
       validation_split=0.3, patience=30, quiet=False,
       save_path=None):
    """
    train paired AE model and embed data

    :param Xs:
    :param Ys:

    :param train_indices:
    :param test_indices:

    :param regularizer:
    :param alpha:
    :param lam:
    :param N_dims:
    
    :param batch_size:
    :param lr:
    :param epochs:
    :param validation_split:
    :param patience:
    :param quiet:
    :param save_path: path to save model weights (optional)
    """
    X_train = Xs[train_indices]
    Y_train = Ys[train_indices]
    
    X_test = Xs[test_indices]
    Y_test = Ys[test_indices]
    
    if 128 < N_dims or 128 < N_dims:
        warnings.warn("Hidden layer smaller than latent dimension. Consider reducing N_dims")
        
    # assert X_train.shape[1] // 4 > 0, "Hidden layer with size 0. Consider tiling input."
    # assert Y_train.shape[1] // 4 > 0, "Hidden layer with size 0. Consider tiling input."
    
    model = eval(regularizer)(X_train.shape[1], Y_train.shape[1], N_dims, 
                              alpha=alpha, lam=lam).cuda()
    
    train(model, X_train, Y_train, X_test, Y_test, 
          batch_size=batch_size, lr=lr, epochs=epochs, patience=patience,
          quiet=quiet)
    
    # save model weights if save_path is provided
    if save_path is not None:
        save_model(model, save_path, regularizer, N_dims, alpha, lam)
    
    with torch.no_grad():
        model.eval()
        Zx, Zy = model.encode(Xs, Ys)
        
        Zx, Zy = Zx.cpu(), Zy.cpu()


        return Zx.cpu(), Zy.cpu(), model


def save_model(model, save_path, regularizer, N_dims, alpha, lam):
    """
    save model weights and config
    
    :param model: trained model
    :param save_path: path to save weights
    :param regularizer: model class name
    :param N_dims: latent dimension
    :param alpha: autoencoder reconstruction loss weight
    :param lam: cross reconstruction loss weight
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'regularizer': regularizer,
        'N_dims': N_dims,
        'alpha': alpha,
        'lam': lam,
        'x_dim': model.xx_decoder[-1].out_features,
        'y_dim': model.yy_decoder[-1].out_features,
    }
    
    torch.save(checkpoint, save_path)
    print(f"Model saved to: {save_path}")


def load_model(checkpoint_path, device='cuda'):
    """
    load model weights and create model instance
    
    :param checkpoint_path: path to checkpoint file
    :param device: device to load model on
    
    :return: loaded model
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    regularizer = checkpoint['regularizer']
    x_dim = checkpoint['x_dim']
    y_dim = checkpoint['y_dim']
    N_dims = checkpoint['N_dims']
    alpha = checkpoint['alpha']
    lam = checkpoint['lam']
    
    model = eval(regularizer)(x_dim, y_dim, N_dims, alpha=alpha, lam=lam).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded from: {checkpoint_path}")
    print(f"  Regularizer: {regularizer}")
    print(f"  X dim: {x_dim}, Y dim: {y_dim}, Latent dim: {N_dims}")
    
    return model


def encode_with_model(model, Xs, Ys, device='cuda'):
    """
    encode data using loaded model
    
    :param model: loaded model
    :param Xs: input X, numpy array or torch tensor
    :param Ys: input Y, numpy array or torch tensor
    :param device: device to run on
    
    :return: (Zx, Zy) latent representations
    """
    # convert to tensor if needed
    if not torch.is_tensor(Xs):
        Xs = torch.from_numpy(Xs).float()
    if not torch.is_tensor(Ys):
        Ys = torch.from_numpy(Ys).float()
    
    Xs = Xs.to(device)
    Ys = Ys.to(device)
    
    with torch.no_grad():
        model.eval()
        Zx, Zy = model.encode(Xs, Ys)
    
    return Zx.cpu(), Zy.cpu()

def lmi(Xs, Ys, regularizer='models.AECross', 
         alpha=1, lam=1,
         N_dims=8, validation_split=0.5, estimate_on_val=True,
         batch_size=512, lr=0.0001, epochs=300, patience=30,
         quiet=False):
    """
    return pMIs, with NaNs for points not included in KSG estimate

    :param Xs:
    :param Ys:

    :param regularizer:
    :param alpha:
    :param lam:
    :param N_dims:
    
    :param batch_size:
    :param lr:
    :param epochs:
    :param validation_split:
    :param patience:
    :param quiet:
    """

    Xs = torch.from_numpy(np.nan_to_num((Xs - Xs.mean(axis=0)) / Xs.std(axis=0))).float().cuda()
    Ys = torch.from_numpy(np.nan_to_num((Ys - Ys.mean(axis=0)) / Ys.std(axis=0))).float().cuda()

    Xs = torch.clip(Xs, min=-10, max=10)
    Ys = torch.clip(Ys, min=-10, max=10)

    assert len(Xs) == len(Ys), "X and Y must be same length!"
    
    N_train = int(len(Xs) * (1 - validation_split))
    
    indices = np.arange(len(Xs))
    np.random.shuffle(indices)
    
    train_indices = indices[:N_train]
    test_indices = indices[N_train:]

    
    Zx, Zy, model = ae(Xs, Ys, train_indices, test_indices,
                regularizer=regularizer, N_dims=N_dims, batch_size=batch_size,
                patience=patience, epochs=epochs, 
                lr=lr, quiet=quiet,
                alpha=alpha, lam=lam)

    if torch.isnan(Zx).any() or torch.isnan(Zy).any():
        warnings.warn("NaNs in embedding! converted to 0s")

    Zx = torch.nan_to_num(Zx)
    Zy = torch.nan_to_num(Zy)
    
    estimate = 0

    if estimate_on_val:

        # make nan array
        estimate = np.zeros(len(Xs))
        estimate += np.nan

        # fill val pMIs
        estimate[indices[N_train:]] = ksg.mi(Zx.cpu()[indices[N_train:]], 
        Zy.cpu()[indices[N_train:]])
    
    else:
        estimate += ksg.mi(Zx.cpu(), Zy.cpu())
    
    return estimate, (Zx.cpu(), Zy.cpu()), model
