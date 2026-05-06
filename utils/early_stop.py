import numpy as np

class EarlyStopper:
    """
    早停模块
    """
    def __init__(self, patience=10, use_loss=True):
        self.local_val_optimum = float("inf") if use_loss else -float("inf")
        self.use_loss = use_loss
        self.patience = patience
        self.best_epoch = -1
        self.counter = -1
        self.train_loss, self.train_acc = None, None
        self.val_loss, self.val_acc = None, None

    def __call__(self, epoch, val_loss, val_acc=None, train_loss=None, train_acc=None):
        if self.use_loss:
            if val_loss <= self.local_val_optimum:
                self.counter = 0
                self.local_val_optimum = val_loss
                self.best_epoch = epoch
                self.train_loss, self.train_acc = train_loss, train_acc
                self.val_loss, self.val_acc = val_loss, val_acc
                return False
            else:
                self.counter += 1
                return self.counter >= self.patience
        else:
            if val_acc >= self.local_val_optimum:
                self.counter = 0
                self.local_val_optimum = val_acc
                self.best_epoch = epoch
                self.train_loss, self.train_acc = train_loss, train_acc
                self.val_loss, self.val_acc = val_loss, val_acc
                return False
            else:
                self.counter += 1
                return self.counter >= self.patience

    def get_best_vl_metrics(self):
        return self.train_loss, self.train_acc, self.val_loss, self.val_acc, self.best_epoch
    

class SurrogateEarlyStopper:
    def __init__(self, patience=10, min_delta=0.001, verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.accuracy = -1
        self.fidelity = -1
        self.best_accuracy = -1
        self.best_fidelity = -1
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, current_accuracy, current_fidelity, current_epoch):
        self.accuracy = current_accuracy
        self.fidelity = current_fidelity
        accuracy_improved = (current_accuracy - self.best_accuracy) > self.min_delta
        fidelity_improved = (current_fidelity - self.best_fidelity) > self.min_delta
        # if accuracy_improved:
        if accuracy_improved or fidelity_improved:
            self.counter = 0
            if accuracy_improved:
                self.best_accuracy = current_accuracy
            if fidelity_improved:
                self.best_fidelity = current_fidelity
            self.best_epoch = current_epoch
            if self.verbose:
                print(f"Validation metrics improved. Best accuracy: {self.best_accuracy:.4f}, Best fidelity: {self.best_fidelity:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"Early stopping triggered at epoch {current_epoch}. Best epoch was {self.best_epoch}.")
        
        return self.early_stop
    
    def get_best_vl_metrics(self):
        return self.accuracy, self.fidelity, self.best_accuracy, self.best_fidelity, self.best_epoch