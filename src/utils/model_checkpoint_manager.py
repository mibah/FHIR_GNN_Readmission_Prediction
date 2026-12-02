import os
import shutil
import torch

class ModelCheckpointManager:
    def __init__(self, checkpoint_dir="checkpoints", window_size=10):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.window_size = window_size
        self.window_checkpoints = []

        self.global_best_loss = float("inf")
        self.global_best_path = None

    def save_epoch(self, model, epoch, val_loss, kl_loss):
        ckpt_path = os.path.join(self.checkpoint_dir, f"epoch_{epoch}.pt")
        torch.save(model.state_dict(), ckpt_path)

        self.window_checkpoints.append((kl_loss, epoch, ckpt_path))

        if len(self.window_checkpoints) >= self.window_size:
            self._process_window(model)

    def _process_window(self, model):
        best_in_window = min(self.window_checkpoints, key=lambda x: x[0])
        best_loss, best_epoch, best_path = best_in_window

        if best_loss < self.global_best_loss:
            self.global_best_loss = best_loss
            self.global_best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            shutil.copy(best_path, self.global_best_path)

            meta_file = os.path.join(self.checkpoint_dir, "best_model_meta_data.txt")
            with open(meta_file, "w", encoding="utf-8") as f:
                f.write(f"best model epoch: {best_epoch}")

            print(f"New global best (epoch {best_epoch} | val_loss={best_loss:.4f})")

        for _, _, path in self.window_checkpoints:
            if not (self.global_best_path and os.path.samefile(path, self.global_best_path)):
                os.remove(path)

        self.window_checkpoints.clear()

    def load_best(self, model):
        if self.global_best_path and os.path.exists(self.global_best_path):
            model.load_state_dict(torch.load(self.global_best_path))
            print(f"Loaded best model from {self.global_best_path} with val_loss={self.global_best_loss:.4f}")
        return model
