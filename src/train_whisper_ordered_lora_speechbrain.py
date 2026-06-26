import io
import json
import os
import random
import shutil
from collections import defaultdict

import jiwer
import matplotlib.pyplot as plt
import numpy as np
import speechbrain as sb
import torch
import torchaudio
from datasets import Audio, DatasetDict, load_dataset, load_from_disk
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# /teamspace/studios/this_studio/train_whisper/datasets
DS_PATH = "/teamspace/studios/this_studio/whisper_train/datasets/cleaned_BDanial"


# ==========================================
# 1. THE CUSTOM SAMPLER
# ==========================================
class CenturySequentialSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size

        self.century_to_indices = defaultdict(list)
        # Groups indices by the exact ganjoor dataset column
        for idx, row in enumerate(dataset):
            century = row["century_in_hijri"]
            self.century_to_indices[century].append(idx)

        self.sorted_centuries = sorted(list(self.century_to_indices.keys()))

    def __iter__(self):
        for century in self.sorted_centuries:
            indices = self.century_to_indices[century].copy()
            random.shuffle(indices)

            for i in range(0, len(indices), self.batch_size):
                yield indices[i : i + self.batch_size]

    def __len__(self):
        return sum(
            (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.century_to_indices.values()
        )


# ==========================================
# 2. DATA COLLATION
# ==========================================
class WhisperCollateFn:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        audio_arrays = [item["audio"]["array"] for item in batch]
        texts = [item["text"] for item in batch]

        # Audio feature extraction
        inputs = self.processor(audio_arrays, sampling_rate=16000, return_tensors="pt")

        # Text tokenization
        labels_batch = self.processor.tokenizer(
            text=texts,
            padding="max_length",
            # truncation=True,
            max_length=448,
            return_tensors="pt",
        )
        labels = labels_batch.input_ids

        # Ignore padding tokens in the PyTorch loss function
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return inputs.input_features, labels


# ==========================================
# 3. THE CUSTOMIZED SPEECHBRAIN CLASS
# ==========================================
class GanjoorWhisperBrain(sb.Brain):
    def __init__(self, modules, opt_class, hparams, run_opts=None, **kwargs):
        super().__init__(modules, opt_class, hparams, run_opts=run_opts, **kwargs)
        self.processor = hparams["processor"]
        self.test_loader = hparams["test_loader"]
        self.eval_interval = hparams["eval_interval"]
        self.save_interval = hparams["save_interval"]
        self.model_nickname = hparams["model_nickname"]

        # Tracking states
        self.global_step = 0
        self.saved_checkpoints = []

        # History for plotting
        self.history = {
            "train_loss": [],  # Tuples of (step, loss)
            "eval_steps": [],  # Steps where eval occurred
            "test_loss": [],
            "test_wer": [],
        }

    def compute_forward(self, batch, stage):
        input_features, labels = batch
        input_features = input_features.to(self.device)
        labels = labels.to(self.device)

        outputs = self.modules.whisper(input_features=input_features, labels=labels)
        return outputs

    def compute_objectives(self, predictions, batch, stage):
        return predictions.loss

    def fit_batch(self, batch):
        """Overrides SpeechBrain's fit_batch to track step-by-step loss and run mid-epoch eval."""
        # 1. Run standard SpeechBrain training step (forward, backward, optimize)
        loss = super().fit_batch(batch)

        # 2. Track our custom metrics
        self.global_step += 1
        self.history["train_loss"].append((self.global_step, loss.item()))

        # 3. Save at every 0.5 and Evaluate at every 0.2 of an epoch
        if self.global_step % self.save_interval == 0:
            self.save_and_prune_checkpoint()
        if self.global_step % self.eval_interval == 0:
            self.run_custom_evaluation()

        return loss

    def run_custom_evaluation(self, save_checkpoint=False):
        """Runs evaluation, tracks metrics, and manages space-efficient saving."""
        print(f"\n--- Running 0.2 Epoch Evaluation at step {self.global_step} ---")
        self.modules.whisper.eval()

        total_eval_loss = 0.0
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            for batch in self.test_loader:
                input_features, labels = batch
                input_features = input_features.to(self.device)
                labels = labels.to(self.device)

                # 1. Compute Loss
                outputs = self.modules.whisper(
                    input_features=input_features, labels=labels
                )
                total_eval_loss += outputs.loss.item()

                # 2. Generate text for WER
                predicted_ids = self.modules.whisper.generate(
                    input_features=input_features,
                    language="fa",  # 'fa' is the ISO code for Persian/Farsi
                    task="transcribe",  # Ensures it transcribes instead of translating to English
                    # forced_decoder_ids=None # Cleans up the deprecation warning
                )

                # Prepare labels for decoding (ignore -100 padding)
                labels = labels.cpu().numpy()
                labels = np.where(
                    labels != -100, labels, self.processor.tokenizer.pad_token_id
                )

                pred_texts = self.processor.batch_decode(
                    predicted_ids, skip_special_tokens=True
                )
                target_texts = self.processor.batch_decode(
                    labels, skip_special_tokens=True
                )

                all_predictions.extend(pred_texts)
                all_targets.extend(target_texts)

        # Calculate averages
        avg_loss = total_eval_loss / len(self.test_loader)
        wer = jiwer.wer(all_targets, all_predictions)

        print(f"Eval Results -> Loss: {avg_loss:.4f} | WER: {wer:.4f}")

        # Save metrics
        self.history["eval_steps"].append(self.global_step)
        self.history["test_loss"].append(avg_loss)
        self.history["test_wer"].append(wer)

        self.modules.whisper.train()

    def save_and_prune_checkpoint(self):
        print("SAVING CHECK POINT...")
        save_dir = (
            f"./checkpoints/{self.model_nickname}/whisper_step_{self.global_step}"
        )
        os.makedirs(save_dir, exist_ok=True)

        # Save HF model and processor
        self.modules.whisper.save_pretrained(save_dir)
        self.processor.save_pretrained(save_dir)
        self.saved_checkpoints.append(save_dir)

        # Prune oldest if we have more than 3
        if len(self.saved_checkpoints) > 3:
            oldest = self.saved_checkpoints.pop(0)
            if os.path.exists(oldest):
                shutil.rmtree(oldest)
                print(
                    f"Deleted old {self.model_nickname} checkpoint: {oldest} (Space optimization)"
                )


# ==========================================
# 4. PLOTTING & REPORTING UTILITY (CRASH-PROOF)
# ==========================================
def save_reports_and_plot(history, model_nickname):
    print(f"\nSaving evaluation reports for {model_nickname}...")
    with open(f"training_history_report_{model_nickname}.json", "w") as f:
        json.dump(history, f, indent=4)

    # Safely extract training data
    if "train_loss" in history and len(history["train_loss"]) > 0:
        train_steps, train_losses = zip(*history["train_loss"])
    else:
        print("Warning: No train_loss data found!")
        train_steps, train_losses = [], []

    eval_steps = history.get("eval_steps", [])
    test_losses = history.get("test_loss", [])
    test_wers = history.get("test_wer", [])

    # Only attempt to plot if we have data
    if train_losses:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Plot 1: Loss History
        ax1.plot(train_steps, train_losses, label="Train Loss", alpha=0.3, color="blue")
        if eval_steps and test_losses:
            ax1.plot(
                eval_steps, test_losses, label="Test Loss", marker="o", color="red"
            )
        ax1.set_title("Loss History")
        ax1.set_xlabel("Training Steps")
        ax1.set_ylabel("Cross Entropy Loss")
        ax1.legend()
        ax1.grid(True)

        # Plot 2: WER History
        if eval_steps and test_wers:
            ax2.plot(eval_steps, test_wers, label="Test WER", marker="o", color="green")
        ax2.set_title("Word Error Rate (WER) on Test Set")
        ax2.set_xlabel("Training Steps")
        ax2.set_ylabel("WER")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig(f"evaluation_plot_{model_nickname}.png")
        print(f"Plots saved as 'evaluation_plot_{model_nickname}.png'.")


# ==========================================
# 5. MAIN EXECUTION PIPELINE
# ==========================================
def main(model_name, batch_size, grad_acc):
    print("Loading Ganjoor Dataset...")
    ganjoor_ds = load_dataset(DS_PATH)

    print("Loading Hugging Face Whisper...")
    model_name = model_name
    processor = WhisperProcessor.from_pretrained(model_name)
    model_nickname = model_name.split("-")[-1]
    whisper_model = WhisperForConditionalGeneration.from_pretrained(model_name)

    BATCH_SIZE = batch_size

    # 1. Setup DataLoaders
    train_dataset = ganjoor_ds["train"]
    test_dataset = ganjoor_ds["test"]

    # FIX: Isolate the metadata column to prevent eager audio decoding in the sampler
    print("Initializing Sampler (reading metadata)...")
    metadata_only_train = train_dataset.select_columns(["century_in_hijri"])
    century_sampler = CenturySequentialSampler(
        metadata_only_train, batch_size=BATCH_SIZE
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_sampler=century_sampler,
        # collate_fn=create_collate_fn(processor),
        collate_fn=WhisperCollateFn(processor),
        num_workers=4,
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        # collate_fn=create_collate_fn(processor),
        collate_fn=WhisperCollateFn(processor),
        num_workers=4,
    )

    # 2. Calculate 0.2 Epoch Interval
    batches_per_epoch = len(train_dataloader)
    eval_interval = max(1, int(batches_per_epoch * 0.2))
    save_interval = max(1, int(batches_per_epoch * 0.5))
    print(
        f"Total batches per epoch: {batches_per_epoch}. Evaluating every {eval_interval} steps."
    )

    # 3. Initialize SpeechBrain
    modules = {"whisper": whisper_model}
    opt_class = lambda x: torch.optim.AdamW(x, lr=1e-5)

    hparams = {
        "processor": processor,
        "test_loader": test_dataloader,
        "eval_interval": eval_interval,
        "save_interval": save_interval,
        "model_nickname": model_nickname,
    }

    asr_brain = GanjoorWhisperBrain(
        modules=modules,
        opt_class=opt_class,
        hparams=hparams,
        run_opts={
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "grad_accumulation_factor": grad_acc,
        },
    )

    print("Starting Training...")
    # We don't pass valid_set here, because our custom loop handles validation
    asr_brain.fit(epoch_counter=range(1, 3), train_set=train_dataloader)

    # 4. Generate Reports and Plots
    save_reports_and_plot(asr_brain.history, model_nickname)
    # --- CRITICAL RAM/VRAM CLEANUP ---
    print(f"Finished Whisper-{model_nickname}. Purging GPU memory before next run...")
    del whisper_model, processor, train_dataloader, test_dataloader, asr_brain, modules
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    MODEL_RUNS = [
        # [Model_name, "batch_size", "grad_accum"], real_barch_size = "batch_size" * "grad_accum"
        # ["openai/whisper-tiny", 72, 1],
        ["openai/whisper-small", 32, 2],
        ["openai/whisper-medium", 2, 32],
    ]
    for model_, batch_size, grad_acc in MODEL_RUNS:
        main(model_, batch_size, grad_acc)
