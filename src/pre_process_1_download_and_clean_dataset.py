import os

from datasets import Audio, DatasetDict, load_dataset, load_from_disk
from tqdm import tqdm
from transformers import WhisperProcessor

os.environ.get("HF_TOKEN", default=None)
hf_token = "hf_"
# hf_token = os.environ.get("HF_TOKEN", default=None)
dataset_id = "BDanial/d-asr-1"
local_download_folder = f"./datasets/{dataset_id}"

# Use cache_dir to download directly to your specified folder
print(f"Downloading {dataset_id} to {local_download_folder}...")

dataset = load_dataset(dataset_id, cache_dir=local_download_folder, token=hf_token)

print("Download complete!")


def get_cleaned_dataset(dataset, max_tokens=448, cache_dir=None):
    """
    Scans the dataset for corrupted audio files, removes them,
    and caches the clean version to disk for future fast-loading.
    """
    if cache_dir:
        if os.path.exists(cache_dir):
            print(f"Loading previously cleaned dataset from {cache_dir}...")
            return load_from_disk(cache_dir)

    processor = WhisperProcessor.from_pretrained("openai/whisper-medium")
    train_ds = dataset["train"]
    bad_indices = []
    for idx in tqdm(
        range(len(train_ds)),
        desc="Scanning for corrupted and overly long audio files in memory...",
    ):
        try:
            # 1. Access the audio array to trigger the decoder (checks for corruption)
            _ = train_ds[idx]["audio"]

            # 2. Tokenize the text to check its exact length
            text = train_ds[idx]["text"]
            token_ids = processor.tokenizer(text).input_ids

            if len(token_ids) > max_tokens:
                # print(f"Index {idx} has too many tokens ({len(token_ids)}). Flagging for removal.")
                bad_indices.append(idx)

        except Exception as e:
            print(f"Corrupted file found at index {idx}: {e}")
            bad_indices.append(idx)

    if not bad_indices:
        print("No corrupted files found!")
        good_train_ds = train_ds
    else:
        print(f"Found {len(bad_indices)} bad/long files. Removing them...")
        good_train_ds = train_ds.select(
            [i for i in range(len(train_ds)) if i not in bad_indices]
        )

    # Reconstruct and save the dataset
    cleaned_dataset = DatasetDict({"train": good_train_ds, "test": dataset["test"]})

    if cache_dir:
        print(f"Saving cleaned dataset to {cache_dir}...")
        cleaned_dataset.save_to_disk(cache_dir)

    return cleaned_dataset


cleaned_dataset_path = f"./datasets/cleaned_{dataset_id}"
raw_ganjoor_ds = load_dataset(local_download_folder)
get_cleaned_dataset(raw_ganjoor_ds, cache_dir=cleaned_dataset_path)
