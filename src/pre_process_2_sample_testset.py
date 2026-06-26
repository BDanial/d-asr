import shutil

from datasets import DatasetDict, load_from_disk

data_path = "/teamspace/studios/this_studio/datasets/cleaned_BDanial/d-asr-1"
temp_path = "/teamspace/studios/this_studio/datasets/cleaned_BDanial/d-asr-1_temp"

print(f"Loading dataset from {data_path}...")
dataset = load_from_disk(data_path)

# 1. Keep the full train set exactly as it is
train_ds = dataset["train"]
print(f"Train set size: {len(train_ds)} (Keeping unchanged)")

# 2. Process ONLY the test set
test_ds = dataset["test"]
print(f"\nOriginal test set size: {len(test_ds)}")

df_test = test_ds.to_pandas()
sampled_indices = []

print("\nSampling from test set:")
# Group by poet and sample up to 334 indices
for poet_id, group in df_test.groupby("meta_poetId"):
    n_samples = min(334, len(group))

    # Print the poet ID and sampling stats as requested
    print(
        f" -> meta_poetId: {poet_id} | Available: {len(group)} | Sampled: {n_samples}"
    )

    indices = group.sample(n=n_samples, random_state=42).index.tolist()
    sampled_indices.extend(indices)

# Create the new downsampled test split
new_test_ds = test_ds.select(sampled_indices)
print(f"\nNew sampled test set size: {len(new_test_ds)}")

# 3. Reconstruct the dataset dictionary with the untouched train and new test
new_dataset = DatasetDict({"train": train_ds, "test": new_test_ds})

# 4. Save to a temporary path first to prevent memory-mapping crashes
print(f"\nSaving sampled dataset to temporary path: {temp_path}...")
new_dataset.save_to_disk(temp_path)

# 5. Safely replace the original folder
print("Replacing original folder with the newly sampled data...")
shutil.rmtree(data_path)
shutil.move(temp_path, data_path)

print("Done! The dataset at your path has been updated.")
