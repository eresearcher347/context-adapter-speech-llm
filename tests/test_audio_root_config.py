import sys
import os

# Add the project root to sys.path
sys.path.append(os.getcwd())

from unittest.mock import MagicMock, patch
from data import registry, types, dataset
from training import config_base

def test_audio_root_override():
    # Mock load_hf_dataset to avoid actual network/disk access
    with patch.object(dataset.VoiceDataset, '_load_hf_dataset') as mock_load:
        # returns a mock object that can be iterated
        mock_ds = MagicMock()
        mock_ds.__len__.return_value = 10
        mock_load.return_value = mock_ds

        # Mock a dataset config
        mock_dataset_name = "mock_dataset_for_test"
        
        mock_config = types.DatasetConfig(
            name=mock_dataset_name,
            path="mock/path",
            splits=[
                types.DatasetSplitConfig(
                    name="train",
                    num_samples=10,
                    split=types.DatasetSplit.TRAIN
                )
            ]
        )
        
        # Register the mock dataset
        try:
            registry.register_datasets([mock_config])
        except AssertionError:
            pass # Already registered
        
        # Create DatasetOptions with a specific audio_root
        audio_root_val = "/tmp/custom_audio_root"
        ds_options = config_base.DatasetOptions(name=mock_dataset_name, audio_root=audio_root_val)
        
        # Create DatasetArgs
        ds_args = types.VoiceDatasetArgs()
        
        # Call create_dataset via registry, mimicking train.py usage
        ds = registry.create_dataset(
            ds_options.name,
            ds_args,
            audio_root=ds_options.audio_root
        )
        
        # Verify the audio_root in the created dataset config
        print(f"Dataset Name: {ds.name}")
        print(f"Expected audio_root: {audio_root_val}")
        print(f"Actual audio_root: {ds._config.audio_root}")
        
        assert ds._config.audio_root == audio_root_val, f"Mismatch: expected {audio_root_val}, got {ds._config.audio_root}"
        print("Test PASSED: audio_root correctly overridden.")

if __name__ == "__main__":
    try:
        test_audio_root_override()
    except Exception as e:
        print(f"Test FAILED: {e}")
        import traceback
        traceback.print_exc()
