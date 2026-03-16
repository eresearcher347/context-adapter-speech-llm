
import unittest
import unittest.mock
import sys
import os
import dataclasses
import tempfile
import shutil
import torch
import transformers
from typing import Any

# Ensure project root is in path
sys.path.append(os.getcwd())

# Mock truecase before importing modules that use it
mock_truecase = unittest.mock.MagicMock()
sys.modules["truecase"] = mock_truecase

from training import config_base
from training import train
from training import model_types
from training import model_types
from data import datasets
from data import types

class TestTrainingFlow(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for output
        self.test_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.test_dir)

    @unittest.mock.patch('training.train.wandb')
    @unittest.mock.patch('training.train.prepare_dataset')
    @unittest.mock.patch('training.model_types.create_model_pack')
    @unittest.mock.patch('training.trainer.Trainer')
    def test_train_loop_runs(self, mock_trainer_cls, mock_create_model_pack, mock_prepare_dataset, mock_wandb):
        """
        Verifies that training.train.run() sets up and calls the trainer correctly.
        """
        # --- 1. Setup Config ---
        # Create a minimal config
        config = config_base.TrainConfig(
            model_type="speech_llm",
            audio_model="openai/whisper-tiny", # Dummy, won't be loaded due to mocks
            text_model="gpt2", # Dummy
            data_sets=[{"name": "dummy_data"}],
            train_dataset_args=types.VoiceDatasetArgs(),
            val_dataset_args=types.VoiceDatasetArgs(),
            batch_size=1,
            max_steps=1,
            val_steps=0, # Disable eval explicitly for simplicity
            save_steps=0,
            output_dir=self.test_dir,
            num_workers=0,
            device='cpu',
            do_train=True,
            do_eval=False,
            report_logs_to=[], # Disable wandb real logging attempts
        )
        
        # --- 2. Setup Mocks ---
        
        # Mock ModelPack
        mock_model_pack = unittest.mock.Mock()
        # Mock Data Collator and Dataset
        def dummy_data_collator(features):
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "labels": torch.tensor([[1, 2, 3]]),
                "attention_mask": torch.tensor([[1, 1, 1]]),
            }
        
        mock_model_pack.data_collator = dummy_data_collator
        mock_model_pack.processor = unittest.mock.Mock()

        class DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(1, 1)
                self.config = unittest.mock.Mock()
                self.gradient_checkpointing_enable = unittest.mock.Mock()
            
            def forward(self, *args, **kwargs):
                return {"loss": torch.tensor(0.0, requires_grad=True) * 1}

            def print_trainable_parameters(self):
                pass
            
            def get_input_embeddings(self):
                return self.layer

        mock_model = DummyModel()
        mock_model_pack.model = mock_model
        mock_model.device = torch.device("cpu")
        mock_create_model_pack.return_value = mock_model_pack

        # Mock Data - use a list so it's iterable and has a length
        mock_train_dataset = [{"input_ids": [1]}] * 10
        mock_prepare_dataset.return_value = mock_train_dataset
        
        # Mock Trainer
        mock_trainer_instance = mock_trainer_cls.return_value
        
        # --- 3. Run Function ---
        train.run(config)
        
        # --- 4. Assertions ---
        # Check that model pack was created
        mock_create_model_pack.assert_called_once_with(config)
        
        # Check that datasets were prepared
        # Called for train
        self.assertTrue(mock_prepare_dataset.called)
        
        # Check that Trainer was initialized
        mock_trainer_cls.assert_called_once()
        call_kwargs = mock_trainer_cls.call_args[1]
        self.assertEqual(call_kwargs['model'], mock_model)
        self.assertEqual(call_kwargs['train_dataset'], mock_train_dataset)
        
        # Check that train() was called on the trainer
        mock_trainer_instance.train.assert_called_once()    
        
        # Check that save_final_model was called (which calls trainer.save_model)
        # Verify trainer.save_model called
        mock_trainer_instance.save_model.assert_called()

if __name__ == '__main__':
    unittest.main()
