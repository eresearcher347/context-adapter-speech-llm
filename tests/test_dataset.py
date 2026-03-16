
import unittest
import unittest.mock
import sys
import os
import torch
import numpy as np

# Ensure project root is in path
sys.path.append(os.getcwd())

# Mock modules that might cause import issues
mock_truecase = unittest.mock.MagicMock() 
sys.modules["truecase"] = mock_truecase

# Needs to be imported after mocks
from utils import processing
from utils import data_proc
from data import data_sample

class TestDataset(unittest.TestCase):
    
    def test_dataproc_process(self):
        # Setup mocks
        mock_dataset = unittest.mock.MagicMock()
        mock_processor = unittest.mock.MagicMock()
        
        # Dataproc expects a dataset and a processor
        # We need to mock what processor returns
        mock_processor.tokenizer.apply_chat_template.return_value = "User: Hello <|audio|>"
        
        # Mock processor call return value
        mock_processor.return_value = {
            "input_ids": torch.tensor([[101, 102, 103]]),
            "attention_mask": torch.tensor([[1, 1, 1]])
        }
        
        # Initialize Dataproc
        dataproc = data_proc.Dataproc(
            dataset=mock_dataset,
            processor=mock_processor,
            loss_mask_type="after_audio" # Mock enum or string if handled
        )
        
        # Create a dummy sample
        sample = data_sample.VoiceSample(
            messages=[{"role": "user", "content": "Hello"}],
            audio=np.zeros(16000),
            sample_rate=16000
        )
        
        # We need to mock _compute_loss_mask_len because it calls processor again
        with unittest.mock.patch.object(dataproc, '_compute_loss_mask_len', return_value=1):
            result = dataproc._process(sample)
            
        # Verify result keys
        self.assertIn("input_ids", result)
        self.assertIn("labels", result)
        self.assertIn("attention_mask", result)
        
        # Verify labels are properly masked (first token should be -100 based on loss_mask_len=1)
        self.assertEqual(result["labels"][0], -100)
        self.assertEqual(result["labels"][1], 102) # Should match input_ids

    def test_data_collator_padding(self):
        import transformers
        
        # Create collator
        tokenizer = unittest.mock.MagicMock()
        tokenizer.pad_token_id = 0
        tokenizer.padding_side = "right"
        # tokenizer.pad needs to return a dict-like object
        tokenizer.pad.return_value = {"input_ids": torch.tensor([[1, 2, 0], [1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]]), "labels": torch.tensor([[1, 2, -100], [1, 2, 3]])}
        
        collator = processing.DataCollatorForSeq2SeqWithAudio(tokenizer=tokenizer)
        
        # Create two features with different audio lengths
        feature1 = {
            "input_ids": torch.tensor([1, 2]),
            "attention_mask": torch.tensor([1, 1]),
            "labels": torch.tensor([1, 2]),
            "audio_values": [torch.randn(1, 100)] # list of tensors
        }
        # Populate pop-able fields expected by collator
        feature1["audio_lens"] = [torch.tensor(100)]
        feature1["audio_token_len"] = [torch.tensor(10)]
        feature1["audio_token_start_idx"] = [torch.tensor(0)]

        feature2 = {
            "input_ids": torch.tensor([1, 2, 3]),
            "attention_mask": torch.tensor([1, 1, 1]),
            "labels": torch.tensor([1, 2, 3]),
            "audio_values": [torch.randn(1, 200)] 
        }
        feature2["audio_lens"] = [torch.tensor(200)]
        feature2["audio_token_len"] = [torch.tensor(20)]
        feature2["audio_token_start_idx"] = [torch.tensor(0)]
        
        batch = collator([feature1, feature2])
        
        # Verify audio values are padded to max length (200)
        self.assertEqual(batch["audio_values"].shape[-1], 200)
        
        # Verify input_ids are padded via super().call -> huggingface default is usually pad to max in batch
        # But we mocked tokenizer, so we rely on DataCollatorForSeq2Seq behavior. 
        # Since we passed mock tokenizer, let's verify if 'input_ids' are present and shaped correctly.
        self.assertIn("input_ids", batch)
        self.assertEqual(batch["input_ids"].shape[0], 2)

if __name__ == '__main__':
    unittest.main()
