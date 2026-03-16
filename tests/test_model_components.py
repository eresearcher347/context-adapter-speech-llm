
import unittest
import unittest.mock
import sys
import os
import torch
import torch.nn as nn

# Ensure project root is in path
sys.path.append(os.getcwd())

# Mock modules to avoid heavy imports/downloads
# We need to mock transformers.AutoModel, AutoModelForCausalLM, etc.
# sys.modules["peft"] = unittest.mock.MagicMock()

from model import config as model_config
from model import model

class TestModelComponents(unittest.TestCase):
    def setUp(self):
        self.config = model_config.ModelConfig(
            audio_config=unittest.mock.MagicMock(hidden_size=128),
            text_config=unittest.mock.MagicMock(hidden_size=256, num_attention_heads=4),
            stack_factor=2,
            hidden_size=64, # Projector hidden dimension
            norm_init=0.1,
            projector_act="silu",
            vocab_size=1000
        )
        self.config.audio_config.hidden_size = 128
        self.config.text_config.hidden_size = 256

    def test_projector_shape(self):
        projector = model.Projector(self.config)
        
        # Audio features: B=1, T=10, C=128
        # Stack factor = 2
        # Expected T_out = 10/2 = 5
        audio_features = torch.randn(1, 10, 128)
        
        output = projector(audio_features)
        
        # Expected shape: B=1, T=5, D=256 (text hidden size)
        self.assertEqual(output.shape, (1, 5, 256))

    @unittest.mock.patch.object(model.Model, "_create_audio_tower")
    @unittest.mock.patch.object(model.Model, "_create_language_model")
    @unittest.mock.patch.object(model.Model, "post_init")
    def test_model_forward_shape(self, mock_post_init, mock_create_lm, mock_create_at):
        # Mock Audio Tower
        mock_audio_tower = unittest.mock.MagicMock(spec=nn.Module)
        mock_audio_tower.forward.return_value.last_hidden_state = torch.randn(1, 10, 128)
        mock_audio_tower.dtype = torch.float32
        mock_create_at.return_value = mock_audio_tower
        
        # Mock Language Model
        mock_lm = unittest.mock.MagicMock()
        # Mock LM forward return
        mock_lm_output = unittest.mock.MagicMock()
        mock_lm_output.logits = torch.randn(1, 15, 1000) # 15 tokens total
        mock_lm.forward.return_value = mock_lm_output
        mock_lm.get_input_embeddings.return_value = nn.Embedding(1000, 256)
        mock_create_lm.return_value = mock_lm
        
        # Instantiate Model
        # We need to ensure _create_multi_modal_projector uses our config
        # It creates a Projector which we tested above, so it should be fine to let it run real code
        # provided it doesn't need external weights. Projector only uses config logic.
        
        model_instance = model.Model(self.config)
        
        # Prepare inputs
        audio_values = torch.randn(1, 128, 80) # dummy audio
        audio_token_start_idx = torch.tensor([1]) # insert audio after 1st token
        audio_lens = torch.tensor([80])
        audio_token_len = torch.tensor([5]) # 10 frames / stack 2 = 5
        audio_batch_size = torch.tensor([1])
        
        # We need input_ids to be large enough to hold the audio. 
        # 1 start token + 5 audio tokens + maybe end token?
        # Let's use input_ids size 10
        valid_input_ids = torch.zeros((1, 10), dtype=torch.long)
        
        output = model_instance(
            input_ids=valid_input_ids,
            audio_values=audio_values,
            audio_token_start_idx=audio_token_start_idx,
            audio_lens=audio_lens,
            audio_token_len=audio_token_len,
            audio_batch_size=audio_batch_size
        )
        
        self.assertIsNotNone(output)

if __name__ == '__main__':
    unittest.main()
