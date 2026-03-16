import unittest
from unittest import mock
import torch
import sys
import os

# Ensure project root is in path
sys.path.append(os.getcwd())

from inference import model_inference
from inference import infer
from utils import processing

class TestModelInference(unittest.TestCase):
    def setUp(self):
        # Patch the dependencies as imported in the module
        self.mock_transformers = mock.patch('inference.model_inference.transformers').start()
        self.mock_processing_module = mock.patch('inference.model_inference.processing_module').start()
        self.mock_speech_llm_model = mock.patch('inference.model_inference.speech_llm_model').start()
        self.mock_speech_llm_config = mock.patch('inference.model_inference.speech_llm_config').start()
        self.mock_device_helpers = mock.patch('inference.model_inference.device_helpers').start()
        
        # Configure device helpers
        self.mock_device_helpers.default_device.return_value = "cpu"
        self.mock_device_helpers.get_dtype.return_value = torch.float32

        # Configure transformers mocks
        self.mock_tokenizer = self.mock_transformers.AutoTokenizer.from_pretrained.return_value
        self.mock_tokenizer.eos_token_id = 1
        self.mock_tokenizer.pad_token_id = 0
        
        self.mock_processor = self.mock_processing_module.Processor.return_value
        
        # Configure model mock
        self.mock_model = self.mock_speech_llm_model.Model.from_pretrained.return_value
        self.mock_model.device = "cpu"
        self.mock_model.to.return_value = self.mock_model
        self.mock_model.eval.return_value = self.mock_model

    def tearDown(self):
        mock.patch.stopall()

    def test_init_defaults(self):
        """Test initialization with minimal arguments"""
        inference = model_inference.ModelInference(model_path="test/model")
        
        self.mock_speech_llm_model.Model.from_pretrained.assert_called_once()
        self.mock_transformers.AutoTokenizer.from_pretrained.assert_called()
        # inference.model is expected to be the return value of Model.from_pretrained
        self.assertEqual(inference.model, self.mock_model)

    def test_infer_batch(self):
        """Test infer_batch calls generate and formats output"""
        inference = model_inference.ModelInference(model_path="test/model")
        
        # Mock inputs
        mock_sample = mock.MagicMock()
        mock_inputs = {"input_ids": mock.MagicMock(), "attention_mask": mock.MagicMock()}
        # Make sure inputs have .to() method that returns themselves
        mock_inputs["input_ids"].to.return_value = mock_inputs["input_ids"]
        mock_inputs["attention_mask"].to.return_value = mock_inputs["attention_mask"]
        
        # Mock processor behavior
        inference.processor.return_value = mock_inputs
        inference._dataproc = mock.MagicMock(return_value=mock_inputs)
        
        # Mock data collator
        inference.data_collator = mock.MagicMock(return_value=mock_inputs)

        # Mock generate output
        mock_generate_output = mock.MagicMock()
        mock_generate_output.sequences = torch.tensor([[1, 2, 3, 4]])
        # Provide dummy scores as tuple of tensors, as expected by stack
        mock_generate_output.scores = (torch.zeros(1, 10),) 
        inference.model.generate.return_value = mock_generate_output
        inference._generate = mock.MagicMock(return_value=mock_generate_output)
        
        # Mock tokenizer decode
        self.mock_tokenizer.decode.return_value = "generated response"

        results = inference.infer_batch([mock_sample])
        
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].text, "generated response")
        inference._generate.assert_called_once()

    def test_infer_batch_metrics(self):
        """Test that metrics are computed if scores are present"""
        inference = model_inference.ModelInference(model_path="test/model")
        
        # Mock inputs with .to() support
        mock_inputs = {"input_ids": mock.MagicMock()}
        mock_inputs["input_ids"].to.return_value = mock_inputs["input_ids"]

        inference.data_collator = mock.MagicMock(return_value=mock_inputs)
        inference._dataproc = mock.MagicMock(return_value={})

        # Mock generate output with scores
        mock_generate_output = mock.MagicMock()
        mock_generate_output.sequences = torch.tensor([[1, 2, 3]]) # input len 1, output 2, 3
        
        # Mock scores: list of tensors (1, vocab_size)
        vocab_size = 10
        # 2 steps generated
        step1_scores = torch.randn(1, vocab_size)
        step2_scores = torch.randn(1, vocab_size)
        mock_generate_output.scores = (step1_scores, step2_scores)
        
        inference._generate = mock.MagicMock(return_value=mock_generate_output)
        self.mock_transformers.AutoTokenizer.from_pretrained.return_value.decode.return_value = "response"

        results = inference.infer_batch([mock.MagicMock()])
        
        self.assertIn("avg_logprob", results[0].metrics)
        self.assertIn("answer_entropy", results[0].metrics)

if __name__ == '__main__':
    unittest.main()
