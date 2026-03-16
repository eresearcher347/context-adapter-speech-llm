import unittest
from unittest import mock
import sys
import os
from pathlib import Path

# Ensure project root is in path
sys.path.append(os.getcwd())

# Mock missing dependencies
sys.modules["evaluate"] = mock.MagicMock()
sys.modules["sacrebleu"] = mock.MagicMock()

from evaluation import eval as eval_module
from evaluation import eval_types

class TestEvaluationFlow(unittest.TestCase):
    def setUp(self):
        self.mock_inference = mock.MagicMock()
        
    def test_infer_dataset_shard(self):
        """Test processing of a dataset shard"""
        # Create dummy voice samples
        mock_sample = mock.MagicMock()
        # Mock messages.pop() to return the assistant message
        mock_sample.messages.pop.return_value = {"role": "assistant", "content": "A"}
        # Also need last message for question
        mock_sample.messages.__getitem__.return_value = {"content": "Q"}
        mock_sample.audio_transcript = "transcript"
        
        # Batch input: list of (index, sample)
        shard_iterator = iter([
            [(0, mock_sample)] 
        ])
        
        # Mock inference output
        mock_output = mock.MagicMock()
        mock_output.text = "generated"
        self.mock_inference.infer_batch.return_value = [mock_output]
        
        results = eval_module.infer_dataset_shard(
            inference=self.mock_inference,
            dataset_shard_iterator=shard_iterator
        )
        
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].expected_answer, "A")
        self.assertEqual(results[0].generated_answer, "generated")
        self.mock_inference.infer_batch.assert_called_once()

    @mock.patch('evaluation.eval.datasets.create_dataset')
    @mock.patch('evaluation.eval.eval_metrics.evaluate_answers')
    @mock.patch('evaluation.eval.wandb')
    @mock.patch('builtins.open', new_callable=mock.mock_open)
    @mock.patch('json.dump')
    def test_eval_datasets(self, mock_json_dump, mock_open, mock_wandb, mock_evaluate_answers, mock_create_dataset):
        """Test the full evaluation loop over datasets"""
        # Setup mocks
        mock_dataset = mock.MagicMock(spec=eval_module.datasets.GenericDataset)
        mock_dataset.name = "test_set"
        mock_dataset.__len__.return_value = 1
        
        # Create a sample that looks right
        mock_sample = mock.MagicMock()
        mock_sample.messages.pop.return_value = {"role": "assistant", "content": "A"}
        mock_sample.messages.__getitem__.return_value = {"content": "Q"}
        mock_sample.audio_transcript = "transcript"
        
        mock_dataset.__iter__.return_value = iter([mock_sample])
        mock_create_dataset.return_value = mock_dataset
        
        # Mock dataset config
        mock_dataset.get_config.return_value.eval_config = mock.MagicMock()
        
        # Mock inference output
        mock_output = mock.MagicMock()
        mock_output.text = "gen"
        self.mock_inference.infer_batch.return_value = [mock_output]
        
        # Mock metrics
        mock_evaluate_answers.return_value.score = 0.9
        
        # Dataset options
        dataset_options = [mock.MagicMock()]
        dataset_options[0].name = "test_ds"
        
        # Mock dataset args
        mock_dataset_args = mock.MagicMock()
        mock_dataset_args.max_samples = 1

        # Run eval
        metrics, files = eval_module.eval_datasets(
            inference=self.mock_inference,
            dataset_options=dataset_options,
            dataset_args=mock_dataset_args,
            batch_size=1,
            max_tokens=10,
            temperature=0.0,
            output_dir=Path("test_out"),
        )
        
        self.assertTrue(mock_create_dataset.called)
        self.mock_inference.infer_batch.assert_called()
        self.assertTrue(mock_evaluate_answers.called)
        self.assertEqual(len(metrics), 1)
        self.assertEqual(metrics[0][2], 0.9) # Check score

if __name__ == '__main__':
    unittest.main()
