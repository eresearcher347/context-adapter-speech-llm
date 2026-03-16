
import unittest
import unittest.mock
import sys
import os

# Ensure project root is in path
sys.path.append(os.getcwd())

# Mock truecase before importing data.text_proc because it runs code on import
# We can't rely on sys.modules if other tests already imported it
# mock_truecase = unittest.mock.MagicMock()
# mock_truecase.get_true_case.side_effect = lambda x: x.lower().capitalize() # Simple mock behavior
# sys.modules["truecase"] = mock_truecase

from data import text_proc

class TestTextProc(unittest.TestCase):

    def setUp(self):
        # Patch truecase used in text_proc
        self.patcher = unittest.mock.patch('data.text_proc.truecase')
        self.mock_truecase = self.patcher.start()
        # Mock get_true_case to return capitalized text
        self.mock_truecase.get_true_case.side_effect = lambda x: x.lower().capitalize()

    def tearDown(self):
        self.patcher.stop()

    def test_format_asr_text_basic(self):
        # Basic replacement
        input_text = "HELLO WORLD <PERIOD>"
        expected = "Hello world ."
        # Note: truecase mock behavior is lower().capitalize(), so "HELLO WORLD ." -> "hello world ." -> "Hello world ."
        self.assertEqual(text_proc.format_asr_text(input_text), expected)

    def test_format_asr_text_punctuation(self):
        input_text = "HELLO <COMMA> WORLD <QUESTIONMARK>"
        expected = "Hello , world ?"
        self.assertEqual(text_proc.format_asr_text(input_text), expected)

    def test_format_asr_text_garbage(self):
        input_text = "HELLO <SIL> WORLD"
        with self.assertRaises(text_proc.FormatASRError):
            text_proc.format_asr_text(input_text)
            
    def test_format_asr_text_empty(self):
        # Assuming empty string raises error based on code
        input_text = "   "
        with self.assertRaises(text_proc.FormatASRError):
            text_proc.format_asr_text(input_text)

    def test_format_message_history(self):
        messages = {
            "role": ["user", "assistant", "system"],
            "content": ["Hello", "Hi there", "Be helpful"]
        }
        roles = {"user": "User", "assistant": "Assistant"}
        
        expected = [
            {"role": "User", "content": "Hello"},
            {"role": "Assistant", "content": "Hi there"}
        ]
        
        result = text_proc.format_message_history(messages, roles)
        self.assertEqual(result, expected)

if __name__ == '__main__':
    unittest.main()
