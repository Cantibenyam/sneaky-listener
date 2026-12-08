"""Interactive launch tests: no microphone or inference activated."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meeting_notes as cli


class InteractiveLauncher(unittest.TestCase):
    def invoke(self, answers):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            with patch.object(cli, 'ROOT', Path(temp)), patch.object(cli, 'run', return_value=0) as run:
                with patch('builtins.input', side_effect=answers), contextlib.redirect_stdout(io.StringIO()):
                    result = cli.main([])
                return result, run.call_args

    def test_no_arguments_open_menu_and_exit_without_run(self):
        result, call = self.invoke(['0'])
        self.assertEqual(result, 0)
        self.assertIsNone(call)

    def test_mic_configuration_and_explicit_confirmation(self):
        result, call = self.invoke(['1', 'Проба', '', '3', '15', '2', '600', 'y'])
        self.assertEqual(result, 0)
        args = call.args[0]
        self.assertEqual((args.mode, args.title, args.mic_index, args.max_seconds), ('mic', 'Проба', 3, 15))
        self.assertEqual((args.device, args.threads, args.deadline), ('cuda', 2, 600))
        self.assertEqual(args.asr_profile, 'gigaam-v4-gpu')

    def test_default_confirmation_does_not_activate_microphone(self):
        result, call = self.invoke(['', '', '', '', '', '', '', ''])
        self.assertEqual(result, 0)
        self.assertIsNone(call)

    def test_file_path_is_one_argument_with_spaces_and_quotes(self):
        result, call = self.invoke(['2', 'Файл', '"C:\\Audio files\\запись.wav"', '', '', '', 'да'])
        self.assertEqual(result, 0)
        self.assertEqual(call.args[0].input, 'C:\\Audio files\\запись.wav')
        self.assertEqual(call.args[0].mode, 'audio')

    def test_invalid_values_are_reprompted(self):
        result, call = self.invoke(['bad', '3', '../bad', 'Текст', '', 'example.txt', '0', '4', 'nan', '1800', 'y'])
        self.assertEqual(result, 0)
        self.assertEqual(call.args[0].mode, 'text')
        self.assertEqual(call.args[0].title, 'Текст')
        self.assertEqual(call.args[0].threads, 4)

    def test_eof_and_ctrl_c_cancel_without_run(self):
        for exception in (EOFError(), KeyboardInterrupt()):
            with self.subTest(exception=type(exception).__name__):
                result, call = self.invoke([exception])
                self.assertEqual(result, 0)
                self.assertIsNone(call)

    def test_list_devices_returns_to_menu_without_run(self):
        with patch('mic_mode.input_devices', return_value=0) as devices:
            result, call = self.invoke(['4', '0'])
        self.assertEqual(result, 0)
        self.assertIsNone(call)
        devices.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
