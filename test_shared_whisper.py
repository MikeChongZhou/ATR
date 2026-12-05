import queue
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from translation import whisper_translation_unavailable
from transcriber_worker import run_transcriber_process


class SharedWhisperTests(unittest.TestCase):
    def run_jobs(self, multilingual=True, translation_failure=False, enabled=True):
        inputs, outputs = queue.Queue(), queue.Queue()
        for index in range(2):
            inputs.put(dict(audio=np.zeros(16000, np.float32), job_id=index,
                            translation_generation=7 if enabled else None))
        inputs.put(None)
        model = Mock()
        model.model.is_multilingual = multilingual
        def transcribe(audio, **options):
            if options.get('task') == 'translate' and translation_failure:
                raise RuntimeError('translation failed')
            text = 'English translation' if options.get('task') == 'translate' else '原文'
            return iter([SimpleNamespace(text=text)]), SimpleNamespace(language='zh')
        model.transcribe.side_effect = transcribe
        config = dict(model_path='small', device='cpu', compute_type='int8', cpu_threads=2,
                      num_workers=1, language='zh', initial_prompt='请使用中文输出')
        with patch('faster_whisper.WhisperModel', return_value=model) as constructor:
            run_transcriber_process(inputs, outputs, config)
        self.assertEqual(constructor.call_count, 1)  # One loaded instance for both tasks.
        results = []
        while not outputs.empty():
            results.append(outputs.get_nowait())
        return model, results

    def test_shared_instance_performs_both_tasks_and_removes_chinese_prompt(self):
        model, results = self.run_jobs()
        self.assertEqual([r['kind'] for r in results], ['realtime', 'translation', 'realtime', 'translation', 'done'])
        calls = model.transcribe.call_args_list
        self.assertEqual(len(calls), 4)
        self.assertIn('initial_prompt', calls[0].kwargs)
        self.assertEqual(calls[1].kwargs['task'], 'translate')
        self.assertNotIn('initial_prompt', calls[1].kwargs)
        self.assertEqual(results[1]['translation_generation'], 7)

    def test_disabled_does_not_add_inference(self):
        model, results = self.run_jobs(enabled=False)
        self.assertEqual(model.transcribe.call_count, 2)
        self.assertEqual([r['kind'] for r in results], ['realtime', 'realtime', 'done'])

    def test_translation_failure_does_not_drop_original_or_next_job(self):
        _, results = self.run_jobs(translation_failure=True)
        self.assertEqual(sum(r['kind'] == 'realtime' for r in results), 2)
        self.assertEqual(sum(r['kind'] == 'translation_error' for r in results), 2)

    def test_english_only_worker_rejects_translation_but_keeps_transcription(self):
        model, results = self.run_jobs(multilingual=False)
        self.assertEqual(model.transcribe.call_count, 2)
        self.assertEqual(results[0]['kind'], 'realtime')
        self.assertEqual(results[1]['kind'], 'translation_error')

    def test_supported_models_validation(self):
        for name in ('small', 'medium', 'large-v3'):
            self.assertFalse(whisper_translation_unavailable({'model_name': name}))
        for name in ('small.en', 'distil-small.en', 'turbo', 'zipformer-small-zh-en', 'sensevoice-small-int8'):
            self.assertTrue(whisper_translation_unavailable({'model_name': name}))

    def test_ui_backend_switch_limits_target_and_rejects_stale_results(self):
        import tkinter as tk
        import main
        root = tk.Tk()
        root.withdraw()
        app = Mock()
        app.realtime_settings = main.default_realtime_settings()
        app.t.side_effect = lambda key: key
        app.transcript_without_existing_minutes.side_effect = lambda value: value
        app.session = SimpleNamespace(realtime_settings=app.realtime_settings,
                                      transcription_language='zh', whisper_translation_generation=None)
        panel = main.TranscriptWindow(root, app)
        try:
            panel.translation_backend.set('Reuse Whisper / 复用转录模型')
            panel.translation_backend_changed()
            self.assertEqual(tuple(panel.translation_target_combo['values']), ('English',))
            self.assertEqual(panel.translation_target.get(), 'English')
            panel.auto_translate_var.set(True)
            panel.toggle_auto_translation()
            generation = panel.auto_translation_generation
            self.assertEqual(app.session.whisper_translation_generation, generation)
            with patch.object(app, 'call_local_llm_summary') as llm:
                panel.receive_whisper_translation(app.session, dict(kind='translation', text='Hello', translation_generation=generation))
                panel.receive_whisper_translation(app.session, dict(kind='translation', text='Stale', translation_generation=generation-1))
                llm.assert_not_called()
            self.assertEqual(panel.translation_text.get('1.0', 'end').strip(), 'Hello')
            panel.cancel_translation()
            self.assertIsNone(app.session.whisper_translation_generation)
            panel.translation_backend.set('Independent model / 独立模型')
            panel.translation_backend_changed()
            self.assertEqual(len(panel.translation_target_combo['values']), 4)
            app.session.transcription_language = 'en'  # default .en model cannot translate
            panel.translation_backend.set('Reuse Whisper / 复用转录模型')
            panel.translation_backend_changed()
            panel.auto_translate_var.set(True)
            panel.toggle_auto_translation()
            self.assertFalse(panel.auto_translate_var.get())
            self.assertIsNone(app.session.whisper_translation_generation)
        finally:
            panel.close()
            for callback in root.tk.call('after', 'info'):
                root.after_cancel(callback)
            try:
                root.destroy()
            except tk.TclError:
                pass
