import unittest
from translation import translation_chunks, translate_text


class TranslationTests(unittest.TestCase):
    def test_chunking_preserves_all_text_including_long_lines(self):
        source = ('会议。 café mañana amanhã\n' * 100) + 'x' * 2000
        chunks = translation_chunks(source)
        self.assertEqual(''.join(chunks), source)
        self.assertTrue(all(len(chunk) <= 600 for chunk in chunks))

    def test_translates_every_chunk_without_summary_prompt(self):
        prompts, progress = [], []
        def request(prompt):
            prompts.append(prompt)
            return '译文'
        result = translate_text('x' * 1250, '中文', request,
                                progress=lambda *args: progress.append(args))
        self.assertEqual(result, '译文\n\n译文\n\n译文')
        self.assertEqual(progress[-1], ('译文', 3, 3))
        self.assertIn('Simplified Chinese', prompts[0])
        self.assertIn('do not summarize', prompts[0])

    def test_cancel_stops_before_next_request(self):
        completed = []
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            translate_text('a' * 2000, 'Português', lambda _: 'tradução',
                           cancelled=lambda: bool(completed),
                           progress=lambda *args: completed.append(args))
        self.assertEqual(len(completed), 1)

    def test_empty_response_is_failure(self):
        with self.assertRaisesRegex(RuntimeError, 'no translation'):
            translate_text('hello', 'Español', lambda _: '')


class MultilingualRoutingTests(unittest.TestCase):
    def test_presets_defaults_and_detection(self):
        import main
        settings = main.default_realtime_settings()
        app = main.MeetingRecorderApp.__new__(main.MeetingRecorderApp)
        app.realtime_settings = settings
        for language in ('es', 'pt', 'auto'):
            self.assertEqual(app.realtime_whisper_language(language), None if language == 'auto' else language)
            self.assertFalse(settings['languages'][language]['simplify_chinese'])
            self.assertFalse(settings['languages'][language]['initial_prompt'])
            for preset in main.whisper_presets(language):
                self.assertNotIn('.en', preset['model_name'])
                self.assertNotIn(preset.get('engine'), ('zipformer', 'paraformer', 'sensevoice'))
        self.assertEqual(settings['languages']['es']['model_dir'], settings['languages']['zh']['model_dir'])

    def test_translation_uses_own_system_prompt_and_rejects_truncation(self):
        import io
        import json
        from unittest.mock import patch
        import main
        app = main.MeetingRecorderApp.__new__(main.MeetingRecorderApp)
        settings = {'llm_server_managed': False}
        app.realtime_settings = settings
        def response(reason):
            return io.BytesIO(json.dumps({'choices': [{'message': {'content': 'Olá'},
                                                       'finish_reason': reason}]}).encode())
        with patch('urllib.request.urlopen', return_value=response('stop')) as network:
            result = app.call_local_llm_summary('http://localhost:8080/v1/chat/completions',
                'test', 'Translate hello', 0.2, 5, 100, settings=settings,
                system_prompt='You are a translator.')
            payload = json.loads(network.call_args.args[0].data)
            self.assertEqual(payload['messages'][0]['content'], 'You are a translator.')
            self.assertEqual(result, 'Olá')
        with patch('urllib.request.urlopen', return_value=response('length')):
            with self.assertRaisesRegex(RuntimeError, 'exceeded'):
                app.call_local_llm_summary('http://localhost:8080/v1/chat/completions',
                    'test', 'Translate hello', 0.2, 5, 100, settings=settings,
                    system_prompt='You are a translator.')

    def test_offline_panel_translation_and_new_language_settings(self):
        import os
        import tempfile
        import time
        import tkinter as tk
        from unittest.mock import patch
        import main
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,
                {'ATR_DATA_DIR': directory, 'ATR_DISABLE_AUTO_SETUP': '1'}):
            root = tk.Tk()
            root.withdraw()
            try:
                app = main.MeetingRecorderApp(root)
                app.ui_dispatcher.start()
                app.show_main_tab('offline')
                panel = app.offline_window
                for language in ('es', 'pt', 'auto'):
                    panel.language_var.set(language)
                    panel.apply_language_defaults()
                    config = panel.current_config()
                    self.assertEqual(config['whisper_language'], None if language == 'auto' else language)
                    self.assertEqual(config['engine'], 'whisper')
                values = app.system_settings_window.collect_values()['languages']
                self.assertIn('pt', values)
                self.assertEqual(values['auto']['language'], '')
                panel.text.insert('1.0', 'The meeting is on Friday.')
                panel.translation_target.set('Español')
                with patch.object(app, 'call_local_llm_summary', return_value='La reunión es el viernes.'):
                    panel.translate_transcript()
                    deadline = time.monotonic() + 3
                    while panel.translation_running and time.monotonic() < deadline:
                        root.update()
                        time.sleep(.02)
                self.assertFalse(panel.translation_running)
                self.assertEqual(panel.translation_text.get('1.0', 'end').strip(), 'La reunión es el viernes.')
                self.assertEqual(panel.text.get('1.0', 'end').strip(), 'The meeting is on Friday.')
            finally:
                app.ui_dispatcher.stop()
                for callback in root.tk.call('after', 'info'):
                    root.after_cancel(callback)
                try:
                    root.destroy()
                except tk.TclError:
                    pass

    def test_live_translation_keeps_recording_text_updates_and_uses_snapshot(self):
        import tempfile
        import threading
        import time
        import tkinter as tk
        from pathlib import Path
        from unittest.mock import Mock, patch
        import main
        from ui_dispatch import UiDispatcher
        root = tk.Tk()
        root.withdraw()
        app = Mock()
        app.shutting_down = False
        app.t.side_effect = lambda key: key
        app.session.file_stem = 'meeting_example'
        app.realtime_settings = main.default_realtime_settings()
        app.ui_dispatcher = UiDispatcher(root)
        app.ui_dispatcher.start()
        started, release = threading.Event(), threading.Event()
        def request(*args, **kwargs):
            started.set()
            release.wait(2)
            return 'La reunión es el viernes.'
        app.call_local_llm_summary.side_effect = request
        panel = main.TranscriptWindow(root, app)
        try:
            panel.set_text('The meeting is on Friday.')
            panel.translation_target.set('Español')
            panel.translate_transcript()
            self.assertTrue(started.wait(1))
            panel.set_text('The meeting is on Friday. New live words.')
            release.set()
            deadline = time.monotonic() + 3
            while panel.translation_running and time.monotonic() < deadline:
                root.update()
                time.sleep(.02)
            self.assertFalse(panel.translation_running)
            prompt = app.call_local_llm_summary.call_args.args[2]
            self.assertIn('The meeting is on Friday.', prompt)
            self.assertNotIn('New live words', prompt)
            self.assertIn('New live words', panel.text.get('1.0', 'end'))
            self.assertEqual(panel.translation_text.get('1.0', 'end').strip(), 'La reunión es el viernes.')
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'translation.txt'
                with patch.object(main.filedialog, 'asksaveasfilename', return_value=str(path)) as dialog:
                    panel.save_translation()
                self.assertEqual(path.read_text(encoding="utf-8"), 'La reunión es el viernes.')
                self.assertEqual(dialog.call_args.kwargs['initialfile'], 'meeting_example_translation.txt')
            # Automatic mode translates each newly appended portion only once.
            app.transcript_without_existing_minutes.side_effect = lambda value: value
            app.call_local_llm_summary.side_effect = None
            app.call_local_llm_summary.return_value = 'Traducción.'
            panel.set_text('First sentence.')
            panel.auto_translate_var.set(True)
            panel.toggle_auto_translation()
            def wait_caught_up():
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    root.update()
                    if panel.auto_translation_committed == panel.auto_translation_source:
                        return
                    time.sleep(.02)
                self.fail('Auto translation did not catch up')
            wait_caught_up()
            app.call_local_llm_summary.reset_mock()
            panel.set_text('First sentence. Second sentence.')
            wait_caught_up()
            self.assertEqual(app.call_local_llm_summary.call_count, 1)
            incremental_prompt = app.call_local_llm_summary.call_args.args[2]
            self.assertIn('Second sentence.', incremental_prompt)
            self.assertNotIn('First sentence.', incremental_prompt)
            # Repeated UI refreshes do not duplicate translations.
            panel.set_text('First sentence. Second sentence.')
            root.update()
            self.assertEqual(app.call_local_llm_summary.call_count, 1)
            # Changing target regenerates the full transcript rather than mixing languages.
            panel.translation_target.set('Português')
            wait_caught_up()
            self.assertIn('Portuguese', app.call_local_llm_summary.call_args.args[2])
            self.assertIn('First sentence.', app.call_local_llm_summary.call_args.args[2])
            self.assertEqual(panel.translation_text.get('1.0', 'end').strip(), 'Traducción.')
            panel.cancel_translation()
            self.assertFalse(panel.auto_translate_var.get())
            panel.close()
            self.assertTrue(panel.closed)
            self.assertTrue(panel.translation_cancel.is_set())
        finally:
            release.set()
            app.ui_dispatcher.stop()
            for callback in root.tk.call('after', 'info'):
                root.after_cancel(callback)
            try:
                root.destroy()
            except tk.TclError:
                pass
