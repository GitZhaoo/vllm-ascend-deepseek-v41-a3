import queue
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys
from pathlib import Path
_HERE = Path(__file__).resolve().parents[3] / "scripts" / "bf16" / "compat"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import idle_wave


def _make_case(window_ms, gap_ms=0):
    class Core:
        has_coordinator = True
        engines_running = pending_pause = False
        eep_scaling_state = batch_queue = None
        engine_index = 0
        native = 0
        scheduler = NS(pause_state=0, get_request_counts=lambda: (0, 1))
        def is_running(self): return True
        def has_work(self): return self.engines_running or bool(self.batch_queue)
        def _process_input_queue(self):
            self.native += 1
            self.engines_running = True
        def _handle_client_request(self, kind, data): self.events.append(kind)
    mod = NS(DPEngineCoreProc=Core, PauseState=NS(UNPAUSED=0),
                  EngineCoreRequestType=NS(ADD='add', START_DP_WAVE='wave'))
    c = Core()
    c.events = []
    c.input_queue = queue.Queue()
    idle_wave.patch_core(mod, window_ms, gap_ms)
    return mod, c


class TestWave(unittest.TestCase):
    def setUp(self):
        self.mod, self.c = _make_case(40)

    def test_control(self):
        for kind in ('wave', 'add', 'abort', 'add'):
            self.c.input_queue.put((kind, None))
        self.c._process_input_queue()
        self.assertEqual(self.c.events, ['wave', 'add', 'abort'])
        self.assertEqual(self.c.input_queue.qsize(), 1)
        self.c._process_input_queue()
        self.assertEqual(self.c.native, 2)
        self.assertEqual(self.c.input_queue.qsize(), 1)

    def test_deadline(self):
        for _ in range(3): self.c.input_queue.put(('add', None))
        with patch.object(idle_wave.time, 'monotonic', side_effect=[0, .01, .03, .041, .042]):
            self.c._process_input_queue()
        self.assertEqual(self.c.events, ['add', 'add'])

    def test_bypass(self):
        for attr, value in [('batch_queue', [1]), ('pending_pause', True), ('has_coordinator', False),
                            ('engines_running', True), ('eep_scaling_state', 1), ('is_running', lambda: False)]:
            self.c.engines_running = False
            setattr(self.c, attr, value)
            with patch.object(self.c.input_queue, 'get', side_effect=AssertionError):
                self.c._process_input_queue()
            delattr(self.c, attr)

    def test_timeout(self):
        with patch.object(self.c.input_queue, 'get', side_effect=queue.Empty) as get:
            self.c._process_input_queue()
            self.assertTrue(0 < get.call_args.kwargs['timeout'] <= .04)

    def test_bounds(self):
        for v in (0, -1, 61, True):
            with self.assertRaises(ValueError): idle_wave.patch_core(self.mod, v)
        with self.assertRaises(RuntimeError): idle_wave.patch_core(self.mod, 40)


    def test_gap_early_exit(self):
        mod, c = _make_case(40, 8)
        started = idle_wave.time.monotonic()
        c._process_input_queue()
        elapsed_ms = (idle_wave.time.monotonic() - started) * 1000
        self.assertTrue(3 <= elapsed_ms < 30, ('elapsed', elapsed_ms))
        self.assertEqual(c.events, [])

    def test_gap_extends_on_add_until_cap(self):
        import threading
        import time
        mod, c = _make_case(30, 10)
        stop = idle_wave.time.monotonic() + 0.05
        def feeder():
            while idle_wave.time.monotonic() < stop:
                c.input_queue.put(('add', None))
                time.sleep(0.004)
        feeder_thread = threading.Thread(target=feeder)
        feeder_thread.start()
        started = idle_wave.time.monotonic()
        c._process_input_queue()
        elapsed_ms = (idle_wave.time.monotonic() - started) * 1000
        feeder_thread.join()
        self.assertTrue(elapsed_ms >= 18, ('too_eary', elapsed_ms))
        self.assertTrue(elapsed_ms < 55, ('cap_not_enforced', elapsed_ms))
        self.assertTrue(len(c.events) >= 2, c.events)
        self.assertTrue(len(c.events) <= 12, c.events)
        self.assertEqual(c.events, ['add'] * len(c.events))

    def test_gap_bounds(self):
        mod, c = _make_case(40, 0)
        for v in (-1, 41, True):
            with self.assertRaises(ValueError): idle_wave.patch_core(mod, 40, v)


if __name__ == '__main__': unittest.main()
