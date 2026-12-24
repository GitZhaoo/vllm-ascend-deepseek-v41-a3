"""Opt-in DP idle-wave experiment. Never delay a running decode iteration."""
import logging
import queue
import time
from functools import wraps

LOG = logging.getLogger(__name__)


def patch_core(module, window_ms, gap_ms=0):
    if type(window_ms) is not int or not 1 <= window_ms <= 60:
        raise ValueError('idle window must be an integer in 1..60 ms')
    if type(gap_ms) is not int or not 0 <= gap_ms <= window_ms:
        raise ValueError('idle gap must be an integer in 0..window_ms ms')
    cls = module.DPEngineCoreProc
    original = cls._process_input_queue
    if getattr(original, '_idle_wave', False):
        raise RuntimeError('duplicate idle wave patch')

    @wraps(original)
    def process(self):
        # Preserve the native blocking get, wave notification, and abort handling.
        if self.engines_running or not self.has_coordinator or self.has_work():
            return original(self)
        original(self)
        if (not self.engines_running or not self.is_running() or self.pending_pause
                or self.eep_scaling_state is not None or self.batch_queue
                or self.scheduler.pause_state != module.PauseState.UNPAUSED):
            return
        started = time.monotonic()
        hard_deadline = started + window_ms / 1000
        quiet_deadline = (started + gap_ms / 1000) if gap_ms > 0 else hard_deadline
        before = self.scheduler.get_request_counts()
        while self.is_running() and self.engines_running:
            left = min(hard_deadline, quiet_deadline) - time.monotonic()
            if left <= 0:
                break
            try:
                kind, data = self.input_queue.get(timeout=left)
            except queue.Empty:
                break
            self._handle_client_request(kind, data)
            if kind not in (module.EngineCoreRequestType.ADD, module.EngineCoreRequestType.START_DP_WAVE):
                break
            if gap_ms > 0 and kind == module.EngineCoreRequestType.ADD:
                quiet_deadline = min(hard_deadline, time.monotonic() + gap_ms / 1000)
        LOG.warning('idle_wave dp=%s window_ms=%s gap_ms=%s elapsed_ms=%.2f counts=%s->%s',
                    self.engine_index, window_ms, gap_ms, (time.monotonic()-started)*1000,
                    before, self.scheduler.get_request_counts())


    process._idle_wave = True
    cls._process_input_queue = process
