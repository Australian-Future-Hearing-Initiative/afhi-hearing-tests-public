"""Unit tests for PTA response gating and false-positive handling."""

# pylint: disable=protected-access

import unittest
from unittest.mock import MagicMock, patch

import streamlit as st

import demo_pta


class _StopLoop(Exception):
  """Sentinel exception to exit infinite stimulus loops in tests."""


class TestDemoPTAResponseGating(unittest.TestCase):
  """Verifies PTA click gating, false-positive logging, and state cleanup."""

  def setUp(self):
    """Reset session state before each test."""
    st.session_state.clear()
    demo_pta.set_initial_demo_state()
    st.session_state.pta_device = 'Google Pixel Buds'

  def test_click_without_active_tone_logs_false_positive(self):
    """Clicking when pta_tone_start_time is None logs a false positive."""
    st.session_state.pta_tone_start_time = None

    accepted = demo_pta._record_pta_response('left', 1000, 50)

    self.assertFalse(accepted)
    self.assertEqual(
        st.session_state.pta_results,
        [('left', 1000, 50, 'False positive', 0.0)],
    )

  @patch('streamlit.rerun', side_effect=_StopLoop)
  @patch('streamlit.button', return_value=True)
  @patch('streamlit.columns')
  def test_click_before_first_adaptive_stimulus_does_not_crash(
      self, mock_columns, unused_button, unused_rerun
  ):
    """Clicking right after set_initial_demo_state handles None frequency."""
    mock_columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    st.session_state.pta_state = 'Running'

    with self.assertRaises(_StopLoop):
      demo_pta.adaptive_pta_next_step('left')

    self.assertEqual(
        st.session_state.pta_results,
        [('left', None, demo_pta.START_LEVEL_DB_HL, 'False positive', 0.0)],
    )

  @patch('time.monotonic')
  def test_click_during_leading_silence_logs_false_positive(
      self, mock_monotonic
  ):
    """Clicking before MIN_RESPONSE_TIME_S logs false positive and resets."""
    st.session_state.pta_tone_start_time = 100.0
    mock_monotonic.return_value = 100.0 + demo_pta.MIN_RESPONSE_TIME_S - 0.05

    accepted = demo_pta._record_pta_response('left', 1000, 40)

    self.assertFalse(accepted)
    self.assertIsNone(st.session_state.pta_tone_start_time)
    self.assertEqual(len(st.session_state.pta_results), 1)
    self.assertEqual(st.session_state.pta_results[0][3], 'False positive')
    self.assertAlmostEqual(
        st.session_state.pta_results[0][4],
        demo_pta.MIN_RESPONSE_TIME_S - 0.05,
    )

  @patch('time.monotonic')
  def test_click_at_or_after_min_response_time_logs_true(self, mock_monotonic):
    """Clicking at MIN_RESPONSE_TIME_S or later logs True and resets timer."""
    st.session_state.pta_tone_start_time = 100.0
    mock_monotonic.return_value = 100.0 + demo_pta.MIN_RESPONSE_TIME_S

    accepted = demo_pta._record_pta_response('right', 2000, 35)

    self.assertTrue(accepted)
    self.assertIsNone(st.session_state.pta_tone_start_time)
    self.assertEqual(len(st.session_state.pta_results), 1)
    ear, freq, dbhl, heard, rt_s = st.session_state.pta_results[0]
    self.assertEqual((ear, freq, dbhl, heard), ('right', 2000, 35, True))
    self.assertAlmostEqual(rt_s, demo_pta.MIN_RESPONSE_TIME_S)

  @patch('time.monotonic', return_value=201.0)
  def test_rapid_double_click_second_click_is_false_positive(
      self, unused_monotonic
  ):
    """An immediate second click after a valid hit is a false positive."""
    st.session_state.pta_tone_start_time = 200.0

    first = demo_pta._record_pta_response('left', 1000, 40)
    second = demo_pta._record_pta_response('left', 1000, 40)

    self.assertTrue(first)
    self.assertFalse(second)
    self.assertEqual(len(st.session_state.pta_results), 2)
    self.assertEqual(st.session_state.pta_results[0][3], True)
    self.assertEqual(st.session_state.pta_results[1][3], 'False positive')
    self.assertEqual(st.session_state.pta_results[1][4], 0.0)

  @patch('demo_pta.run_adaptive_pta')
  @patch('demo_pta.create_progress_bar')
  @patch('demo_pta.main_button_layout')
  @patch('demo_pta.demo_button')
  @patch('common.display_preparation')
  @patch('demo_pta.display_settings')
  @patch('demo_pta.create_intro_text')
  def test_create_main_demo_preserves_tone_start_time(
      self, unused_intro, unused_settings, unused_prep, unused_demo_btn,
      unused_main_layout, unused_progress, mock_run_adaptive
  ):
    """Running create_main_demo does not clear pta_tone_start_time."""
    st.session_state.pta_state = 'Running'
    st.session_state.pta_tone_start_time = 123.45

    def check_start_time():
      self.assertEqual(st.session_state.pta_tone_start_time, 123.45)

    mock_run_adaptive.side_effect = check_start_time

    demo_pta.create_main_demo()
    mock_run_adaptive.assert_called_once()

  @patch('demo_pta._update_progress_bars')
  @patch('demo_pta.play_pulsed_tone')
  @patch('time.monotonic', return_value=500.0)
  @patch('time.sleep')
  @patch('pta_algorithms.HybridSelector')
  @patch('streamlit.button', return_value=False)
  @patch('streamlit.columns')
  def test_adaptive_timeout_resets_tone_start_time_before_next_wait(
      self, mock_columns, unused_button, mock_selector_cls, mock_sleep,
      unused_monotonic, unused_play, unused_progress
  ):
    """After RESPONSE_WINDOW_S expires, pta_tone_start_time is None in wait."""
    mock_columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    mock_selector = mock_selector_cls.return_value
    mock_selector.next_stimulus.return_value = (1000, 40)

    sleep_calls = 0

    def sleep_side_effect(unused_duration):
      nonlocal sleep_calls
      sleep_calls += 1
      if sleep_calls == 3:
        # Entering the second wait period; previous tone timer must be cleared.
        self.assertIsNone(st.session_state.pta_tone_start_time)
        raise _StopLoop

    mock_sleep.side_effect = sleep_side_effect

    with self.assertRaises(_StopLoop):
      demo_pta.adaptive_pta_next_step('left')

    self.assertEqual(len(st.session_state.pta_results), 1)
    self.assertEqual(st.session_state.pta_results[0], ('left', 1000, 40, False,
                                                       4.0))

  @patch('demo_pta.play_pulsed_tone')
  @patch('time.monotonic', return_value=600.0)
  @patch('time.sleep')
  @patch('streamlit.rerun')
  @patch('streamlit.button', return_value=True)
  @patch('streamlit.columns')
  def test_hughson_westlake_false_positive_keeps_level_and_timeout_resets(
      self, mock_columns, unused_button, mock_rerun, mock_sleep,
      unused_monotonic, unused_play
  ):
    """False positive in HW does not lower dB HL and timeout clears timer."""
    mock_columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    st.session_state.pta_current_db_hl = 50
    st.session_state.pta_tone_start_time = None

    sleep_calls = 0

    def sleep_side_effect(unused_duration):
      nonlocal sleep_calls
      sleep_calls += 1
      if sleep_calls == 3:
        self.assertIsNone(st.session_state.pta_tone_start_time)
        raise _StopLoop

    mock_sleep.side_effect = sleep_side_effect

    with self.assertRaises(_StopLoop):
      demo_pta.hughson_westlake_next_step(1000, 'left')

    mock_rerun.assert_not_called()
    self.assertEqual(st.session_state.pta_results[0],
                     ('left', 1000, 50, 'False positive', 0.0))
    self.assertEqual(st.session_state.pta_results[1],
                     ('left', 1000, 50, False, 4.0))
    # Increased from 50 by 5 after timeout, not decreased by 10 on false pos.
    self.assertEqual(st.session_state.pta_current_db_hl, 55)

  @patch('demo_pta.hughson_westlake_next_step')
  @patch('audiogram.get_threshold', return_value=None)
  def test_run_hughson_westlake_filters_false_positives_from_threshold(
      self, mock_get_threshold, mock_next_step
  ):
    """False positives are excluded before calling audiogram.get_threshold."""
    st.session_state.pta_results = [
        ('left', 1000, 50, True, 0.8),
        ('left', 1000, 40, 'False positive', 0.0),
        ('left', 1000, 40, False, 4.0),
    ]

    demo_pta.run_hughson_westlake()

    mock_get_threshold.assert_called_once_with(
        [(50, True), (40, False)],
        min_level=demo_pta.MIN_LEVEL_DB_HL,
        max_level=demo_pta.MAX_LEVEL_DB_HL,
    )
    mock_next_step.assert_called_once_with(1000, 'left')

  @patch('time.sleep', side_effect=_StopLoop)
  @patch('pta_algorithms.HybridSelector')
  @patch('streamlit.button', return_value=False)
  @patch('streamlit.columns')
  def test_adaptive_loop_clears_stale_tone_start_time(
      self, mock_columns, unused_button, mock_selector_cls, unused_sleep
  ):
    """Stale pta_tone_start_time is cleared before selection and wait."""
    mock_columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    st.session_state.pta_tone_start_time = 999.0
    observed_in_selector = []

    def next_stimulus_side_effect(**unused_kwargs):
      observed_in_selector.append(st.session_state.pta_tone_start_time)
      return (1000, 40)

    mock_selector = mock_selector_cls.return_value
    mock_selector.next_stimulus.side_effect = next_stimulus_side_effect

    with self.assertRaises(_StopLoop):
      demo_pta.adaptive_pta_next_step('left')

    self.assertEqual(observed_in_selector, [None])
    self.assertIsNone(st.session_state.pta_tone_start_time)

  @patch('time.sleep')
  @patch('streamlit.button', return_value=False)
  @patch('streamlit.columns')
  def test_hughson_westlake_loop_clears_stale_tone_start_time(
      self, mock_columns, unused_button, mock_sleep
  ):
    """Stale pta_tone_start_time is cleared at top of HW loop before wait."""
    mock_columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    st.session_state.pta_tone_start_time = 999.0

    def sleep_side_effect(unused_duration):
      self.assertIsNone(st.session_state.pta_tone_start_time)
      raise _StopLoop

    mock_sleep.side_effect = sleep_side_effect

    with self.assertRaises(_StopLoop):
      demo_pta.hughson_westlake_next_step(1000, 'left')

  @patch('streamlit.button', return_value=False)
  @patch('streamlit.columns')
  @patch('streamlit.write')
  def test_demo_buttons_disabled_only_while_running(
      self, unused_write, mock_columns, mock_button
  ):
    """Demo tone buttons are disabled only while the test is Running."""
    mock_columns.return_value = (MagicMock(), MagicMock(), MagicMock())

    for state, expected_disabled in [
        ('Initial', False),
        ('Running', True),
        ('Paused', False),
        ('Completed', False),
    ]:
      with self.subTest(pta_state=state):
        mock_button.reset_mock()
        st.session_state.pta_state = state
        demo_pta.demo_button()
        self.assertEqual(mock_button.call_count, 2)
        for call in mock_button.call_args_list:
          self.assertEqual(call.kwargs.get('disabled'), expected_disabled)


if __name__ == '__main__':
  unittest.main()
