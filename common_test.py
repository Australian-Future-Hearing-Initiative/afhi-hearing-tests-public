"""Unit tests for common.py."""

import base64
from datetime import datetime, timedelta, timezone
import io
import os
import re
import tempfile
import time
import unittest
import zipfile
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import streamlit as st
from scipy.io import wavfile as _wavfile

import common

class TestCommon(unittest.TestCase):
  """Test class for common utility functions."""

  def setUp(self):
    # Mock streamlit session state.
    if not hasattr(st, 'session_state'):
      st.session_state = {}
    # Create a mock for the audio container with components.v1.html.
    mock_container = MagicMock()
    mock_container.components = MagicMock()
    mock_container.components.v1 = MagicMock()
    mock_container.components.v1.html = MagicMock()
    st.session_state.audio_container = mock_container
    # Create standard test data used by multiple tests.
    self.text_content = 'Test content'
    self.fig, ax = plt.subplots()
    ax.plot([1, 2, 3], [1, 2, 3])
    # Use self.fig for matplotlib figures to ensure cleanup.
    self.test_files = [
        ('test.txt', self.text_content),
        ('test.png', self.fig)
    ]
    self.fig.clear()
    plt.close(self.fig)

  def test_generate_zip_bytes(self):
    """Tests the generate_zip_bytes function directly."""
    zip_data_bytes = common.generate_zip_bytes(self.test_files)
    self.assertIsInstance(zip_data_bytes, bytes)
    self.assertGreater(len(zip_data_bytes), 0)
    # Verify zip contents from bytes.
    zip_data_io = io.BytesIO(zip_data_bytes)
    with zipfile.ZipFile(zip_data_io, 'r') as zip_file:
      # Check if both files are in the zip.
      self.assertIn('test.txt', zip_file.namelist())
      self.assertIn('test.png', zip_file.namelist())
      # Verify text content.
      self.assertEqual(zip_file.read('test.txt').decode(), self.text_content)
      # Verify png file exists and is non-empty.
      self.assertGreater(zip_file.getinfo('test.png').file_size, 0)


if __name__ == '__main__':
  unittest.main()


# ---------------------------------------------------------------------------
# pytest-style tests for audio helpers
# ---------------------------------------------------------------------------

def _write_temp_wav(data, sample_rate=44100):
  '''Writes numpy data to a temporary WAV file and returns its path.'''
  handle, path = tempfile.mkstemp(suffix='.wav')
  os.close(handle)
  _wavfile.write(path, sample_rate, data)
  return path


# --- results_timestamp ---

def test_results_timestamp_has_seconds():
  '''Results names are stamped to the second, e.g. 20261025_143012.'''
  assert re.fullmatch(r'\d{8}_\d{6}', common.results_timestamp())


@pytest.fixture
def local_time_utc_plus_10(monkeypatch):
  '''Runs the test with the process's local time zone at UTC+10.'''
  monkeypatch.setenv('TZ', 'Etc/GMT-10')  # POSIX sign is inverted.
  time.tzset()
  yield
  monkeypatch.undo()
  time.tzset()


def _assert_near_utc_now(stamp: str, fmt: str):
  stamped = datetime.strptime(stamp, fmt).replace(tzinfo=timezone.utc)
  assert abs(datetime.now(timezone.utc) - stamped) < timedelta(minutes=2)


@pytest.mark.usefixtures('local_time_utc_plus_10')
def test_results_timestamp_is_utc():
  '''Names are prefixed UTC, so the stamp ignores the local time zone.'''
  _assert_near_utc_now(common.results_timestamp(), '%Y%m%d_%H%M%S')


@pytest.mark.usefixtures('local_time_utc_plus_10')
def test_results_datetime_is_utc():
  '''The "Test date/time (UTC)" header ignores the local time zone.'''
  _assert_near_utc_now(common.results_datetime(), '%Y-%m-%d %H:%M')


# --- read_wav_as_float ---

def test_read_wav_as_float_int16_normalizes():
  '''int16 WAV is normalized to float32 with values in [-1, 1].'''
  data = np.array([0, 16383, -16384, 32767], dtype=np.int16)
  path = _write_temp_wav(data)
  try:
    result, fs, orig_dtype = common.read_wav_as_float(path)
    assert fs == 44100
    assert orig_dtype == np.dtype('int16')
    assert result.dtype == np.float32
    assert np.all(result >= -1.0) and np.all(result <= 1.0)
    # 32767 / 32767 == 1.0.
    assert result[-1] == pytest.approx(1.0, abs=1e-4)
  finally:
    os.remove(path)


def test_read_wav_as_float_stereo_averages_channels():
  '''Stereo input is downmixed to mono by averaging the two channels.'''
  n = 100
  left = np.full(n, 10000, dtype=np.int16)
  right = np.full(n, 20000, dtype=np.int16)
  stereo = np.column_stack((left, right))
  path = _write_temp_wav(stereo)
  try:
    result, _, _ = common.read_wav_as_float(path)
    assert result.ndim == 1
    assert len(result) == n
    # Mean of 10000 and 20000 is 15000 → 15000 / 32767.
    assert result[0] == pytest.approx(15000.0 / 32767.0, rel=1e-3)
  finally:
    os.remove(path)


def test_read_wav_as_float_float32_passthrough():
  '''float32 WAV values are returned unchanged as float32.'''
  data = np.array([0.5, -0.5, 1.0, -1.0], dtype=np.float32)
  path = _write_temp_wav(data)
  try:
    result, _, orig_dtype = common.read_wav_as_float(path)
    assert orig_dtype == np.dtype('float32')
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, data, rtol=1e-5)
  finally:
    os.remove(path)


def test_read_wav_as_float_file_not_found():
  '''Raises FileNotFoundError for a nonexistent path.'''
  with pytest.raises(FileNotFoundError):
    common.read_wav_as_float('/nonexistent/path/audio.wav')


# --- get_active_signal_rms ---

def test_get_active_signal_rms_silent():
  '''All-zero signal returns 0.0.'''
  data = np.zeros(1000, dtype=np.float32)
  assert common.get_active_signal_rms(data) == 0.0


def test_get_active_signal_rms_constant():
  '''Constant-amplitude signal returns that amplitude as RMS.'''
  data = np.full(1000, 0.5, dtype=np.float32)
  assert common.get_active_signal_rms(data) == pytest.approx(0.5, rel=1e-5)


def test_get_active_signal_rms_sine():
  '''Sine wave RMS is close to amplitude / sqrt(2).'''
  t = np.linspace(0, 1, 44100, endpoint=False)
  amplitude = 0.8
  data = amplitude * np.sin(2 * np.pi * 440 * t)
  result = common.get_active_signal_rms(data)
  assert result == pytest.approx(amplitude / np.sqrt(2), rel=1e-2)


def test_get_active_signal_rms_trims_silence():
  '''Leading and trailing silence is excluded from the RMS calculation.'''
  silence = np.zeros(1000, dtype=np.float64)
  active = np.ones(100, dtype=np.float64)
  signal = np.concatenate([silence, active, silence])
  # With the default -40 dB threshold, only the active block (value 1.0)
  # is above threshold; its RMS must be 1.0.
  assert common.get_active_signal_rms(signal) == pytest.approx(1.0, rel=1e-5)


# --- prepend_silence ---

def test_prepend_silence_mono_length():
  '''Prepended silence adds the correct number of samples for mono data.'''
  fs = 44100
  duration_s = 0.1
  n_silence = int(fs * duration_s)
  data = np.ones(200, dtype=np.float32)
  result = common.prepend_silence(data, fs, duration_s)
  assert len(result) == 200 + n_silence


def test_prepend_silence_mono_leading_zeros():
  '''The prepended region is all zeros for mono data.'''
  fs = 44100
  duration_s = 0.05
  n_silence = int(fs * duration_s)
  data = np.ones(100, dtype=np.float32)
  result = common.prepend_silence(data, fs, duration_s)
  np.testing.assert_array_equal(result[:n_silence], 0)


def test_prepend_silence_stereo_shape():
  '''Prepended silence has the correct 2-D shape for stereo data.'''
  fs = 44100
  duration_s = 0.1
  n_silence = int(fs * duration_s)
  data = np.ones((200, 2), dtype=np.int16)
  result = common.prepend_silence(data, fs, duration_s)
  assert result.shape == (200 + n_silence, 2)
  np.testing.assert_array_equal(result[:n_silence, :], 0)


def test_prepend_silence_preserves_dtype():
  '''The output dtype matches the input dtype.'''
  data = np.array([1, 2, 3], dtype=np.int16)
  result = common.prepend_silence(data, sample_rate=44100, duration_s=0.01)
  assert result.dtype == np.int16


# --- get_scaled_vcv_data ---

def test_get_scaled_vcv_data_non_wav_raises():
  '''A non-.wav path raises ValueError before any file I/O.'''
  with pytest.raises(ValueError, match=r'\.wav'):
    common.get_scaled_vcv_data('file.mp3', target_db_spl=60.0, ref_db_spl=65.0)


def test_get_scaled_vcv_data_gain_applied():
  '''Output amplitude reflects the expected linear gain factor.'''
  fs = 44100
  # Use a mid-range amplitude so 6 dB gain does not clip.
  n = int(0.1 * fs)
  data = np.full(n, 8000, dtype=np.int16)
  path = _write_temp_wav(data, fs)
  try:
    delta_db = 6.0
    scaled, out_fs = common.get_scaled_vcv_data(
        path, target_db_spl=65.0 + delta_db, ref_db_spl=65.0
    )
    assert out_fs == fs
    gain = 10 ** (delta_db / 20.0)
    output_float = scaled.astype(np.float32) / 32767.0
    input_float = data.astype(np.float32) / 32767.0
    np.testing.assert_allclose(
        output_float,
        np.clip(input_float * gain, -1.0, 1.0),
        rtol=1e-3,
    )
  finally:
    os.remove(path)


def test_get_scaled_vcv_data_file_not_found():
  '''FileNotFoundError is re-raised for a missing WAV file.'''
  with patch('common.st'):
    with pytest.raises(FileNotFoundError):
      common.get_scaled_vcv_data(
          '/nonexistent_file.wav', target_db_spl=65.0, ref_db_spl=65.0
      )


# --- to_pcm ---

@pytest.mark.parametrize('datatype,full_scale', [
    ('int16', 32767), ('int32', 2147483647)])
def test_to_pcm_clips_instead_of_wrapping(datatype, full_scale):
  '''Values past full scale saturate rather than flipping sign.'''
  pcm = common.to_pcm(np.array([1.001, -1.001, 0.5]), datatype)
  np.testing.assert_array_equal(
      pcm[:2], [full_scale, -full_scale])


@pytest.mark.parametrize('datatype', ['float32', 'int32', 'int16'])
def test_to_pcm_matches_the_old_cast_in_range(datatype):
  '''In-range signals convert exactly as the demos' inline casts did.'''
  tone = np.random.default_rng(0).uniform(-1, 1, 1000)
  old = {'float32': tone.astype(np.float32),
         'int32': (tone * common.MAX_32_BIT_INT).astype(np.int32),
         'int16': (tone * common.MAX_16_BIT_INT).astype(np.int16)}[datatype]
  np.testing.assert_array_equal(common.to_pcm(tone, datatype), old)


def test_to_pcm_rejects_unknown_datatype():
  with pytest.raises(ValueError):
    common.to_pcm(np.zeros(3), 'int8')


# --- autoplay_wav: playback without temp files ---

def _played_samples(mock_html):
  '''Decodes the WAV embedded in the last autoplay HTML.'''
  html = mock_html.call_args[0][0]
  b64 = html.split('base64,')[1].split('"')[0]
  _, data = _wavfile.read(io.BytesIO(base64.b64decode(b64)))
  return data


@pytest.fixture(name='audio_page')
def fixture_audio_page(monkeypatch, tmp_path):
  '''Mocks the page's audio container and gives tempfile an empty dir.'''
  monkeypatch.setattr(st.session_state, 'audio_container', MagicMock(),
                      raising=False)
  monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
  with patch('common.st.components.v1.html') as mock_html:
    yield mock_html, tmp_path


def test_autoplay_wav_embeds_the_samples(audio_page):
  '''The page gets a data URI that decodes to the same samples.'''
  mock_html, _ = audio_page
  tone = (np.sin(np.linspace(0, 20, 480)) * 10000).astype(np.int16)
  stereo = np.repeat(tone[:, np.newaxis], 2, axis=1)
  common.autoplay_wav(stereo, 48000)
  np.testing.assert_array_equal(_played_samples(mock_html), stereo)


def test_play_scaled_vcv_wav_leaves_no_temp_files(audio_page):
  '''Playing a VCV stimulus writes nothing to the temp directory.'''
  mock_html, tmp_path = audio_page
  data = (np.sin(np.linspace(0, 20, 480)) * 10000).astype(np.int16)
  source = tmp_path / 'source' / 'aba.wav'
  source.parent.mkdir()
  _wavfile.write(source, 44100, data)
  common.play_scaled_vcv_wav(str(source), target_db_spl=60.0,
                             ref_db_spl=60.0)
  mock_html.assert_called_once()
  np.testing.assert_array_equal(_played_samples(mock_html), data)
  assert not list(tmp_path.glob('*.wav'))


def test_play_scaled_vcv_wav_reports_success(audio_page):
  '''It returns True once the audio is on the page.'''
  _, tmp_path = audio_page
  source = tmp_path / 'aba.wav'
  _wavfile.write(source, 44100, np.zeros(100, dtype=np.int16))
  assert common.play_scaled_vcv_wav(str(source), 60.0, 60.0) is True


def test_play_scaled_vcv_wav_reports_failure(audio_page):
  '''A file that can't be loaded plays nothing and returns False.'''
  mock_html, tmp_path = audio_page
  with patch('common.st.error'):
    played = common.play_scaled_vcv_wav(str(tmp_path / 'missing.wav'),
                                        60.0, 60.0)
  assert played is False
  mock_html.assert_not_called()


def test_next_ear_walks_the_chosen_ears_in_order():
  '''Both goes left then right; a single ear or Merged has no next ear.'''
  both = common.EarChoice.BOTH.ears
  assert common.next_ear(both, 'left') == 'right'
  assert common.next_ear(both, 'right') is None
  assert common.next_ear(common.EarChoice.RIGHT.ears, 'right') is None
  assert common.next_ear(common.EarChoice.MERGED.ears, 'both') is None


def test_ear_choices_are_both_l_r_merged():
  '''The control offers Both | L | R | Merged, with Both first.'''
  assert [c.label for c in common.EarChoice] == ['Both', 'L', 'R', 'Merged']
  assert common.EarChoice.LEFT.ears == ('left',)
  assert common.EarChoice.MERGED.ears == ('both',)


def test_ears_equal_their_strings_and_have_labels():
  '''Ear members stand in for the 'left'/'right'/'both' strings.'''
  assert common.Ear('left') is common.Ear.LEFT
  assert common.Ear.RIGHT == 'right'
  assert [e.label for e in common.Ear] == ['Left ear', 'Right ear',
                                           'Both ears']


def test_generate_audiogram_plots_only_the_tested_ear():
  '''A right-ear-only run gives one line and no left audiogram.'''
  right = {500: 20, 1000: 25, 250: 15}
  fig, left_audiogram, right_audiogram = common.generate_audiogram({}, right)
  try:
    assert left_audiogram == []
    assert right_audiogram == [(250, 15), (500, 20), (1000, 25)]
    ax = fig.axes[0]
    assert len(ax.get_lines()) == 1
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ['Right ear']
  finally:
    plt.close(fig)


def test_generate_audiogram_plots_both_ears():
  '''A two-ear run still plots both ears.'''
  fig, left_audiogram, right_audiogram = common.generate_audiogram(
      {1000: 10}, {1000: 30})
  try:
    assert left_audiogram == [(1000, 10)]
    assert right_audiogram == [(1000, 30)]
    assert len(fig.axes[0].get_lines()) == 2
  finally:
    plt.close(fig)
