"""Fixed-duration segmentation and sample boundaries."""
import numpy as np

def create_segmented_waveform_view( waveform_array, segment_samples ):
    """
    Create a non-overlapping segment-level view of a
    two-dimensional recording waveform array.

    The operation must not create a physical copy
    of the original waveform data.
    """
    if waveform_array.ndim != 2:
        raise ValueError('Expected a two-dimensional waveform array.')
    if segment_samples <= 0:
        raise ValueError('Segment length must be positive.')
    n_recordings, recording_samples = ( waveform_array.shape )
    if n_recordings == 0:
        raise ValueError('The waveform array contains no recordings.')
    if recording_samples % segment_samples != 0:
        raise ValueError('Recording length is not divisible by the segment length.')
    if not waveform_array.flags.c_contiguous:
        raise ValueError('The waveform array must be C-contiguous.')
    segments_per_recording = ( recording_samples // segment_samples )
    segmented_view = waveform_array.reshape(n_recordings * segments_per_recording, segment_samples)
    if not np.shares_memory(waveform_array, segmented_view):
        raise RuntimeError('Segmentation unexpectedly duplicated the waveform data.')
    return segmented_view

def calculate_segment_boundaries( segment_index, segment_samples, sample_rate ):
    """
    Calculate the inclusive start and exclusive end
    boundaries of a non-overlapping audio segment.
    """
    if segment_index < 0:
        raise ValueError('Segment index must be nonnegative.')
    if segment_samples <= 0 or sample_rate <= 0:
        raise ValueError('Segment length and sampling rate must be positive.')
    start_sample = ( segment_index * segment_samples )
    end_sample = ( start_sample + segment_samples )
    return { "start_sample": start_sample, "end_sample": end_sample,
        "start_time_seconds": start_sample / sample_rate, "end_time_seconds": end_sample / sample_rate }

def calculate_recording_padding_in_segment( start_sample, end_sample, recording_samples,
    recording_padding_samples ):
    """
    Calculate the number of artificially appended
    recording-level padding samples within a segment.
    """
    if not 0 <= start_sample < end_sample <= recording_samples:
        raise ValueError('Invalid segment boundaries.')
    if not 0 <= recording_padding_samples <= recording_samples:
        raise ValueError('Invalid recording-level padding count.')
    padding_start_sample = ( recording_samples - recording_padding_samples )
    return max(0, min(end_sample, recording_samples) - max(start_sample, padding_start_sample))
