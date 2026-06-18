from voxtream.benchmark import BenchmarkRow, summarize_rows


def test_summarize_rows_handles_empty_input():
    summary = summarize_rows([])

    assert summary["runs"] == 0
    assert summary["rtf_mean"] == 0.0
    assert summary["first_packet_latency_ms_mean"] == 0.0


def test_summarize_rows_reports_latency_and_rtf_statistics():
    rows = [
        BenchmarkRow(
            index=0,
            prompt_audio="a.wav",
            text_chars=10,
            frames=2,
            audio_seconds=0.16,
            first_packet_latency_ms=100.0,
            total_generation_ms=80.0,
            rtf=0.5,
            mean_frame_generation_ms=20.0,
        ),
        BenchmarkRow(
            index=1,
            prompt_audio="b.wav",
            text_chars=20,
            frames=4,
            audio_seconds=0.32,
            first_packet_latency_ms=200.0,
            total_generation_ms=320.0,
            rtf=1.0,
            mean_frame_generation_ms=40.0,
        ),
    ]

    summary = summarize_rows(rows)

    assert summary["runs"] == 2.0
    assert summary["first_packet_latency_ms_mean"] == 150.0
    assert summary["first_packet_latency_ms_p50"] == 150.0
    assert summary["rtf_mean"] == 0.75
    assert summary["total_generation_ms_mean"] == 200.0
    assert summary["audio_seconds_total"] == 0.48
