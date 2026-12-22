// Measurement-only logging. Off by default; enable with
// `--dart-define=PICQUERY_PERF_LOG=true`. Lines go to logcat with a
// `PQPERF` prefix. It never changes app behavior.

const bool kPerfLog = bool.fromEnvironment('PICQUERY_PERF_LOG');

void perfLog(String message) {
  if (kPerfLog) {
    // ignore: avoid_print
    print('PQPERF $message');
  }
}
