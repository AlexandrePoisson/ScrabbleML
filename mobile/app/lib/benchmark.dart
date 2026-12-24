// Times the engine on the phone.

import 'dart:convert';

import 'package:flutter/services.dart';

import 'engine.dart';
import 'engines.dart';
import 'settings.dart';

/// Runs the 34 reference positions (assets/best_moves.json) and returns a
/// summary to display.
Future<String> runBenchmark() async {
  final cases = (jsonDecode(await rootBundle.loadString('assets/best_moves.json'))['cases'] as List)
      .cast<Map<String, dynamic>>();
  final times = <double>[];
  var ok = 0;
  for (final c in cases) {
    final d = DictChoice(c['dict'] as String, 'assets/${c['dict']}.dawg', c['lang'] as String);
    final engine = await engineFor(d);
    const reps = 5;
    EngineResult? res;
    final sw = Stopwatch()..start();
    for (var i = 0; i < reps; i++) {
      res = engine.bestMoves(c['board'] as String, c['rack'] as String, limit: 1, bingoBonus: 0);
    }
    sw.stop();
    if (c['dict'] == 'fr_ods8') times.add(sw.elapsedMicroseconds / reps / 1000);
    final py = c['python_best'] as Map<String, dynamic>?;
    final best = res!.moves.isEmpty ? null : res.moves.first.score;
    if (py == null || (best != null && best >= (py['score'] as int))) ok++;
    await Future<void>.delayed(Duration.zero); // keep the UI responsive
  }
  times.sort();
  final mean = times.reduce((a, b) => a + b) / times.length;
  return '${cases.length} positions, $ok/${cases.length} au moins aussi bonnes que Python\n'
      'ODS8 : moyenne ${mean.toStringAsFixed(2)} ms, médiane ${times[times.length ~/ 2].toStringAsFixed(2)} ms, '
      'max ${times.last.toStringAsFixed(2)} ms';
}
