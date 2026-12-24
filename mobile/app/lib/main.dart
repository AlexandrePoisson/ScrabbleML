// ScrabbleML test app: type a board and a rack, get the best moves from the
// Rust engine, and time it on the phone.

import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'dictionary_page.dart';
import 'engine.dart';
import 'rack_camera_page.dart';
import 'scan_page.dart';
import 'training_page.dart';

void main() => runApp(const ScrabbleApp());

class ScrabbleApp extends StatelessWidget {
  const ScrabbleApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'ScrabbleML',
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: Colors.green)),
      home: const HomePage(),
    );
  }
}

const int boardSize = 15;

/// Same layout as src/scrabble/board.py: T = triple word, D = double word,
/// t = triple letter, d = double letter.
const List<String> premiumLayout = [
  'T..d...T...d..T',
  '.D...t...t...D.',
  '..D...d.d...D..',
  'd..D...d...D..d',
  '....D.....D....',
  '.t...t...t...t.',
  '..d...d.d...d..',
  'T..d...D...d..T',
  '..d...d.d...d..',
  '.t...t...t...t.',
  '....D.....D....',
  'd..D...d...D..d',
  '..D...d.d...D..',
  '.D...t...t...D.',
  'T..d...T...d..T',
];

const String sampleBoard = '''
.......MODELENT
.......A.....O.
.......L.....D.
..TAVELLE....A.
....I..E.....L.
....N........E.
....M..........
.AUREOLA.......
....S..........
...............
...............
...............
...............
...............
...............''';

class DictChoice {
  const DictChoice(this.label, this.asset, this.lang);
  final String label;
  final String asset;
  final String lang;
}

const dicts = [
  DictChoice('Français (ODS8)', 'assets/fr_ods8.dawg', 'FR'),
  DictChoice('English (petit dico de test)', 'assets/en_small.dawg', 'EN'),
];

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final Map<String, ScrabbleEngine> _engines = {};
  List<List<String>> _board = _parseBoard(sampleBoard);
  final _rack = TextEditingController(text: 'EIRRLSB');
  DictChoice _dict = dicts.first;
  bool _bingo = true;
  bool _busy = false;
  String? _error;
  String? _loadInfo;
  EngineResult? _result;
  int? _selected;
  String? _bench;

  static List<List<String>> _parseBoard(String text) {
    final lines = text.split('\n').map((l) => l.trim()).where((l) => l.isNotEmpty).toList();
    if (lines.length != boardSize || lines.any((l) => l.length != boardSize)) {
      throw const FormatException('Le plateau doit faire 15 lignes de 15 caractères');
    }
    return [
      for (final l in lines) [for (final ch in l.split('')) ch == '.' ? '' : ch],
    ];
  }

  String get _boardText => _board.map((row) => row.map((c) => c.isEmpty ? '.' : c).join()).join('\n');

  @override
  void dispose() {
    for (final e in _engines.values) {
      e.dispose();
    }
    _rack.dispose();
    super.dispose();
  }

  Future<ScrabbleEngine> _engineFor(DictChoice d) async {
    final cached = _engines[d.asset];
    if (cached != null) return cached;
    final sw = Stopwatch()..start();
    final data = await rootBundle.load(d.asset);
    final engine = ScrabbleEngine.load(data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes), d.lang);
    sw.stop();
    _loadInfo = '${engine.wordCount} mots chargés en ${sw.elapsedMilliseconds} ms';
    return _engines[d.asset] = engine;
  }

  Future<void> _run() async {
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final engine = await _engineFor(_dict);
      final res = engine.bestMoves(_boardText, _rack.text.trim().toUpperCase(), limit: 10, bingoBonus: _bingo ? 50 : 0);
      setState(() {
        _result = res;
        _selected = res.moves.isEmpty ? null : 0;
      });
    } catch (e) {
      setState(() => _error = e.toString());
    } finally {
      setState(() => _busy = false);
    }
  }

  void _play() {
    final res = _result;
    final i = _selected;
    if (res == null || i == null) return;
    final m = res.moves[i];
    final cells = m.cells;
    final newBoard = [for (final r in _board) [...r]];
    var placed = m.word.split('');
    final rack = _rack.text.toUpperCase().split('');
    for (var k = 0; k < cells.length; k++) {
      final (r, c) = cells[k];
      if (newBoard[r][c].isEmpty) {
        newBoard[r][c] = placed[k];
        final tile = placed[k] == placed[k].toLowerCase() ? '?' : placed[k];
        rack.remove(tile);
      }
    }
    setState(() {
      _board = newBoard;
      _rack.text = rack.join();
      _result = null;
      _selected = null;
    });
  }

  Future<void> _openDictionary() async {
    try {
      final engine = await _engineFor(_dict);
      if (!mounted) return;
      await Navigator.push(
        context,
        MaterialPageRoute(builder: (_) => DictionaryPage(engine: engine, dictName: _dict.label)),
      );
    } catch (e) {
      setState(() => _error = e.toString());
    }
  }

  Future<void> _editCell(int r, int c) async {
    final ctrl = TextEditingController(text: _board[r][c]);
    final value = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text('Case ${String.fromCharCode(65 + c)}${r + 1}'),
        content: TextField(
          controller: ctrl,
          autofocus: true,
          maxLength: 1,
          decoration: const InputDecoration(helperText: 'Majuscule = lettre, minuscule = joker, vide = case vide'),
          onSubmitted: (v) => Navigator.pop(ctx, v),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Annuler')),
          TextButton(onPressed: () => Navigator.pop(ctx, ''), child: const Text('Vider')),
          FilledButton(onPressed: () => Navigator.pop(ctx, ctrl.text), child: const Text('OK')),
        ],
      ),
    );
    if (value == null) return;
    final v = value.trim();
    if (v.isNotEmpty && !RegExp(r'^[A-Za-z]$').hasMatch(v)) return;
    setState(() {
      _board[r][c] = v;
      _result = null;
      _selected = null;
    });
  }

  Future<void> _pasteBoard() async {
    final ctrl = TextEditingController(text: _boardText);
    final value = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Plateau en texte'),
        content: SizedBox(
          width: 400,
          child: TextField(
            controller: ctrl,
            maxLines: 15,
            minLines: 15,
            style: const TextStyle(fontFamily: 'monospace', fontSize: 14),
            decoration: const InputDecoration(helperText: '15 lignes de 15 : . vide, A-Z lettre, a-z joker'),
          ),
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Annuler')),
          FilledButton(onPressed: () => Navigator.pop(ctx, ctrl.text), child: const Text('OK')),
        ],
      ),
    );
    if (value == null) return;
    try {
      final b = _parseBoard(value);
      setState(() {
        _board = b;
        _result = null;
        _selected = null;
        _error = null;
      });
    } on FormatException catch (e) {
      setState(() => _error = e.message);
    }
  }

  /// Reads the board from a photo (scan_page.dart). Blank tiles read as
  /// '?' are left empty: their letter has to be typed.
  Future<void> _scanBoard() async {
    final rows = await Navigator.push<List<String>>(context, MaterialPageRoute(builder: (_) => const ScanPage()));
    if (rows == null || !mounted) return;
    final List<List<String>> b;
    try {
      b = _parseBoard(rows.map((r) => r.replaceAll('?', '.')).join('\n'));
    } on FormatException catch (e) {
      setState(() => _error = 'Lecture inutilisable : ${e.message}');
      return;
    }
    final blanks = rows.join().split('').where((c) => c == '?').length;
    setState(() {
      _board = b;
      _result = null;
      _selected = null;
      _error = blanks > 0 ? '$blanks joker(s) lu(s) laissé(s) vide(s) : touche la case pour saisir la lettre.' : null;
    });
  }

  /// Reads the rack with the camera (rack_camera_page.dart).
  Future<void> _scanRack() async {
    final letters = await Navigator.push<String>(context, MaterialPageRoute(builder: (_) => const RackCameraPage()));
    if (letters == null || !mounted) return;
    setState(() {
      _rack.text = letters;
      _result = null;
      _selected = null;
      _error = null;
    });
  }

  /// Runs the 34 reference positions (mobile/app/assets/best_moves.json).
  Future<void> _benchmark() async {
    setState(() {
      _busy = true;
      _bench = 'Mesure en cours…';
    });
    try {
      final cases = (jsonDecode(await rootBundle.loadString('assets/best_moves.json'))['cases'] as List)
          .cast<Map<String, dynamic>>();
      final times = <double>[];
      var ok = 0;
      for (final c in cases) {
        final d = DictChoice(c['dict'] as String, 'assets/${c['dict']}.dawg', c['lang'] as String);
        final engine = await _engineFor(d);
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
      setState(() => _bench = '${cases.length} positions, $ok/${cases.length} au moins aussi bonnes que Python\n'
          'ODS8 : moyenne ${mean.toStringAsFixed(2)} ms, médiane ${times[times.length ~/ 2].toStringAsFixed(2)} ms, '
          'max ${times.last.toStringAsFixed(2)} ms');
    } catch (e) {
      setState(() => _bench = 'Erreur : $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  Color _cellColor(int r, int c, ColorScheme cs) {
    switch (premiumLayout[r][c]) {
      case 'T':
        return const Color(0xFFE57373);
      case 'D':
        return const Color(0xFFF8BBD0);
      case 't':
        return const Color(0xFF64B5F6);
      case 'd':
        return const Color(0xFFBBDEFB);
      default:
        return const Color(0xFFDCE8D6);
    }
  }

  Widget _buildBoard(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    final res = _result;
    final preview = <(int, int), String>{};
    if (res != null && _selected != null) {
      final m = res.moves[_selected!];
      final cells = m.cells;
      for (var k = 0; k < cells.length; k++) {
        if (_board[cells[k].$1][cells[k].$2].isEmpty) preview[cells[k]] = m.word[k];
      }
    }
    return AspectRatio(
      aspectRatio: 1,
      child: Container(
        color: const Color(0xFF2E5E3E),
        padding: const EdgeInsets.all(1),
        child: Column(
          children: [
            for (var r = 0; r < boardSize; r++)
              Expanded(
                child: Row(
                  children: [
                    for (var c = 0; c < boardSize; c++)
                      Expanded(child: _buildCell(r, c, preview[(r, c)], cs)),
                  ],
                ),
              ),
          ],
        ),
      ),
    );
  }

  Widget _buildCell(int r, int c, String? preview, ColorScheme cs) {
    final letter = _board[r][c];
    final shown = preview ?? letter;
    final isTile = shown.isNotEmpty;
    final isBlank = isTile && shown == shown.toLowerCase();
    Color bg = _cellColor(r, c, cs);
    if (letter.isNotEmpty) bg = const Color(0xFFF3E2B3);
    if (preview != null) bg = const Color(0xFFFFD54F);
    return GestureDetector(
      onTap: _busy ? null : () => _editCell(r, c),
      child: Container(
        margin: const EdgeInsets.all(0.5),
        color: bg,
        alignment: Alignment.center,
        child: FittedBox(
          child: Padding(
            padding: const EdgeInsets.all(1),
            child: Text(
              isTile ? shown.toUpperCase() : (r == 7 && c == 7 ? '★' : ''),
              style: TextStyle(
                fontWeight: FontWeight.bold,
                color: isBlank ? Colors.red.shade700 : Colors.black87,
              ),
            ),
          ),
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final res = _result;
    return Scaffold(
      appBar: AppBar(
        title: const Text('ScrabbleML (test moteur)'),
        actions: [
          IconButton(tooltip: 'Lire le plateau sur une photo', icon: const Icon(Icons.photo_camera), onPressed: _busy ? null : _scanBoard),
          IconButton(tooltip: 'Plateau en texte', icon: const Icon(Icons.text_fields), onPressed: _busy ? null : _pasteBoard),
          IconButton(
            tooltip: 'Vider le plateau',
            icon: const Icon(Icons.delete_outline),
            onPressed: _busy
                ? null
                : () => setState(() {
                      _board = List.generate(boardSize, (_) => List.filled(boardSize, ''));
                      _result = null;
                      _selected = null;
                    }),
          ),
        ],
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(8),
          children: [
            _buildBoard(context),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _rack,
                    textCapitalization: TextCapitalization.characters,
                    maxLength: 7,
                    decoration: const InputDecoration(labelText: 'Chevalet (? = joker)', counterText: ''),
                    onSubmitted: (_) => _run(),
                  ),
                ),
                IconButton(
                  tooltip: 'Lire le chevalet avec la caméra',
                  icon: const Icon(Icons.photo_camera),
                  onPressed: _busy ? null : _scanRack,
                ),
                FilledButton.icon(
                  onPressed: _busy ? null : _run,
                  icon: const Icon(Icons.search),
                  label: const Text('Meilleur coup'),
                ),
              ],
            ),
            Row(
              children: [
                Expanded(
                  child: DropdownButton<DictChoice>(
                    isExpanded: true,
                    value: _dict,
                    items: [for (final d in dicts) DropdownMenuItem(value: d, child: Text(d.label))],
                    onChanged: _busy ? null : (d) => setState(() => _dict = d ?? _dict),
                  ),
                ),
                const Text('Bonus 50'),
                Switch(value: _bingo, onChanged: (v) => setState(() => _bingo = v)),
              ],
            ),
            if (_error != null) Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
            if (res != null) ...[
              Text(
                'Calcul : ${(res.engineMicros / 1000).toStringAsFixed(2)} ms dans le moteur, '
                '${(res.wallMicros / 1000).toStringAsFixed(2)} ms au total · ${res.total} coups légaux',
                style: Theme.of(context).textTheme.bodySmall,
              ),
              if (_loadInfo != null) Text(_loadInfo!, style: Theme.of(context).textTheme.bodySmall),
              if (res.moves.isEmpty) const Text('Aucun coup possible.'),
              for (var i = 0; i < res.moves.length; i++)
                ListTile(
                  dense: true,
                  selected: i == _selected,
                  leading: Text('${res.moves[i].score}', style: Theme.of(context).textTheme.titleMedium),
                  title: Text(res.moves[i].word.toUpperCase()),
                  subtitle: Text('${res.moves[i].position} · ${res.moves[i].tiles} lettre(s) posée(s)'
                      '${res.moves[i].word.contains(RegExp('[a-z]')) ? ' · joker' : ''}'),
                  onTap: () => setState(() => _selected = i),
                ),
              if (_selected != null)
                OutlinedButton.icon(
                  onPressed: _play,
                  icon: const Icon(Icons.check),
                  label: const Text('Jouer ce coup sur le plateau'),
                ),
            ],
            const Divider(),
            FilledButton.tonalIcon(
              onPressed: _busy ? null : _openDictionary,
              icon: const Icon(Icons.menu_book),
              label: const Text('Dictionnaire : vérifier un mot, anagrammes'),
            ),
            const SizedBox(height: 8),
            FilledButton.tonalIcon(
              onPressed: _busy
                  ? null
                  : () => Navigator.push(context, MaterialPageRoute(builder: (_) => const TrainingPage())),
              icon: const Icon(Icons.add_a_photo),
              label: const Text('Prise de vue pour l\'entraînement'),
            ),
            const SizedBox(height: 8),
            OutlinedButton.icon(
              onPressed: _busy ? null : _benchmark,
              icon: const Icon(Icons.speed),
              label: const Text('Mesurer la vitesse (34 positions de référence)'),
            ),
            if (_bench != null) Padding(padding: const EdgeInsets.all(8), child: Text(_bench!)),
          ],
        ),
      ),
    );
  }
}
