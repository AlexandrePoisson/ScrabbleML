// ScrabbleML app, and its game page: scan or type a board and a rack, get the
// best moves from the Rust engine.

import 'package:material_ui/material_ui.dart';

import 'engine.dart';
import 'engines.dart';
import 'game.dart';
import 'home_page.dart';
import 'rack_camera_page.dart';
import 'scan_page.dart';
import 'settings.dart';
import 'settings_page.dart';
import 'theme.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  await settings.load();
  runApp(const ScrabbleApp());
}

class ScrabbleApp extends StatelessWidget {
  const ScrabbleApp({super.key});

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: settings,
      builder: (context, _) => MaterialApp(
        title: 'ScrabbleML',
        // It would cover the settings button.
        debugShowCheckedModeBanner: false,
        theme: appTheme(Brightness.light),
        darkTheme: appTheme(Brightness.dark),
        themeMode: settings.themeMode,
        home: const HomePage(),
      ),
    );
  }
}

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

class GamePage extends StatefulWidget {
  const GamePage({super.key, this.scan = false});

  /// Start by reading the board from a photo.
  final bool scan;

  @override
  State<GamePage> createState() => _GamePageState();
}

class _GamePageState extends State<GamePage> {
  List<List<String>> get _board => game.board;
  set _board(List<List<String>> board) => game.board = board;
  final _rack = TextEditingController(text: game.rack);
  bool _busy = false;
  String? _error;
  EngineResult? _result;
  int? _selected;

  @override
  void initState() {
    super.initState();
    _rack.addListener(() => game.rack = _rack.text);
    if (widget.scan) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _scanBoard();
      });
    }
  }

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
    _rack.dispose();
    super.dispose();
  }

  Future<void> _run() async {
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final engine = await engineFor(settings.dict);
      if (!mounted) return;
      final res = engine.bestMoves(
        _boardText,
        _rack.text.trim().toUpperCase(),
        limit: settings.moveLimit,
        bingoBonus: settings.bingo ? 50 : 0,
      );
      setState(() {
        _result = res;
        _selected = res.moves.isEmpty ? null : 0;
      });
    } catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _busy = false);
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

  /// The moves shown depend on the settings: search again if they changed.
  Future<void> _openSettings() async {
    final before = (settings.dict, settings.bingo, settings.moveLimit);
    await Navigator.push(context, MaterialPageRoute<void>(builder: (_) => const SettingsPage()));
    if (!mounted || _result == null || before == (settings.dict, settings.bingo, settings.moveLimit)) return;
    await _run();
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
        title: const Text('Partie'),
        actions: [
          IconButton(
            tooltip: 'Lire le plateau sur une photo',
            icon: const Icon(Icons.photo_camera_rounded),
            onPressed: _busy ? null : _scanBoard,
          ),
          IconButton(
            tooltip: 'Plateau en texte',
            icon: const Icon(Icons.keyboard_rounded),
            onPressed: _busy ? null : _pasteBoard,
          ),
          IconButton(
            tooltip: 'Vider le plateau',
            icon: const Icon(Icons.delete_sweep_rounded),
            onPressed: _busy
                ? null
                : () => setState(() {
                    game.clearBoard();
                    _result = null;
                    _selected = null;
                  }),
          ),
          IconButton(
            tooltip: 'Réglages',
            icon: const Icon(Icons.settings_rounded),
            onPressed: _busy ? null : _openSettings,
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
                  icon: const Icon(Icons.photo_camera_rounded),
                  onPressed: _busy ? null : _scanRack,
                ),
                FilledButton.icon(
                  onPressed: _busy ? null : _run,
                  icon: const Icon(Icons.search_rounded),
                  label: const Text('Meilleur coup'),
                ),
              ],
            ),
            const SizedBox(height: 8),
            if (_error != null) Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
            if (res != null) ...[
              Text(
                'Calcul : ${(res.engineMicros / 1000).toStringAsFixed(2)} ms dans le moteur, '
                '${(res.wallMicros / 1000).toStringAsFixed(2)} ms au total · ${res.total} coups légaux',
                style: Theme.of(context).textTheme.bodySmall,
              ),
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
                  icon: const Icon(Icons.check_rounded),
                  label: const Text('Jouer ce coup sur le plateau'),
                ),
            ],
          ],
        ),
      ),
    );
  }
}
