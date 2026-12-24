// "Dictionnaire" mode: check a word, search a pattern, find anagrams.

import 'package:material_ui/material_ui.dart';

import 'engine.dart';

class DictionaryPage extends StatefulWidget {
  const DictionaryPage({super.key, required this.engine, required this.dictName});

  final ScrabbleEngine engine;
  final String dictName;

  @override
  State<DictionaryPage> createState() => _DictionaryPageState();
}

class _DictionaryPageState extends State<DictionaryPage> {
  final _query = TextEditingController();
  SearchMode _mode = SearchMode.pattern;
  bool? _valid;
  String? _checked;
  SearchResult? _result;
  String? _error;

  static const _limit = 500;

  @override
  void dispose() {
    _query.dispose();
    super.dispose();
  }

  void _run() {
    final q = _query.text.trim().toUpperCase();
    setState(() {
      _error = null;
      _valid = null;
      _checked = null;
      _result = null;
    });
    if (q.isEmpty) return;
    try {
      final plain = RegExp(r'^[A-Z]+$').hasMatch(q);
      // A plain word is always checked, whatever the mode.
      if (plain) {
        _valid = widget.engine.isValid(q);
        _checked = q;
      }
      if (_mode != SearchMode.pattern || !plain) {
        _result = widget.engine.search(_mode, q, limit: _limit);
      }
    } on EngineException catch (e) {
      _error = e.message;
    }
    setState(() {});
  }

  String get _hint => switch (_mode) {
        SearchMode.pattern => 'Mot, ou motif : ? = une lettre, * = plusieurs (ex. Z?UK, *ZOUK*)',
        SearchMode.anagrams => 'Tirage, ? = joker (ex. AEINRST, ZOU?)',
        SearchMode.subAnagrams => 'Lettres disponibles, ? = joker',
      };

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final res = _result;
    return Scaffold(
      appBar: AppBar(title: const Text('Dictionnaire')),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              SegmentedButton<SearchMode>(
                segments: const [
                  ButtonSegment(value: SearchMode.pattern, label: Text('Mot / motif')),
                  ButtonSegment(value: SearchMode.anagrams, label: Text('Anagrammes')),
                  ButtonSegment(value: SearchMode.subAnagrams, label: Text('Sous-mots')),
                ],
                selected: {_mode},
                onSelectionChanged: (s) {
                  setState(() => _mode = s.first);
                  _run();
                },
              ),
              const SizedBox(height: 8),
              TextField(
                controller: _query,
                autofocus: true,
                textCapitalization: TextCapitalization.characters,
                autocorrect: false,
                enableSuggestions: false,
                decoration: InputDecoration(
                  labelText: _hint,
                  suffixIcon: IconButton(icon: const Icon(Icons.search_rounded), onPressed: _run),
                ),
                onChanged: (_) => _run(),
                onSubmitted: (_) => _run(),
              ),
              const SizedBox(height: 12),
              if (_error != null) Text(_error!, style: TextStyle(color: theme.colorScheme.error)),
              if (_checked != null && _valid != null)
                Card(
                  color: _valid! ? Colors.green.shade100 : Colors.red.shade100, // light in both themes
                  child: ListTile(
                    leading: Icon(_valid! ? Icons.check_circle_rounded : Icons.cancel_rounded,
                        color: _valid! ? Colors.green.shade800 : Colors.red.shade800),
                    textColor: Colors.black87,
                    title: Text(_checked!, style: theme.textTheme.titleLarge?.copyWith(color: Colors.black87)),
                    subtitle: Text(_valid! ? 'Valide dans ${widget.dictName}' : 'Absent de ${widget.dictName}'),
                  ),
                ),
              if (res != null) ...[
                Text(
                  res.total == 0
                      ? 'Aucun mot trouvé.'
                      : '${res.total} mot(s)${res.total > res.words.length ? ', ${res.words.length} affichés' : ''} · '
                          '${(res.micros / 1000).toStringAsFixed(1)} ms',
                  style: theme.textTheme.bodySmall,
                ),
                const SizedBox(height: 4),
                Expanded(
                  child: ListView.builder(
                    itemCount: res.words.length,
                    itemBuilder: (_, i) => _WordTile(res.words[i]),
                  ),
                ),
              ],
            ],
          ),
        ),
      ),
    );
  }
}

/// A word with its joker letters (lowercase) shown in red.
class _WordTile extends StatelessWidget {
  const _WordTile(this.word);
  final String word;

  @override
  Widget build(BuildContext context) {
    final base = Theme.of(context).textTheme.titleMedium!;
    return ListTile(
      dense: true,
      title: Text.rich(TextSpan(children: [
        for (final ch in word.split(''))
          TextSpan(
            text: ch.toUpperCase(),
            style: ch == ch.toLowerCase() ? base.copyWith(color: Theme.of(context).colorScheme.error) : base,
          ),
      ])),
      trailing: Text('${word.length}'),
    );
  }
}
