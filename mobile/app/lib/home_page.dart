// Home page: the way to the game, the dictionary, the training photos and the
// settings.

import 'package:material_ui/material_ui.dart';

import 'dictionary_page.dart';
import 'engines.dart';
import 'game.dart';
import 'main.dart';
import 'settings.dart';
import 'settings_page.dart';
import 'theme.dart';
import 'training_page.dart';

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  Future<void> _open(Widget page) async {
    await Navigator.push(context, MaterialPageRoute<void>(builder: (_) => page));
    // The game may have changed.
    if (mounted) setState(() {});
  }

  Future<void> _newGame() async {
    if (!game.isEmpty) {
      final yes = await showDialog<bool>(
        context: context,
        builder: (ctx) => AlertDialog(
          icon: const Icon(Icons.restart_alt_rounded),
          title: const Text('Commencer une nouvelle partie ?'),
          content: const Text('Le plateau et le chevalet en cours seront effacés.'),
          actions: [
            TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Annuler')),
            FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('Nouvelle partie')),
          ],
        ),
      );
      if (yes != true || !mounted) return;
      game.clear();
    }
    await _open(const GamePage());
  }

  Future<void> _openDictionary() async {
    final dict = settings.dict;
    try {
      final engine = await engineFor(dict);
      if (mounted) await _open(DictionaryPage(engine: engine, dictName: dict.label));
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Dictionnaire indisponible : $e')));
    }
  }

  @override
  Widget build(BuildContext context) {
    final tiles = game.tilesOnBoard;
    return Scaffold(
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 24),
          children: [
            Align(
              alignment: Alignment.centerRight,
              child: IconButton(
                tooltip: 'Réglages',
                icon: const Icon(Icons.settings_rounded),
                onPressed: () => _open(const SettingsPage()),
              ),
            ),
            const _Logo(),
            const SizedBox(height: 28),
            _ScanCard(onTap: () => _open(const GamePage(scan: true))),
            const SizedBox(height: 12),
            if (!game.isEmpty) ...[
              _MenuCard(
                icon: Icons.play_arrow_rounded,
                color: badgeGreen,
                title: 'Continuer la partie',
                subtitle: tiles == 0 ? 'Plateau encore vide' : '$tiles lettre${tiles > 1 ? 's' : ''} sur le plateau',
                onTap: () => _open(const GamePage()),
              ),
              const SizedBox(height: 12),
            ],
            _MenuCard(
              icon: Icons.grid_on_rounded,
              color: badgeRed,
              title: 'Nouvelle partie',
              subtitle: 'Remplir le plateau à la main',
              onTap: _newGame,
            ),
            const SizedBox(height: 12),
            _MenuCard(
              icon: Icons.menu_book_rounded,
              color: badgeBlue,
              title: 'Dictionnaire',
              subtitle: 'Vérifier un mot, chercher des anagrammes',
              onTap: _openDictionary,
            ),
            const SizedBox(height: 12),
            _MenuCard(
              icon: Icons.collections_rounded,
              color: badgeAmber,
              title: 'Photos d\'entraînement',
              subtitle: 'Améliorer la lecture du plateau',
              onTap: () => _open(const TrainingPage()),
            ),
          ],
        ),
      ),
    );
  }
}

/// The name of the app in tiles.
class _Logo extends StatelessWidget {
  const _Logo();

  static const _letters = [('S', 1), ('C', 3), ('R', 1), ('A', 1), ('B', 3), ('B', 3), ('L', 1), ('E', 1)];

  @override
  Widget build(BuildContext context) {
    return Semantics(
      label: 'ScrabbleML',
      header: true,
      excludeSemantics: true,
      child: Column(
        children: [
          FittedBox(
            child: Row(
              children: [
                for (final (i, (letter, points)) in _letters.indexed)
                  Padding(
                    padding: const EdgeInsets.fromLTRB(2, 4, 2, 10),
                    child: Transform.rotate(
                      angle: i.isEven ? -0.035 : 0.03,
                      child: LetterTile(letter, points: points, size: 42),
                    ),
                  ),
              ],
            ),
          ),
          const SizedBox(height: 8),
          Text(
            'Le meilleur coup, en une photo',
            style: Theme.of(context).textTheme.titleMedium?.copyWith(
              color: Theme.of(context).colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}

/// The main action, larger than the others.
class _ScanCard extends StatelessWidget {
  const _ScanCard({required this.onTap});
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return Card(
      color: boardGreen,
      child: InkWell(
        onTap: onTap,
        child: Padding(
          padding: const EdgeInsets.all(20),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'Photographier le plateau',
                      style: text.titleLarge?.copyWith(color: Colors.white, fontWeight: FontWeight.w600),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      'L\'appli lit les lettres et cherche le meilleur coup.',
                      style: text.bodyMedium?.copyWith(color: Colors.white.withValues(alpha: 0.85)),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 16),
              Container(
                width: 68,
                height: 68,
                decoration: const BoxDecoration(color: Color(0xFFF6E9C8), shape: BoxShape.circle),
                child: const Icon(Icons.photo_camera_rounded, size: 36, color: boardGreen),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _MenuCard extends StatelessWidget {
  const _MenuCard({
    required this.icon,
    required this.color,
    required this.title,
    required this.subtitle,
    required this.onTap,
  });
  final IconData icon;
  final Color color;
  final String title;
  final String subtitle;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Card(
    child: ListTile(
      contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      leading: IconBadge(icon, color),
      title: Text(title, style: const TextStyle(fontWeight: FontWeight.w600)),
      subtitle: Text(subtitle),
      trailing: const Icon(Icons.chevron_right_rounded),
      onTap: onTap,
    ),
  );
}
