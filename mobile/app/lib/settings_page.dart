// Settings page: every change applies and is saved at once.

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'benchmark.dart';
import 'build_info.dart';
import 'settings.dart';
import 'theme.dart';
import 'training_store.dart';

class SettingsPage extends StatefulWidget {
  const SettingsPage({super.key});

  @override
  State<SettingsPage> createState() => _SettingsPageState();
}

class _SettingsPageState extends State<SettingsPage> {
  bool _exporting = false;
  bool _measuring = false;
  String? _bench;
  String _build = '…';

  @override
  void initState() {
    super.initState();
    buildInfo().then((text) {
      if (mounted) setState(() => _build = text);
    });
  }

  static const _themes = {
    ThemeMode.system: 'Comme le téléphone',
    ThemeMode.light: 'Clair',
    ThemeMode.dark: 'Sombre',
  };

  void _say(String text) {
    if (mounted) ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text(text)));
  }

  Future<void> _export() async {
    setState(() => _exporting = true);
    try {
      if (await TrainingStore.export() == 0) _say('Aucune photo enregistrée pour l\'instant.');
    } catch (e) {
      _say('Erreur d\'export : $e');
    } finally {
      if (mounted) setState(() => _exporting = false);
    }
  }

  Future<void> _measure() async {
    setState(() {
      _measuring = true;
      _bench = 'Mesure en cours…';
    });
    String result;
    try {
      result = await runBenchmark();
    } catch (e) {
      result = 'Erreur : $e';
    }
    if (!mounted) return;
    setState(() {
      _bench = result;
      _measuring = false;
    });
  }

  /// Asks for one of [options] (value: label).
  Future<void> _choose<T>(String title, Map<T, String> options, T current, void Function(T value) apply) async {
    final value = await showDialog<T>(
      context: context,
      builder: (ctx) => SimpleDialog(
        title: Text(title),
        children: [
          for (final MapEntry(:key, value: label) in options.entries)
            ListTile(
              contentPadding: const EdgeInsets.symmetric(horizontal: 24),
              title: Text(label),
              selected: key == current,
              trailing: key == current ? const Icon(Icons.check_rounded) : null,
              onTap: () => Navigator.pop(ctx, key),
            ),
        ],
      ),
    );
    if (value != null) apply(value);
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Réglages')),
      body: SafeArea(
        child: ListenableBuilder(
          listenable: settings,
          builder: (context, _) => ListView(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 24),
            children: [
              _Section('Jeu', [
                _choice(
                  Icons.menu_book_rounded,
                  badgeBlue,
                  'Dictionnaire',
                  settings.dict.label,
                  () => _choose(
                    'Dictionnaire',
                    {for (final d in dicts) d: d.label},
                    settings.dict,
                    (d) => settings.update((s) => s.dict = d),
                  ),
                ),
                _toggle(
                  Icons.stars_rounded,
                  badgeAmber,
                  'Bonus de 50 points',
                  'Quand les 7 lettres sont posées d\'un coup',
                  settings.bingo,
                  (v) => settings.update((s) => s.bingo = v),
                ),
                _choice(
                  Icons.format_list_numbered_rounded,
                  badgeGreen,
                  'Coups proposés',
                  'Les ${settings.moveLimit} meilleurs',
                  () => _choose(
                    'Coups proposés',
                    {for (final n in moveLimits) n: 'Les $n meilleurs'},
                    settings.moveLimit,
                    (n) => settings.update((s) => s.moveLimit = n),
                  ),
                ),
              ]),
              _Section('Appareil photo', [
                _toggle(
                  Icons.motion_photos_auto_rounded,
                  badgeRed,
                  'Photo automatique',
                  'Dès que le plateau est bien cadré',
                  settings.autoCapture,
                  (v) => settings.update((s) => s.autoCapture = v),
                ),
              ]),
              _Section('Apparence', [
                _choice(
                  Icons.dark_mode_rounded,
                  badgePlum,
                  'Thème',
                  _themes[settings.themeMode]!,
                  () => _choose(
                    'Thème',
                    _themes,
                    settings.themeMode,
                    (m) => settings.update((s) => s.themeMode = m),
                  ),
                ),
              ]),
              _Section('Entraînement et diagnostic', [
                _toggle(
                  Icons.add_photo_alternate_rounded,
                  badgeAmber,
                  'Garder les photos lues',
                  'Ajoute un bouton après la lecture du plateau',
                  settings.keepPhotos,
                  (v) => settings.update((s) => s.keepPhotos = v),
                ),
                ListTile(
                  leading: const IconBadge(Icons.ios_share_rounded, badgeBlue, size: 40),
                  title: const Text('Exporter les photos'),
                  subtitle: const Text('Un fichier zip à partager'),
                  enabled: !_exporting,
                  onTap: _export,
                ),
                ListTile(
                  leading: const IconBadge(Icons.speed_rounded, badgeGreen, size: 40),
                  title: const Text('Mesurer la vitesse'),
                  subtitle: Text(_bench ?? '34 positions de référence'),
                  enabled: !_measuring,
                  onTap: _measure,
                ),
              ]),
              _Section('À propos', [
                ListTile(
                  leading: const IconBadge(Icons.info_rounded, badgePlum, size: 40),
                  title: const Text('Version installée'),
                  subtitle: Text(_build),
                  trailing: const Icon(Icons.copy_rounded),
                  onTap: () async {
                    await Clipboard.setData(ClipboardData(text: _build));
                    _say('Version copiée.');
                  },
                ),
              ]),
            ],
          ),
        ),
      ),
    );
  }

  Widget _choice(IconData icon, Color color, String title, String value, VoidCallback onTap) => ListTile(
    leading: IconBadge(icon, color, size: 40),
    title: Text(title),
    subtitle: Text(value),
    trailing: const Icon(Icons.chevron_right_rounded),
    onTap: onTap,
  );

  Widget _toggle(
    IconData icon,
    Color color,
    String title,
    String subtitle,
    bool value,
    ValueChanged<bool> onChanged,
  ) => SwitchListTile(
    secondary: IconBadge(icon, color, size: 40),
    title: Text(title),
    subtitle: Text(subtitle),
    value: value,
    onChanged: onChanged,
  );
}

class _Section extends StatelessWidget {
  const _Section(this.title, this.children);
  final String title;
  final List<Widget> children;

  @override
  Widget build(BuildContext context) => Column(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      Padding(
        padding: const EdgeInsets.fromLTRB(4, 20, 4, 8),
        child: Text(
          title,
          style: Theme.of(context).textTheme.titleSmall?.copyWith(color: Theme.of(context).colorScheme.primary),
        ),
      ),
      Card(child: Column(children: children)),
    ],
  );
}
