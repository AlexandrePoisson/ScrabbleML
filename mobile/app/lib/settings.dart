// The user's settings, kept in settings.json in the app's documents.

import 'dart:convert';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:path_provider/path_provider.dart';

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

/// How many moves the game page can list.
const moveLimits = [5, 10, 20];

class AppSettings extends ChangeNotifier {
  /// Where settings.json is, instead of the app's documents (tests).
  static Directory? root;

  DictChoice dict = dicts.first;

  /// 50 points for playing the 7 tiles of the rack.
  bool bingo = true;
  int moveLimit = 10;

  /// The camera takes the photo by itself once the grid holds still.
  bool autoCapture = true;

  /// The reading page offers to keep its photos for training.
  bool keepPhotos = false;
  ThemeMode themeMode = ThemeMode.system;

  Future<void> _lastSave = Future.value();

  static Future<File> _file() async =>
      File('${(root ?? await getApplicationDocumentsDirectory()).path}/settings.json');

  /// Reads the file. A missing or damaged file, or an unknown value, leaves
  /// the defaults: settings must never keep the app from starting.
  Future<void> load() async {
    try {
      final file = await _file();
      if (!file.existsSync()) return;
      final j = jsonDecode(await file.readAsString()) as Map<String, dynamic>;
      dict = dicts.firstWhere((d) => d.asset == j['dict'], orElse: () => dict);
      if (j['bingo'] case final bool v) bingo = v;
      if (j['moveLimit'] case final int v when moveLimits.contains(v)) moveLimit = v;
      if (j['autoCapture'] case final bool v) autoCapture = v;
      if (j['keepPhotos'] case final bool v) keepPhotos = v;
      themeMode = ThemeMode.values.firstWhere((m) => m.name == j['theme'], orElse: () => themeMode);
    } catch (e) {
      debugPrint('Settings not read: $e');
    }
    notifyListeners();
  }

  /// Applies [change], then saves. Saves run one after the other, so that the
  /// last change is the one kept.
  Future<void> update(void Function(AppSettings s) change) {
    change(this);
    notifyListeners();
    return _lastSave = _lastSave.then((_) => _save());
  }

  Future<void> _save() async {
    try {
      await (await _file()).writeAsString(
        jsonEncode({
          'dict': dict.asset,
          'bingo': bingo,
          'moveLimit': moveLimit,
          'autoCapture': autoCapture,
          'keepPhotos': keepPhotos,
          'theme': themeMode.name,
        }),
        flush: true,
      );
    } catch (e) {
      debugPrint('Settings not saved: $e');
    }
  }
}

final settings = AppSettings();
