// Shooting mode: take many views of a real game to train the tile network.
//
// Nothing to correct while playing: the views are only kept, grouped by board
// (the tiles on it). Later, checking one view of a board labels its other
// views too, when their reading agrees.

import 'dart:io';

import 'package:material_ui/material_ui.dart';

import 'camera_page.dart';
import 'ocr.dart';
import 'scan_page.dart';
import 'shot_labeler.dart';
import 'training_store.dart';

class TrainingPage extends StatefulWidget {
  const TrainingPage({super.key});

  @override
  State<TrainingPage> createState() => _TrainingPageState();
}

class _TrainingPageState extends State<TrainingPage> {
  List<Shot>? _shots;
  OcrModel? _model;
  String? _status;
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    _refresh();
  }

  Future<void> _refresh() async {
    try {
      final shots = await TrainingStore.shots();
      if (mounted) setState(() => _shots = shots);
    } catch (e) {
      if (mounted) setState(() => _status = 'Erreur : $e');
    }
  }

  Future<void> _shoot() async {
    var position = TrainingStore.newPosition();
    await Navigator.push(
      context,
      MaterialPageRoute<void>(
        builder: (_) => LiveCameraPage(
          onPhoto: (file) async {
            await TrainingStore.addShot(await file.readAsBytes(), position);
            await File(file.path).delete();
          },
          onNewBoard: () => position = TrainingStore.newPosition(),
        ),
      ),
    );
    await _refresh();
  }

  Future<void> _check(Shot shot) async {
    final board = await Navigator.push<List<String>>(context, MaterialPageRoute(builder: (_) => ScanPage(shot: shot)));
    await _refresh();
    if (board != null && mounted) await _labelOthers(shot.position, board);
  }

  /// The other views of the board just checked.
  Future<void> _labelOthers(String position, List<String> board) async {
    final others = [
      for (final s in _shots ?? const <Shot>[])
        if (s.position == position && s.board == null) s,
    ];
    if (others.isEmpty) return;
    setState(() => _busy = true);
    var done = 0;
    try {
      final model = _model ??= await OcrModel.load();
      for (final (i, s) in others.indexed) {
        if (!mounted) return;
        setState(() => _status = 'Autres vues de ce plateau : ${i + 1} sur ${others.length}…');
        if (await labelLike(s, board, model)) done++;
      }
      _status = done == others.length
          ? 'Autres vues de ce plateau prêtes aussi : $done.'
          : '$done autre(s) vue(s) prête(s), ${others.length - done} à vérifier à la main.';
    } catch (e) {
      _status = 'Erreur : $e';
    } finally {
      _busy = false;
      if (mounted) await _refresh();
    }
  }

  Future<void> _delete(Shot shot) async {
    final yes = await showDialog<bool>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Supprimer cette vue ?'),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx, false), child: const Text('Annuler')),
          FilledButton(onPressed: () => Navigator.pop(ctx, true), child: const Text('Supprimer')),
        ],
      ),
    );
    if (yes != true) return;
    await TrainingStore.delete(shot);
    await _refresh();
  }

  Future<void> _export() async {
    setState(() => _busy = true);
    try {
      await TrainingStore.export();
    } catch (e) {
      _status = 'Erreur d\'export : $e';
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final shots = _shots;
    final boards = <String, List<Shot>>{};
    for (final s in shots ?? const <Shot>[]) {
      boards.putIfAbsent(s.position, () => []).add(s);
    }
    final ready = (shots ?? const <Shot>[]).where((s) => s.board != null).length;
    return Scaffold(
      appBar: AppBar(
        title: const Text('Photos d\'entraînement'),
        actions: [
          IconButton(
            tooltip: 'Exporter',
            icon: const Icon(Icons.ios_share_rounded),
            onPressed: _busy || shots == null || shots.isEmpty ? null : _export,
          ),
        ],
      ),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: _busy ? null : _shoot,
        icon: const Icon(Icons.add_a_photo_rounded),
        label: const Text('Prendre des vues'),
      ),
      body: SafeArea(
        child: shots == null
            ? Center(child: _status == null ? const CircularProgressIndicator() : Text(_status!))
            : ListView(
                padding: const EdgeInsets.fromLTRB(12, 12, 12, 96),
                children: [
                  Text(
                    shots.isEmpty
                        ? 'Pendant une partie, prends plusieurs vues du plateau, sous des angles différents. '
                              'Tu vérifieras les lettres plus tard.'
                        : '${shots.length} vue(s), $ready prête(s). Touche une vue pour vérifier ses lettres, '
                              'appuie longuement pour la supprimer.',
                  ),
                  if (_busy) const Padding(padding: EdgeInsets.only(top: 8), child: LinearProgressIndicator()),
                  if (_status != null) Padding(padding: const EdgeInsets.only(top: 8), child: Text(_status!)),
                  for (final (i, views) in boards.values.indexed) ...[
                    Padding(
                      padding: const EdgeInsets.only(top: 16, bottom: 8),
                      child: Text('Plateau ${i + 1}', style: Theme.of(context).textTheme.titleMedium),
                    ),
                    Wrap(spacing: 8, runSpacing: 8, children: [for (final s in views) _thumbnail(s)]),
                  ],
                ],
              ),
      ),
    );
  }

  Widget _thumbnail(Shot shot) {
    final ready = shot.board != null;
    return Semantics(
      button: true,
      label: ready ? 'Vue prête' : 'Vue à vérifier',
      child: GestureDetector(
        onTap: _busy ? null : () => _check(shot),
        onLongPress: _busy ? null : () => _delete(shot),
        child: Stack(
          alignment: Alignment.bottomRight,
          children: [
            Image.file(shot.photo, width: 96, height: 128, fit: BoxFit.cover, cacheWidth: 288),
            Padding(
              padding: const EdgeInsets.all(4),
              child: CircleAvatar(
                radius: 12,
                backgroundColor: ready ? Colors.green : Colors.orange,
                child: Icon(ready ? Icons.check_rounded : Icons.edit_rounded, size: 16, color: Colors.white),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
