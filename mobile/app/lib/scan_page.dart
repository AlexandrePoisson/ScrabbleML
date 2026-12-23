// Read the board from a photo: take or pick a photo, the grid corners are
// found automatically, drag them to fix them if needed, then read the 225
// squares with the CNN. Returns the 15 rows ('.' empty, 'A'-'Z') to the
// caller.

import 'dart:ui' as ui;

import 'package:image_picker/image_picker.dart';
import 'package:material_ui/material_ui.dart';

import 'camera_page.dart';
import 'ocr.dart';
import 'photo.dart';
import 'shot_labeler.dart';
import 'training_store.dart';

class ScanPage extends StatefulWidget {
  const ScanPage({super.key, this.shot});

  /// Check this view of the shooting mode instead of reading a new photo:
  /// the page saves its label and returns the checked board.
  final Shot? shot;

  @override
  State<ScanPage> createState() => _ScanPageState();
}

class _ScanPageState extends State<ScanPage> {
  OcrModel? _model;
  ui.Image? _image;
  RgbaPhoto? _photo;
  List<Offset> _corners = [];
  int? _dragged;
  bool _busy = false;
  String? _status;
  BoardReading? _reading;
  List<String>? _rows; // the reading, possibly turned by the user
  List<double>? _probs;
  List<String> _alts = const []; // the network's 3 best labels per square
  Set<int> _fixed = const {}; // squares changed by the dictionary
  Set<int> _doubtful = const {}; // squares of words not in the dictionary

  @override
  void initState() {
    super.initState();
    final shot = widget.shot;
    if (shot != null) _load(XFile(shot.photo.path));
  }

  @override
  void dispose() {
    _image?.dispose();
    super.dispose();
  }

  Future<void> _pick(ImageSource source) async {
    final XFile? file;
    if (source == ImageSource.camera) {
      // Live camera with the grid found on the preview.
      file = await Navigator.push<XFile>(context, MaterialPageRoute(builder: (_) => const LiveCameraPage()));
    } else {
      file = await ImagePicker().pickImage(source: source);
    }
    if (file != null) await _load(file);
  }

  Future<void> _load(XFile file) async {
    setState(() {
      _busy = true;
      _status = 'Décodage…';
      _reading = null;
      _rows = null;
    });
    try {
      final (image, photo) = await decodePhoto(await file.readAsBytes());
      if (!mounted) return image.dispose();
      _image?.dispose();
      setState(() {
        _image = image;
        _photo = photo;
        _corners = _defaultCorners(image.width, image.height);
      });
      await _detect();
    } catch (e) {
      if (mounted) setState(() => _status = 'Erreur : $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  static List<Offset> _defaultCorners(int w, int h) {
    final s = (w < h ? w : h) * 0.8;
    final (x0, y0) = ((w - s) / 2, (h - s) / 2);
    return [Offset(x0, y0), Offset(x0 + s, y0), Offset(x0 + s, y0 + s), Offset(x0, y0 + s)];
  }

  Future<void> _detect() async {
    final photo = _photo;
    if (photo == null) return;
    setState(() {
      _busy = true;
      _status = 'Recherche du plateau…';
    });
    try {
      final d = await detectGrid(photo);
      if (!mounted) return;
      setState(() {
        if (d == null) {
          _status = 'Plateau non trouvé : place les 4 coins à la main.';
        } else {
          _corners = [for (final c in d.corners) Offset(c.$1, c.$2)];
          _status =
              'Plateau trouvé en ${(d.micros / 1000).round()} ms (score ${d.score.toStringAsFixed(0)}). '
              'Ajuste les coins si besoin.';
        }
      });
    } catch (e) {
      if (mounted) setState(() => _status = 'Erreur : $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _read() async {
    final photo = _photo;
    if (photo == null) return;
    setState(() {
      _busy = true;
      _status = 'Lecture des 225 cases…';
    });
    try {
      final model = _model ??= await OcrModel.load();
      final r =
          await readPhoto(model, photo, [for (final c in _corners) (c.dx, c.dy)], OcrTarget.board) as BoardReading;
      // Another view of the same board has been checked: only this one's
      // corners are left to check.
      final shot = widget.shot;
      final known = shot == null ? null : await TrainingStore.boardOf(shot.position);
      final same = known != null && sameBoard(r.rows, known);
      if (!mounted) return;
      final unsure = r.probs.where((p) => p < 0.8).length;
      setState(() {
        _reading = r;
        _rows = r.rows;
        _userTurns = 0;
        _probs = r.probs;
        _alts = r.alts;
        _fixed = r.fixed;
        _doubtful = r.doubtful;
        final turned = r.turns == 0 ? '' : ' Plateau remis à l\'endroit (${r.turns} quart(s) de tour).';
        final fixed = r.fixed.isEmpty ? '' : ' ${r.fixed.length} lettre(s) corrigée(s) par le dictionnaire (en bleu).';
        final doubtful = r.doubtful.isEmpty ? '' : ' Mots hors dictionnaire en rouge.';
        _status =
            'Lu en ${(r.micros / 1000).round()} ms.$turned$fixed$doubtful $unsure case(s) incertaine(s) en orange.';
        if (same) {
          _rows = known;
          _probs = List.filled(225, 1.0);
          _fixed = const {};
          _doubtful = const {};
          _status = 'Plateau repris d\'une vue déjà vérifiée.';
        } else if (known != null) {
          _status = 'Ce plateau diffère d\'une vue déjà vérifiée : relis chaque lettre. ${_status!}';
        }
      });
    } catch (e) {
      if (mounted) setState(() => _status = 'Erreur : $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  /// Fix one square by hand: a letter, '.' (empty) or '?' (blank).
  Future<void> _editCell(int i) async {
    final rows = _rows;
    if (rows == null) return;
    final ctrl = TextEditingController(text: rows[i ~/ 15][i % 15] == '.' ? '' : rows[i ~/ 15][i % 15]);
    // The network's other guesses for this square, as one-tap choices.
    final guesses = i < _alts.length ? _alts[i].split('') : const <String>[];
    final v = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text('Case ${String.fromCharCode(65 + i ~/ 15)}${i % 15 + 1}'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            if (guesses.isNotEmpty)
              Wrap(
                spacing: 8,
                children: [
                  for (final g in guesses)
                    ActionChip(
                      label: Text(g == '.' ? 'vide' : g),
                      onPressed: () => Navigator.pop(ctx, g == '.' ? '' : g),
                    ),
                ],
              ),
            TextField(
              controller: ctrl,
              autofocus: guesses.isEmpty,
              maxLength: 1,
              textCapitalization: TextCapitalization.characters,
              decoration: const InputDecoration(helperText: 'Lettre, ? pour un joker, vide pour une case libre'),
              onSubmitted: (t) => Navigator.pop(ctx, t),
            ),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Annuler')),
          FilledButton(onPressed: () => Navigator.pop(ctx, ctrl.text), child: const Text('OK')),
        ],
      ),
    );
    if (v == null) return;
    final t = v.trim().toUpperCase();
    final ch = t.isEmpty ? '.' : t[0];
    if (!RegExp(r'^[A-Z?.]$').hasMatch(ch)) return;
    setState(() {
      final r = i ~/ 15, c = i % 15;
      final row = rows[r];
      _rows = [...rows]..[r] = row.substring(0, c) + ch + row.substring(c + 1);
      // A square fixed by hand is sure.
      _probs = [..._probs!]..[i] = 1.0;
      _fixed = {..._fixed}..remove(i);
      _doubtful = {..._doubtful}..remove(i);
    });
  }

  /// The reading as the CNN gave it, turned like [_rows] (for the debug
  /// sample's "read" field): same turns applied to the original rows.
  int _userTurns = 0;

  List<String> _turnRows(List<String> rows, int turns) {
    var out = rows;
    for (var t = 0; t < turns; t++) {
      out = [
        for (var r = 0; r < 15; r++) String.fromCharCodes([for (var c = 0; c < 15; c++) out[14 - c].codeUnitAt(r)]),
      ];
    }
    return out;
  }

  Future<void> _saveSample() async {
    final reading = _reading, photo = _photo, image = _image, rows = _rows;
    if (reading == null || photo == null || image == null || rows == null) return;
    try {
      // The image as it was read (reduced, upright): the corners refer to it.
      final bytes = (await image.toByteData(format: ui.ImageByteFormat.png))!.buffer.asUint8List();
      final name = await TrainingStore.save(
        photo: bytes,
        width: photo.width,
        height: photo.height,
        corners: [for (final c in _corners) (c.dx, c.dy)],
        readRows: _turnRows(reading.read, _userTurns),
        rows: rows,
        probs: _probs!,
        turns: reading.turns + _userTurns,
      );
      final n = await TrainingStore.count();
      setState(() => _status = 'Enregistré ($name). $n photo(s) gardée(s) pour l\'entraînement.');
    } catch (e) {
      setState(() => _status = 'Erreur d\'enregistrement : $e');
    }
  }

  /// Save the checked board as the label of [ScanPage.shot].
  Future<void> _saveShot() async {
    final reading = _reading, photo = _photo, rows = _rows;
    if (reading == null || photo == null || rows == null) return;
    try {
      await TrainingStore.saveLabel(
        widget.shot!,
        width: photo.width,
        height: photo.height,
        corners: [for (final c in _corners) (c.dx, c.dy)],
        readRows: _turnRows(reading.read, _userTurns),
        rows: rows,
        probs: _probs!,
        turns: reading.turns + _userTurns,
      );
      if (mounted) Navigator.pop(context, rows);
    } catch (e) {
      if (mounted) setState(() => _status = 'Erreur d\'enregistrement : $e');
    }
  }

  Future<void> _export() async {
    try {
      final n = await TrainingStore.export();
      if (n == 0) setState(() => _status = 'Aucune photo enregistrée pour l\'instant.');
    } catch (e) {
      setState(() => _status = 'Erreur d\'export : $e');
    }
  }

  /// Turn the reading a quarter turn clockwise (board photographed from
  /// another side).
  void _turn() {
    final rows = _rows, probs = _probs;
    if (rows == null || probs == null) return;
    const n = 15;
    setState(() {
      _rows = [
        for (var r = 0; r < n; r++) String.fromCharCodes([for (var c = 0; c < n; c++) rows[n - 1 - c].codeUnitAt(r)]),
      ];
      _probs = [
        for (var r = 0; r < n; r++)
          for (var c = 0; c < n; c++) probs[(n - 1 - c) * n + r],
      ];
      // Square (r, c) moves to (c, n-1-r).
      int moved(int i) => (i % n) * n + (n - 1 - i ~/ n);
      _fixed = {for (final i in _fixed) moved(i)};
      _doubtful = {for (final i in _doubtful) moved(i)};
      if (_alts.length == n * n) {
        final alts = List.filled(n * n, '');
        for (var i = 0; i < n * n; i++) {
          alts[moved(i)] = _alts[i];
        }
        _alts = alts;
      }
      _userTurns = (_userTurns + 1) % 4;
    });
  }

  @override
  Widget build(BuildContext context) {
    final image = _image;
    return Scaffold(
      appBar: AppBar(
        title: Text(widget.shot == null ? 'Lire le plateau' : 'Vérifier la vue'),
        actions: widget.shot != null
            ? null
            : [
                IconButton(
                  tooltip: TrainingStore.debugMode ? 'Mode debug activé' : 'Mode debug',
                  icon: Icon(Icons.bug_report, color: TrainingStore.debugMode ? Colors.orange : null),
                  onPressed: () => setState(() => TrainingStore.debugMode = !TrainingStore.debugMode),
                ),
                if (TrainingStore.debugMode)
                  IconButton(
                    tooltip: 'Exporter les photos gardées',
                    icon: const Icon(Icons.ios_share),
                    onPressed: _export,
                  ),
                IconButton(
                  tooltip: 'Prendre une photo',
                  icon: const Icon(Icons.photo_camera),
                  onPressed: _busy ? null : () => _pick(ImageSource.camera),
                ),
                IconButton(
                  tooltip: 'Choisir une photo',
                  icon: const Icon(Icons.photo_library),
                  onPressed: _busy ? null : () => _pick(ImageSource.gallery),
                ),
              ],
      ),
      body: SafeArea(
        child: image == null && widget.shot != null
            ? Center(child: _busy ? const CircularProgressIndicator() : Text(_status ?? ''))
            : image == null
            ? Center(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    FilledButton.icon(
                      icon: const Icon(Icons.photo_camera),
                      label: const Text('Prendre une photo du plateau'),
                      onPressed: _busy ? null : () => _pick(ImageSource.camera),
                    ),
                    const SizedBox(height: 12),
                    OutlinedButton.icon(
                      icon: const Icon(Icons.photo_library),
                      label: const Text('Choisir dans la galerie'),
                      onPressed: _busy ? null : () => _pick(ImageSource.gallery),
                    ),
                    if (_status != null) Padding(padding: const EdgeInsets.all(16), child: Text(_status!)),
                  ],
                ),
              )
            : _rows != null
            ? _resultView()
            : _cornersView(image),
      ),
    );
  }

  Widget _cornersView(ui.Image image) {
    return Column(
      children: [
        Expanded(
          child: LayoutBuilder(
            builder: (context, box) {
              final scale = [box.maxWidth / image.width, box.maxHeight / image.height].reduce((a, b) => a < b ? a : b);
              final size = Size(image.width * scale, image.height * scale);
              return Center(
                child: SizedBox.fromSize(
                  size: size,
                  child: GestureDetector(
                    onPanStart: (d) {
                      // The corner closest to the finger, within 48 px.
                      var best = -1;
                      var bestDist = 48.0;
                      for (var i = 0; i < _corners.length; i++) {
                        final dist = (_corners[i] * scale - d.localPosition).distance;
                        if (dist < bestDist) {
                          best = i;
                          bestDist = dist;
                        }
                      }
                      setState(() => _dragged = best < 0 ? null : best);
                    },
                    onPanUpdate: (d) {
                      final i = _dragged;
                      if (i == null) return;
                      setState(() {
                        final p = _corners[i] + d.delta / scale;
                        _corners[i] = Offset(
                          p.dx.clamp(0, image.width.toDouble()),
                          p.dy.clamp(0, image.height.toDouble()),
                        );
                      });
                    },
                    onPanEnd: (_) => setState(() => _dragged = null),
                    child: CustomPaint(painter: _GridPainter(image, _corners, scale, _dragged)),
                  ),
                ),
              );
            },
          ),
        ),
        if (_status != null) Padding(padding: const EdgeInsets.all(8), child: Text(_status!)),
        Padding(
          padding: const EdgeInsets.fromLTRB(8, 0, 8, 8),
          child: Row(
            children: [
              OutlinedButton(onPressed: _busy ? null : _detect, child: const Text('Redétecter')),
              const Spacer(),
              if (_busy) const Padding(padding: EdgeInsets.all(8), child: CircularProgressIndicator()),
              FilledButton(onPressed: _busy ? null : _read, child: const Text('Lire le plateau')),
            ],
          ),
        ),
      ],
    );
  }

  Widget _resultView() {
    final rows = _rows!, probs = _probs!;
    final scheme = Theme.of(context).colorScheme;
    return Column(
      children: [
        Expanded(
          child: Center(
            child: AspectRatio(
              aspectRatio: 1,
              child: Padding(
                padding: const EdgeInsets.all(8),
                child: GridView.count(
                  crossAxisCount: 15,
                  physics: const NeverScrollableScrollPhysics(),
                  children: [
                    for (var i = 0; i < 225; i++)
                      GestureDetector(
                        onTap: () => _editCell(i),
                        child: Container(
                          margin: const EdgeInsets.all(0.5),
                          color: rows[i ~/ 15][i % 15] == '.'
                              ? scheme.surfaceContainerHighest
                              : _doubtful.contains(i)
                              ? Colors.red.shade200
                              : _fixed.contains(i)
                              ? Colors.lightBlue.shade100
                              : probs[i] < 0.8
                              ? Colors.orange.shade200
                              : Colors.amber.shade50,
                          alignment: Alignment.center,
                          child: Text(
                            rows[i ~/ 15][i % 15] == '.' ? '' : rows[i ~/ 15][i % 15],
                            style: const TextStyle(fontWeight: FontWeight.bold, color: Colors.black),
                          ),
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ),
        ),
        if (_status != null) Padding(padding: const EdgeInsets.all(8), child: Text(_status!)),
        Padding(
          padding: const EdgeInsets.fromLTRB(8, 0, 8, 8),
          child: Wrap(
            spacing: 8,
            runSpacing: 8,
            alignment: WrapAlignment.end,
            children: [
              OutlinedButton(onPressed: () => setState(() => _rows = null), child: const Text('Revoir les coins')),
              OutlinedButton.icon(onPressed: _turn, icon: const Icon(Icons.rotate_right), label: const Text('Tourner')),
              if (TrainingStore.debugMode && widget.shot == null)
                OutlinedButton.icon(
                  onPressed: _saveSample,
                  icon: const Icon(Icons.save_alt),
                  label: const Text('Garder pour l\'entraînement'),
                ),
              if (widget.shot != null)
                FilledButton(onPressed: _saveShot, child: const Text('Tout est juste, enregistrer'))
              else
                FilledButton(
                  onPressed: _reading == null ? null : () => Navigator.pop(context, rows),
                  child: const Text('Utiliser ce plateau'),
                ),
            ],
          ),
        ),
      ],
    );
  }
}

class _GridPainter extends CustomPainter {
  _GridPainter(this.image, this.corners, this.scale, this.dragged);
  final ui.Image image;
  final List<Offset> corners;
  final double scale;
  final int? dragged;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.save();
    canvas.scale(scale);
    canvas.drawImage(image, Offset.zero, Paint()..filterQuality = FilterQuality.medium);
    canvas.restore();
    if (corners.length != 4) return;
    final p = [for (final c in corners) c * scale];
    // The grid lines through the perspective mapping the unit square onto
    // the 4 corners.
    final h = _homography(p);
    Offset at(double u, double v) {
      if (h == null) return Offset.lerp(Offset.lerp(p[0], p[1], u)!, Offset.lerp(p[3], p[2], u)!, v)!;
      final z = h[6] * u + h[7] * v + 1;
      return Offset((h[0] * u + h[1] * v + h[2]) / z, (h[3] * u + h[4] * v + h[5]) / z);
    }

    final thin = Paint()
      ..color = Colors.redAccent.withValues(alpha: 0.6)
      ..strokeWidth = 1;
    for (var i = 1; i < 15; i++) {
      canvas.drawLine(at(i / 15, 0), at(i / 15, 1), thin);
      canvas.drawLine(at(0, i / 15), at(1, i / 15), thin);
    }
    final edge = Paint()
      ..color = Colors.red
      ..strokeWidth = 2.5
      ..style = PaintingStyle.stroke;
    canvas.drawPath(Path()..addPolygon(p, true), edge);
    for (var i = 0; i < 4; i++) {
      final handle = Paint()..color = (i == dragged ? Colors.yellow : Colors.white).withValues(alpha: 0.8);
      canvas.drawCircle(p[i], i == dragged ? 16 : 12, handle);
      canvas.drawCircle(p[i], i == dragged ? 16 : 12, edge);
    }
  }

  @override
  bool shouldRepaint(_GridPainter old) => true;
}

/// Homography (8 coefficients, h33 = 1) mapping (0,0), (1,0), (1,1), (0,1)
/// onto [q], by Gaussian elimination; null if degenerate.
List<double>? _homography(List<Offset> q) {
  const src = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
  final a = <List<double>>[];
  for (var i = 0; i < 4; i++) {
    final (x, y) = src[i];
    final (u, v) = (q[i].dx, q[i].dy);
    a.add([x, y, 1, 0, 0, 0, -x * u, -y * u, u]);
    a.add([0, 0, 0, x, y, 1, -x * v, -y * v, v]);
  }
  for (var c = 0; c < 8; c++) {
    var piv = c;
    for (var r = c + 1; r < 8; r++) {
      if (a[r][c].abs() > a[piv][c].abs()) piv = r;
    }
    if (a[piv][c].abs() < 1e-9) return null;
    final t = a[c];
    a[c] = a[piv];
    a[piv] = t;
    for (var r = 0; r < 8; r++) {
      if (r == c) continue;
      final f = a[r][c] / a[c][c];
      for (var k = c; k < 9; k++) {
        a[r][k] -= f * a[c][k];
      }
    }
  }
  return [for (var r = 0; r < 8; r++) a[r][8] / a[r][r]];
}
