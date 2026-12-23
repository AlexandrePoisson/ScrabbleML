// Debug mode: keep board photos with their corrected reading, to retrain
// the tile CNN later. Each sample is a folder in the app's documents:
//
//   training/<time>/photo.png   the photo as read (reduced, upright), or
//                   photo.jpg   as taken by the shooting mode
//   training/<time>/shot.json   shooting mode only: which board it shows
//   training/<time>/label.json  corners, the CNN's reading, the corrected
//                                board (upright), probabilities, turns;
//                                missing until the view is checked
//
// "Exporter" zips them all and opens the Android share sheet. On a PC,
// unzip, then `python -m scrabble.photo_dataset --samples scrabble_training`.

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:archive/archive.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

/// A view taken in shooting mode.
class Shot {
  Shot(this.dir, this.position, this.board);
  final Directory dir;

  /// Views with the same position show the same tiles on the board.
  final String position;

  /// The checked board (15 rows), null until then.
  final List<String>? board;

  String get name => dir.path.split('/').last;
  File get photo => File('${dir.path}/photo.jpg');
}

class TrainingStore {
  /// Debug mode is on for the app's lifetime once switched on.
  static bool debugMode = false;

  /// Where the samples are, instead of the app's documents (tests).
  static Directory? root;

  static Future<Directory> _dir() async {
    final d = root ?? Directory('${(await getApplicationDocumentsDirectory()).path}/training');
    await d.create(recursive: true);
    return d;
  }

  static Future<int> count() async {
    final d = await _dir();
    return d.listSync().whereType<Directory>().length;
  }

  static String _stamp() {
    final now = DateTime.now();
    String pad(int v, [int n = 2]) => v.toString().padLeft(n, '0');
    return '${now.year}${pad(now.month)}${pad(now.day)}_${pad(now.hour)}${pad(now.minute)}${pad(now.second)}'
        '_${pad(now.millisecond, 3)}';
  }

  /// Name of a new position, for [addShot].
  static String newPosition() => _stamp();

  /// Keep a view of the board. Its label comes later.
  static Future<Shot> addShot(Uint8List jpeg, String position) async {
    final d = await _dir();
    final shot = Shot(Directory('${d.path}/${_stamp()}'), position, null);
    await shot.dir.create();
    await shot.photo.writeAsBytes(jpeg, flush: true);
    await File('${shot.dir.path}/shot.json').writeAsString(jsonEncode({'position': position}));
    return shot;
  }

  /// The views taken in shooting mode, oldest first.
  static Future<List<Shot>> shots() async {
    final out = <Shot>[];
    for (final dir in (await _dir()).listSync().whereType<Directory>()) {
      final info = File('${dir.path}/shot.json');
      if (!info.existsSync()) continue;
      final position = (jsonDecode(await info.readAsString()) as Map<String, dynamic>)['position'] as String;
      final label = File('${dir.path}/label.json');
      List<String>? board;
      if (label.existsSync()) {
        board = ((jsonDecode(await label.readAsString()) as Map<String, dynamic>)['board'] as List).cast<String>();
      }
      out.add(Shot(dir, position, board));
    }
    out.sort((a, b) => a.name.compareTo(b.name));
    return out;
  }

  /// The checked board of a position, if one of its views has been checked.
  static Future<List<String>?> boardOf(String position) async {
    for (final s in await shots()) {
      if (s.position == position && s.board != null) return s.board;
    }
    return null;
  }

  static Future<void> delete(Shot shot) => shot.dir.delete(recursive: true);

  /// Save one sample. [rows] is the corrected board, upright (15 strings of
  /// 15: '.', 'A'-'Z', '?' for a blank); [readRows] what the CNN read.
  static Future<String> save({
    required Uint8List photo,
    required int width,
    required int height,
    required List<(double, double)> corners,
    required List<String> readRows,
    required List<String> rows,
    required List<double> probs,
    required int turns,
  }) async {
    final sample = Directory('${(await _dir()).path}/${_stamp()}');
    await sample.create(recursive: true);
    await File('${sample.path}/photo.png').writeAsBytes(photo);
    await _writeLabel(sample, 'photo.png', width, height, corners, readRows, rows, probs, turns, false);
    return sample.path.split('/').last;
  }

  /// Save the label of a view. [corners] refer to the photo reduced to
  /// [width] x [height]. [automatic]: copied from another view of the board.
  static Future<void> saveLabel(
    Shot shot, {
    required int width,
    required int height,
    required List<(double, double)> corners,
    required List<String> readRows,
    required List<String> rows,
    required List<double> probs,
    required int turns,
    bool automatic = false,
  }) => _writeLabel(shot.dir, 'photo.jpg', width, height, corners, readRows, rows, probs, turns, automatic);

  static Future<void> _writeLabel(
    Directory sample,
    String photo,
    int width,
    int height,
    List<(double, double)> corners,
    List<String> readRows,
    List<String> rows,
    List<double> probs,
    int turns,
    bool automatic,
  ) async {
    final label = {
      'photo': photo,
      'width': width,
      'height': height,
      'corners': [
        for (final c in corners) ...[c.$1, c.$2],
      ],
      'board': rows,
      'read': readRows,
      'probs': probs,
      'turns': turns,
      'automatic': automatic,
      // Nobody looked at this view: a square read empty where the board has a
      // tile (or the reverse) may be under a hand, so it is not trained on.
      if (automatic)
        'hidden': [
          for (var r = 0; r < 15; r++)
            for (var c = 0; c < 15; c++)
              if ((rows[r][c] == '.') != (readRows[r][c] == '.')) [r, c],
        ],
      'corrected': [
        for (var r = 0; r < 15; r++)
          for (var c = 0; c < 15; c++)
            if (rows[r][c] != readRows[r][c]) [r, c, readRows[r][c], rows[r][c]],
      ],
    };
    await File('${sample.path}/label.json').writeAsString(const JsonEncoder.withIndent(' ').convert(label));
  }

  /// Zip all samples and open the share sheet. Returns the number shared.
  static Future<int> export() async {
    final d = await _dir();
    final archive = Archive();
    var n = 0;
    for (final sample in d.listSync().whereType<Directory>()) {
      final name = sample.path.split('/').last;
      for (final f in sample.listSync().whereType<File>()) {
        archive.add(ArchiveFile.bytes('scrabble_training/$name/${f.path.split('/').last}', await f.readAsBytes()));
      }
      n++;
    }
    if (n == 0) return 0;
    final tmp = await getTemporaryDirectory();
    final zip = File('${tmp.path}/scrabble_training.zip');
    await zip.writeAsBytes(ZipEncoder().encodeBytes(archive));
    await SharePlus.instance.share(
      ShareParams(
        files: [XFile(zip.path, mimeType: 'application/zip')],
        text: 'ScrabbleML : $n photo(s) de plateau pour l\'entraînement',
      ),
    );
    return n;
  }
}
